use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

pub(crate) const TIMESCALE: u32 = 90000;
const MOOV_LIMIT: u64 = 256 << 20;
const SAMPLE_LIMIT: usize = 1 << 24;

fn invalid(detail: &str) -> io::Error {
	io::Error::new(io::ErrorKind::InvalidData, detail.to_string())
}

pub(crate) fn copy_path(path: &Path) -> PathBuf {
	let mut name = OsString::from("sm-end-");
	name.push(path.file_name().expect("a video path has a file name"));
	path.with_file_name(name)
}

pub(crate) fn set_video_timing(path: &Path, durations: &[i64], length: u64) -> io::Result<()> {
	let copy = copy_path(path);
	let replaced = fs::copy(path, &copy)
		.and_then(|_| rewrite(&copy, durations, length))
		.and_then(|()| fs::rename(&copy, path));
	if replaced.is_err() {
		let _ = fs::remove_file(&copy);
	}
	replaced
}

fn rewrite(path: &Path, durations: &[i64], length: u64) -> io::Result<()> {
	let mut file = OpenOptions::new().read(true).write(true).open(path)?;
	let file_size = file.metadata()?.len();
	let mut at = 0;
	let moov_size = loop {
		let mut header = [0; 16];
		file.seek(SeekFrom::Start(at))?;
		file.read_exact(&mut header[..8])?;
		let mut size = u64::from(read_u32(&header, 0));
		if size == 1 {
			file.read_exact(&mut header[8..])?;
			size = u64::from_be_bytes(header[8..].try_into().unwrap());
		}
		if &header[4..8] == b"moov" && at + size == file_size && size <= MOOV_LIMIT {
			break size as usize;
		}
		if size < 8 || at + size >= file_size {
			return Err(invalid("the movie header is not at the end of the file"));
		}
		at += size;
	};
	let mut moov = vec![0; moov_size];
	file.seek(SeekFrom::Start(at))?;
	file.read_exact(&mut moov)?;
	patch(&mut moov, durations, length)?;
	file.seek(SeekFrom::Start(at))?;
	file.write_all(&moov)?;
	file.set_len(at + moov.len() as u64)?;
	file.sync_all()
}

fn children(data: &[u8], parent: &Range<usize>) -> Vec<([u8; 4], Range<usize>)> {
	let mut found = Vec::new();
	let mut at = parent.start + 8;
	while at + 8 <= parent.end {
		let size = read_u32(data, at) as usize;
		if size < 8 || at + size > parent.end {
			break;
		}
		found.push((data[at + 4..at + 8].try_into().unwrap(), at..at + size));
		at += size;
	}
	found
}

fn find(data: &[u8], parent: &Range<usize>, name: &[u8; 4]) -> Option<Range<usize>> {
	children(data, parent).into_iter().find(|(found, _)| found == name).map(|(_, range)| range)
}

fn child(data: &[u8], parent: &Range<usize>, name: &[u8; 4]) -> io::Result<Range<usize>> {
	find(data, parent, name).ok_or_else(|| invalid(&format!("no {} box", String::from_utf8_lossy(name))))
}

struct VideoTrack {
	trak: Range<usize>,
	mdia: Range<usize>,
	minf: Range<usize>,
	stbl: Range<usize>,
}

fn video_track(moov: &[u8]) -> io::Result<VideoTrack> {
	for (name, trak) in children(moov, &(0..moov.len())) {
		if &name != b"trak" {
			continue;
		}
		let mdia = child(moov, &trak, b"mdia")?;
		let hdlr = child(moov, &mdia, b"hdlr")?;
		if &moov[hdlr.start + 16..hdlr.start + 20] == b"vide" {
			let minf = child(moov, &mdia, b"minf")?;
			let stbl = child(moov, &minf, b"stbl")?;
			return Ok(VideoTrack { trak, mdia, minf, stbl });
		}
	}
	Err(invalid("no video track"))
}

#[derive(Clone, Copy)]
struct Field {
	at: usize,
	wide: bool,
}

impl Field {
	fn new(data: &[u8], full_box: &Range<usize>, short: usize, long: usize) -> Self {
		let wide = data[full_box.start + 8] == 1;
		Self { at: full_box.start + if wide { long } else { short }, wide }
	}

	fn get(self, data: &[u8]) -> u64 {
		if self.wide {
			u64::from_be_bytes(data[self.at..self.at + 8].try_into().unwrap())
		} else {
			u64::from(read_u32(data, self.at))
		}
	}

	fn set(self, data: &mut [u8], value: u64) -> io::Result<()> {
		if self.wide {
			data[self.at..self.at + 8].copy_from_slice(&value.to_be_bytes());
		} else {
			let value = u32::try_from(value).map_err(|_| invalid("a duration does not fit its field"))?;
			write_u32(data, self.at, value);
		}
		Ok(())
	}
}

fn read_u32(data: &[u8], at: usize) -> u32 {
	u32::from_be_bytes(data[at..at + 4].try_into().unwrap())
}

fn write_u32(data: &mut [u8], at: usize, value: u32) {
	data[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn samples(data: &[u8], table: &Range<usize>) -> io::Result<Vec<u32>> {
	let runs = read_u32(data, table.start + 12) as usize;
	if table.len() < 16 || runs > (table.len() - 16) / 8 {
		return Err(invalid("a sample table is shorter than its entry count"));
	}
	let mut values = Vec::new();
	for run in 0..runs {
		let at = table.start + 16 + run * 8;
		let count = read_u32(data, at) as usize;
		if count > SAMPLE_LIMIT - values.len() {
			return Err(invalid("too many samples"));
		}
		values.resize(values.len() + count, read_u32(data, at + 4));
	}
	Ok(values)
}

fn table(name: &[u8; 4], values: &[u32]) -> Vec<u8> {
	let mut runs: Vec<(u32, u32)> = Vec::new();
	for &value in values {
		match runs.last_mut() {
			Some((count, last)) if *last == value => *count += 1,
			_ => runs.push((1, value)),
		}
	}
	let size = 16 + runs.len() as u32 * 8;
	let header = [size.to_be_bytes(), *name, [0; 4], (runs.len() as u32).to_be_bytes()];
	let entries = runs.iter().flat_map(|&(count, value)| [count.to_be_bytes(), value.to_be_bytes()]);
	header.into_iter().chain(entries).flatten().collect()
}

fn replace_table(moov: &mut Vec<u8>, name: &[u8; 4], new: &[u8]) -> io::Result<()> {
	let track = video_track(moov)?;
	let old = find(moov, &track.stbl, name).unwrap_or(track.stbl.end..track.stbl.end);
	let grown = new.len() as i64 - old.len() as i64;
	moov.splice(old, new.iter().copied());
	for start in [0, track.trak.start, track.mdia.start, track.minf.start, track.stbl.start] {
		let size = i64::from(read_u32(moov, start)) + grown;
		write_u32(moov, start, u32::try_from(size).map_err(|_| invalid("the movie header is too large"))?);
	}
	Ok(())
}

#[derive(Debug, PartialEq)]
struct Timing {
	durations: Vec<u32>,
	offsets: Vec<u32>,
	shown_from: u32,
}

fn retime(shown: &[i64], lasting: &[i64]) -> io::Result<Timing> {
	if shown.len() != lasting.len() {
		return Err(invalid("the file does not hold one sample per frame"));
	}
	let mut presented: Vec<usize> = (0..shown.len()).collect();
	presented.sort_unstable_by_key(|&sample| shown[sample]);
	let mut durations = vec![0; shown.len()];
	for (sample, &duration) in presented.into_iter().zip(lasting) {
		durations[sample] = u32::try_from(duration)
			.ok()
			.filter(|&ticks| ticks > 0)
			.ok_or_else(|| invalid("a frame would have no duration"))?;
	}
	let decoded: Vec<i64> = durations
		.iter()
		.scan(0, |next, &duration| {
			let at = *next;
			*next += i64::from(duration);
			Some(at)
		})
		.collect();
	let delay = decoded.iter().zip(shown).map(|(decoded, shown)| decoded - shown).max().unwrap_or(0).max(0);
	let field = |value: i64| u32::try_from(value).map_err(|_| invalid("a frame time does not fit its field"));
	let offsets = decoded.iter().zip(shown).map(|(decoded, shown)| field(shown + delay - decoded));
	Ok(Timing { offsets: offsets.collect::<io::Result<_>>()?, durations, shown_from: field(delay)? })
}

fn patch(moov: &mut Vec<u8>, lasting: &[i64], length: u64) -> io::Result<()> {
	let root = 0..moov.len();
	let mvhd = child(moov, &root, b"mvhd")?;
	let track = video_track(moov)?;
	let tkhd = child(moov, &track.trak, b"tkhd")?;
	let mdhd = child(moov, &track.mdia, b"mdhd")?;
	let elst = child(moov, &child(moov, &track.trak, b"edts")?, b"elst")?;
	for header in [&mvhd, &mdhd] {
		let at = Field::new(moov, header, 20, 28).at;
		if read_u32(moov, at) != TIMESCALE {
			return Err(invalid("unexpected timescale"));
		}
	}

	let wide = moov[elst.start + 8] == 1;
	let (entry, time_at) = if wide { (20, 8) } else { (12, 4) };
	let mut edits = (0..read_u32(moov, elst.start + 12) as usize).filter_map(|index| {
		let at = elst.start + 16 + index * entry;
		let empty = moov[at + time_at..at + 2 * time_at].iter().all(|&byte| byte == 0xff);
		(!empty).then_some((Field { at, wide }, Field { at: at + time_at, wide }))
	});
	let (Some((segment, media_time)), None) = (edits.next(), edits.next()) else {
		return Err(invalid("expected one edit that shows the video"));
	};
	drop(edits);

	let durations = samples(moov, &child(moov, &track.stbl, b"stts")?)?;
	let offsets = match find(moov, &track.stbl, b"ctts") {
		Some(ctts) => samples(moov, &ctts)?,
		None => vec![0; durations.len()],
	};
	if offsets.len() != durations.len() {
		return Err(invalid("the sample tables disagree"));
	}
	let shown_from = media_time.get(moov) as i64;
	let mut decoded = 0;
	let shown: Vec<i64> = durations
		.iter()
		.zip(&offsets)
		.map(|(&duration, &offset)| {
			let shown = decoded + i64::from(offset as i32) - shown_from;
			decoded += i64::from(duration);
			shown
		})
		.collect();
	if shown.iter().any(|&time| u64::try_from(time).map_or(true, |time| time >= length)) {
		return Err(invalid("a frame falls outside the video"));
	}
	let timing = retime(&shown, lasting)?;

	let video = Field::new(moov, &tkhd, 28, 36);
	let video_duration = (video.get(moov) + length)
		.checked_sub(segment.get(moov))
		.ok_or_else(|| invalid("the edit is longer than its track"))?;
	video.set(moov, video_duration)?;
	segment.set(moov, length)?;
	media_time.set(moov, u64::from(timing.shown_from))?;
	let media = timing.durations.iter().map(|&ticks| u64::from(ticks)).sum();
	Field::new(moov, &mdhd, 24, 32).set(moov, media)?;
	let mut longest = 0;
	for (name, trak) in children(moov, &root) {
		if &name == b"trak" {
			let tkhd = child(moov, &trak, b"tkhd")?;
			longest = longest.max(Field::new(moov, &tkhd, 28, 36).get(moov));
		}
	}
	Field::new(moov, &mvhd, 24, 32).set(moov, longest)?;

	replace_table(moov, b"stts", &table(b"stts", &timing.durations))?;
	replace_table(moov, b"ctts", &table(b"ctts", &timing.offsets))?;
	replace_table(moov, b"cslg", &[])
}

#[cfg(test)]
mod tests {
	use super::*;

	fn presented(timing: &Timing) -> Vec<i64> {
		let mut decoded = 0;
		let samples = timing.durations.iter().zip(&timing.offsets);
		samples
			.map(|(&duration, &offset)| {
				let shown = decoded + i64::from(offset) - i64::from(timing.shown_from);
				decoded += i64::from(duration);
				shown
			})
			.collect()
	}

	#[test]
	fn each_duration_follows_its_presentation_time() {
		let reordered = [0, 120, 40, 20, 100, 60];
		let timing = retime(&reordered, &[1, 2, 3, 4, 5, 6]).unwrap();
		assert_eq!(presented(&timing), reordered);
		assert_eq!(timing.durations, [1, 6, 3, 2, 5, 4]);
		assert!(retime(&reordered, &[1, 2, 3, 4, 5]).is_err());
		assert!(retime(&reordered, &[1, 2, 3, 4, 5, 0]).is_err());
	}

	#[test]
	fn a_failed_rewrite_leaves_the_file_as_it_was() {
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("video.mov");
		let bytes = [&16u32.to_be_bytes()[..], b"mdat", &[7; 8], &8u32.to_be_bytes(), b"moov"].concat();
		fs::write(&path, &bytes).unwrap();

		assert!(set_video_timing(&path, &[3000], 90000).is_err());
		assert_eq!(fs::read(&path).unwrap(), bytes);
		assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
	}
}
