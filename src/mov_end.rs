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
		.and_then(|_| rewrite(&copy, |moov| patch(moov, durations, length)))
		.and_then(|()| fs::rename(&copy, path));
	if replaced.is_err() {
		let _ = fs::remove_file(&copy);
	}
	replaced
}

pub(crate) struct AudioEdit<'a> {
	pub delay: f64,
	pub language: &'a str,
	pub name: Option<&'a str>,
}

pub(crate) fn add_tracks(
	video: &Path,
	ancillary: &Path,
	edits: &[AudioEdit],
	subtitles: usize,
	carrier: bool,
	chapter_delay: Option<f64>,
	metadata: bool,
) -> io::Result<()> {
	let mut source = fs::File::open(ancillary)?;
	let (from, mut source_moov) = (top_box(&mut source, b"mdat")?, Vec::new());
	let found = top_box(&mut source, b"moov")?;
	read_range(&mut source, &found.all, &mut source_moov)?;

	let mut file = OpenOptions::new().read(true).write(true).open(video)?;
	let old = top_box(&mut file, b"moov")?.all;
	if old.end != file.metadata()?.len() {
		return Err(invalid("the movie header is not at the end of the file"));
	}
	let mut moov = Vec::new();
	read_range(&mut file, &old, &mut moov)?;

	let length = from.payload.end - from.payload.start;
	file.seek(SeekFrom::Start(old.start))?;
	file.write_all(&1u32.to_be_bytes())?;
	file.write_all(b"mdat")?;
	file.write_all(&(length + 16).to_be_bytes())?;
	source.seek(SeekFrom::Start(from.payload.start))?;
	if io::copy(&mut (&mut source).take(length), &mut file)? != length {
		return Err(invalid("the ancillary media ended early"));
	}

	let moved = (old.start + 16).wrapping_sub(from.payload.start);
	move_tracks(&mut moov, &source_moov, moved, edits, subtitles, carrier, chapter_delay)?;
	if metadata {
		move_metadata(&mut moov, &source_moov)?;
	}
	file.write_all(&moov)?;
	file.sync_all()
}

struct TopBox {
	all: Range<u64>,
	payload: Range<u64>,
}

fn top_box(file: &mut fs::File, name: &[u8; 4]) -> io::Result<TopBox> {
	let file_size = file.metadata()?.len();
	let mut at = 0;
	while at + 8 <= file_size {
		let mut header = [0; 16];
		file.seek(SeekFrom::Start(at))?;
		file.read_exact(&mut header[..8])?;
		let mut size = u64::from(read_u32(&header, 0));
		let mut header_size = 8;
		if size == 1 {
			file.read_exact(&mut header[8..])?;
			size = u64::from_be_bytes(header[8..].try_into().unwrap());
			header_size = 16;
		}
		if size < header_size || size > file_size - at {
			break;
		}
		if &header[4..8] == name {
			return Ok(TopBox { all: at..at + size, payload: at + header_size..at + size });
		}
		at += size;
	}
	Err(invalid(&format!("no {} box", String::from_utf8_lossy(name))))
}

fn read_range(file: &mut fs::File, range: &Range<u64>, into: &mut Vec<u8>) -> io::Result<()> {
	let size = range.end - range.start;
	if size > MOOV_LIMIT {
		return Err(invalid("the movie header is too large"));
	}
	into.resize(size as usize, 0);
	file.seek(SeekFrom::Start(range.start))?;
	file.read_exact(into)
}

fn move_tracks(
	moov: &mut Vec<u8>,
	source: &[u8],
	moved: u64,
	edits: &[AudioEdit],
	subtitles: usize,
	carrier: bool,
	chapter_delay: Option<f64>,
) -> io::Result<()> {
	let mvhd = child(moov, &(0..moov.len()), b"mvhd")?;
	let source_mvhd = child(source, &(0..source.len()), b"mvhd")?;
	for (data, header) in [(&moov[..], &mvhd), (source, &source_mvhd)] {
		if read_u32(data, Field::new(data, header, 20, 28).at) != TIMESCALE {
			return Err(invalid("unexpected timescale"));
		}
	}
	let next_id = mvhd.end - 4;
	let tracks = children(source, &(0..source.len())).into_iter()
		.filter(|(name, _)| name == b"trak").skip(usize::from(carrier)).collect::<Vec<_>>();
	let chapter_index = edits.len() + subtitles;
	if chapter_delay.is_some() && tracks.len() != chapter_index + 1 {
		return Err(invalid("unexpected ancillary track count"));
	}
	let mut chapter_id = None;
	for (index, (_, range)) in tracks.into_iter().enumerate() {
		let mut trak = source[range].to_vec();
		let id = read_u32(moov, next_id);
		let tkhd = child(&trak, &(0..trak.len()), b"tkhd")?;
		let id_at = Field::new(&trak, &tkhd, 20, 28).at;
		write_u32(&mut trak, id_at, id);
		write_u32(moov, next_id, id + 1);
		move_chunks(&mut trak, moved)?;
		if let Some(edit) = edits.get(index) {
			set_language(&mut trak, edit.language)?;
			delay_track(&mut trak, (edit.delay * f64::from(TIMESCALE)).round() as u32)?;
			if let Some(name) = edit.name {
				add_name(&mut trak, name)?;
			}
		}
		if let Some(delay) = chapter_delay.filter(|_| index == chapter_index) {
			delay_track(&mut trak, (delay * f64::from(TIMESCALE)).round() as u32)?;
			chapter_id = Some(id);
		}
		if let Some(tref) = find(&trak, &(0..trak.len()), b"tref") {
			splice(&mut trak, &[0], tref, &[])?;
		}
		let duration = Field::new(&trak, &child(&trak, &(0..trak.len()), b"tkhd")?, 28, 36).get(&trak);
		let longest = Field::new(moov, &mvhd, 24, 32);
		let longest_duration = longest.get(moov).max(duration);
		longest.set(moov, longest_duration)?;
		moov.extend_from_slice(&trak);
		let size = read_u32(moov, 0) as usize + trak.len();
		write_u32(moov, 0, u32::try_from(size).map_err(|_| invalid("the movie header is too large"))?);
	}
	if let Some(id) = chapter_id {
		let track = children(moov, &(0..moov.len())).into_iter()
			.find(|(name, range)| name == b"trak" && handler(moov, range).is_ok_and(|kind| &kind == b"vide"))
			.map(|(_, range)| range).ok_or_else(|| invalid("no video track"))?;
		let reference = [12u32.to_be_bytes(), *b"chap", id.to_be_bytes()].concat();
		if let Some(tref) = find(moov, &track, b"tref") {
			splice(moov, &[0, track.start, tref.start], tref.end..tref.end, &reference)?;
		} else {
			let tref = [20u32.to_be_bytes().as_slice(), b"tref", &reference].concat();
			splice(moov, &[0, track.start], track.end..track.end, &tref)?;
		}
	}
	Ok(())
}

fn move_metadata(moov: &mut Vec<u8>, source: &[u8]) -> io::Result<()> {
	let Some(udta) = find(source, &(0..source.len()), b"udta") else { return Ok(()) };
	let root = 0..moov.len();
	if let Some(target) = find(moov, &root, b"udta") {
		let at = target.end;
		splice(moov, &[0, target.start], at..at, &source[udta.start + 8..udta.end])
	} else {
		splice(moov, &[0], root.end..root.end, &source[udta])
	}
}

fn splice(data: &mut Vec<u8>, parents: &[usize], old: Range<usize>, new: &[u8]) -> io::Result<()> {
	let grown = new.len() as i64 - old.len() as i64;
	data.splice(old, new.iter().copied());
	for &start in parents {
		let size = i64::from(read_u32(data, start)) + grown;
		write_u32(data, start, u32::try_from(size).map_err(|_| invalid("the movie header is too large"))?);
	}
	Ok(())
}

fn move_chunks(trak: &mut Vec<u8>, moved: u64) -> io::Result<()> {
	let mdia = child(trak, &(0..trak.len()), b"mdia")?;
	let minf = child(trak, &mdia, b"minf")?;
	let stbl = child(trak, &minf, b"stbl")?;
	let (table, width) = match find(trak, &stbl, b"co64") {
		Some(table) => (table, 8),
		None => (child(trak, &stbl, b"stco")?, 4),
	};
	let count = read_u32(trak, table.start + 12) as usize;
	if count > (table.len() - 16) / width {
		return Err(invalid("a chunk table is shorter than its entry count"));
	}
	let mut new = Vec::with_capacity(16 + count * 8);
	new.extend((16 + count as u32 * 8).to_be_bytes());
	new.extend(b"co64");
	new.extend([0; 4]);
	new.extend((count as u32).to_be_bytes());
	for entry in trak[table.start + 16..table.start + 16 + count * width].chunks(width) {
		let offset = entry.iter().fold(0, |value, &byte| value << 8 | u64::from(byte));
		new.extend(offset.wrapping_add(moved).to_be_bytes());
	}
	splice(trak, &[0, mdia.start, minf.start, stbl.start], table, &new)
}

fn delay_track(trak: &mut Vec<u8>, ticks: u32) -> io::Result<()> {
	if ticks == 0 {
		return Ok(());
	}
	let edts = child(trak, &(0..trak.len()), b"edts")?;
	let elst = child(trak, &edts, b"elst")?;
	if trak[elst.start + 8] != 0 {
		return Err(invalid("unexpected edit list version"));
	}
	let tkhd = child(trak, &(0..trak.len()), b"tkhd")?;
	let duration = Field::new(trak, &tkhd, 28, 36);
	let longer = duration.get(trak) + u64::from(ticks);
	duration.set(trak, longer)?;
	let count = read_u32(trak, elst.start + 12);
	write_u32(trak, elst.start + 12, count + 1);
	let empty = [ticks.to_be_bytes(), [0xff; 4], 0x1_0000u32.to_be_bytes()].concat();
	splice(trak, &[0, edts.start, elst.start], elst.start + 16..elst.start + 16, &empty)
}

// the MOV muxer only writes languages that have a Macintosh code
fn set_language(trak: &mut [u8], language: &str) -> io::Result<()> {
	let letters = language.as_bytes();
	if letters.len() != 3 || !letters.iter().all(u8::is_ascii_lowercase) {
		return Ok(());
	}
	let packed = letters.iter().fold(0u16, |packed, letter| packed << 5 | u16::from(letter - 0x60));
	let mdhd = child(trak, &child(trak, &(0..trak.len()), b"mdia")?, b"mdhd")?;
	let at = mdhd.start + if trak[mdhd.start + 8] == 1 { 40 } else { 28 };
	trak[at..at + 2].copy_from_slice(&packed.to_be_bytes());
	Ok(())
}

fn add_name(trak: &mut Vec<u8>, name: &str) -> io::Result<()> {
	let size = u32::try_from(name.len() + 16).map_err(|_| invalid("a track name is too long"))?;
	let udta = [&size.to_be_bytes()[..], b"udta", &(size - 8).to_be_bytes(), b"name", name.as_bytes()].concat();
	let old = find(trak, &(0..trak.len()), b"udta").unwrap_or(trak.len()..trak.len());
	splice(trak, &[0], old, &udta)
}

fn handler(moov: &[u8], trak: &Range<usize>) -> io::Result<[u8; 4]> {
	let hdlr = child(moov, &child(moov, trak, b"mdia")?, b"hdlr")?;
	Ok(moov[hdlr.start + 16..hdlr.start + 20].try_into().unwrap())
}

fn rewrite(path: &Path, change: impl FnOnce(&mut Vec<u8>) -> io::Result<()>) -> io::Result<()> {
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
	change(&mut moov)?;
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
