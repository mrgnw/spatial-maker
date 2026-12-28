use std::fs::OpenOptions;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

pub(crate) const TIMESCALE: u32 = 90000;
const MOOV_LIMIT: u64 = 256 << 20;
const STTS_ENTRY: usize = 8;

fn invalid(detail: &str) -> io::Error {
	io::Error::new(io::ErrorKind::InvalidData, detail.to_string())
}

pub(crate) fn set_video_duration(path: &Path, ticks: u64) -> io::Result<()> {
	let mut file = OpenOptions::new().read(true).write(true).open(path)?;
	let length = file.metadata()?.len();
	let mut at = 0;
	let moov_size = loop {
		let mut header = [0; 16];
		file.seek(SeekFrom::Start(at))?;
		file.read_exact(&mut header[..8])?;
		let mut size = u64::from(u32::from_be_bytes(header[..4].try_into().unwrap()));
		if size == 1 {
			file.read_exact(&mut header[8..])?;
			size = u64::from_be_bytes(header[8..].try_into().unwrap());
		}
		if &header[4..8] == b"moov" && at + size == length && size <= MOOV_LIMIT {
			break size as usize;
		}
		if size < 8 || at + size >= length {
			return Err(invalid("the movie header is not at the end of the file"));
		}
		at += size;
	};
	let mut moov = vec![0; moov_size];
	file.seek(SeekFrom::Start(at))?;
	file.read_exact(&mut moov)?;
	patch(&mut moov, ticks)?;
	file.seek(SeekFrom::Start(at))?;
	file.write_all(&moov)?;
	file.set_len(at + moov.len() as u64)
}

fn children(data: &[u8], parent: &Range<usize>) -> Vec<([u8; 4], Range<usize>)> {
	let mut found = Vec::new();
	let mut at = parent.start + 8;
	while at + 8 <= parent.end {
		let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
		if size < 8 || at + size > parent.end {
			break;
		}
		found.push((data[at + 4..at + 8].try_into().unwrap(), at..at + size));
		at += size;
	}
	found
}

fn child(data: &[u8], parent: &Range<usize>, name: &[u8; 4]) -> io::Result<Range<usize>> {
	children(data, parent)
		.into_iter()
		.find(|(found, _)| found == name)
		.map(|(_, range)| range)
		.ok_or_else(|| invalid(&format!("no {} box", String::from_utf8_lossy(name))))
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

fn patch(moov: &mut Vec<u8>, ticks: u64) -> io::Result<()> {
	let root = 0..moov.len();
	let mvhd = child(moov, &root, b"mvhd")?;
	let traks: Vec<Range<usize>> = children(moov, &root)
		.into_iter()
		.filter(|(name, _)| name == b"trak")
		.map(|(_, range)| range)
		.collect();
	let mut video = None;
	for trak in &traks {
		let mdia = child(moov, trak, b"mdia")?;
		let hdlr = child(moov, &mdia, b"hdlr")?;
		if &moov[hdlr.start + 16..hdlr.start + 20] == b"vide" {
			video = Some((trak.clone(), mdia));
		}
	}
	let (trak, mdia) = video.ok_or_else(|| invalid("no video track"))?;
	let mdhd = child(moov, &mdia, b"mdhd")?;
	let minf = child(moov, &mdia, b"minf")?;
	let stbl = child(moov, &minf, b"stbl")?;
	let stts = child(moov, &stbl, b"stts")?;
	let edts = child(moov, &trak, b"edts")?;
	let elst = child(moov, &edts, b"elst")?;
	let tkhd = child(moov, &trak, b"tkhd")?;
	for header in [&mvhd, &mdhd] {
		let at = Field::new(moov, header, 20, 28).at;
		if read_u32(moov, at) != TIMESCALE {
			return Err(invalid("unexpected timescale"));
		}
	}

	let wide = moov[elst.start + 8] == 1;
	let (entry, media_time) = if wide { (20, 8) } else { (12, 4) };
	let mut shown = (0..read_u32(moov, elst.start + 12) as usize).filter_map(|index| {
		let at = elst.start + 16 + index * entry;
		let empty = moov[at + media_time..at + 2 * media_time].iter().all(|&byte| byte == 0xff);
		(!empty).then_some(Field { at, wide })
	});
	let (Some(segment), None) = (shown.next(), shown.next()) else {
		return Err(invalid("expected one edit that shows the video"));
	};
	drop(shown);
	let extra = ticks as i64 - segment.get(moov) as i64;
	if extra == 0 {
		return Ok(());
	}
	let longer = |duration: u64| duration.checked_add_signed(extra).ok_or_else(|| invalid("bad duration"));

	for field in [segment, Field::new(moov, &tkhd, 28, 36), Field::new(moov, &mdhd, 24, 32)] {
		let duration = longer(field.get(moov))?;
		field.set(moov, duration)?;
	}
	let longest = traks
		.iter()
		.map(|trak| Ok(Field::new(moov, &child(moov, trak, b"tkhd")?, 28, 36).get(moov)))
		.collect::<io::Result<Vec<u64>>>()?;
	Field::new(moov, &mvhd, 24, 32).set(moov, longest.into_iter().max().unwrap_or(0))?;

	let entries = read_u32(moov, stts.start + 12) as usize;
	let last = stts.start + 16 + entries.checked_sub(1).ok_or_else(|| invalid("no samples"))? * STTS_ENTRY;
	let (count, delta) = (read_u32(moov, last), read_u32(moov, last + 4));
	let delta = u32::try_from(i64::from(delta) + extra)
		.ok()
		.filter(|&delta| delta > 0)
		.ok_or_else(|| invalid("the last frame cannot have that duration"))?;
	if count == 1 {
		write_u32(moov, last + 4, delta);
		return Ok(());
	}
	write_u32(moov, last, count - 1);
	write_u32(moov, stts.start + 12, entries as u32 + 1);
	for parent in [&root, &trak, &mdia, &minf, &stbl, &stts] {
		let size = read_u32(moov, parent.start) + STTS_ENTRY as u32;
		write_u32(moov, parent.start, size);
	}
	let added = [1u32.to_be_bytes(), delta.to_be_bytes()].concat();
	moov.splice(last + STTS_ENTRY..last + STTS_ENTRY, added);
	Ok(())
}
