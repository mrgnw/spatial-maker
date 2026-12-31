use super::events::{Failure, Progress, Reason};
use super::process::{collect, Watch};
use super::spec::{EyeOrder, Fullness, Packing};
use std::cell::Cell;
use std::io;
use std::path::Path;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{ChildStdout, Command};

const SIDE: usize = 16;
const PIXELS: usize = SIDE * SIDE * 3;
const MAX_TIMES: usize = 1 << 24;
const MAX_COLOR_ERROR: i32 = 18 * PIXELS as i32;
const MIN_MARGIN: i32 = 2 * 2 * PIXELS as i32;

#[derive(Clone, Copy)]
pub struct SourceComparison<'a> {
	pub path: &'a Path,
	pub packing: Packing,
	pub fullness: Fullness,
	pub eye_order: EyeOrder,
}

pub(super) fn dimensions(width: u64, height: u64, packing: Packing, fullness: Fullness) -> (u64, u64) {
	match (packing, fullness) {
		(_, Fullness::Half) => (width, height),
		(Packing::SideBySide, Fullness::Full) => (width / 2, height),
		(Packing::TopBottom, Fullness::Full) => (width, height / 2),
	}
}

pub(super) fn times(path: &Path, watch: &Watch, progress: &mut Progress) -> Result<Vec<f64>, Failure> {
	let packets = watch.output(
		Command::new("ffprobe")
			.args(["-v", "error", "-select_streams", "V:0", "-show_packets"])
			.args(["-show_entries", "packet=pts_time,flags", "-of", "compact=p=0"])
			.arg(path),
		progress,
		read_times,
	)?;
	if packets.status.success() {
		if let Some(mut times) = packets.stdout.filter(|times| !times.is_empty()) {
			times.sort_unstable_by(f64::total_cmp);
			return Ok(times);
		}
	}
	let frames = watch.output(
		Command::new("ffmpeg")
			.args(["-nostdin", "-v", "error", "-xerror", "-copyts", "-i"])
			.arg(path)
			.args(["-map", "0:V:0", "-fps_mode", "passthrough", "-enc_time_base:v", "filter"])
			.args([
				"-stats_enc_pre:v",
				"pipe:1",
				"-stats_enc_pre_fmt:v",
				"decoded={pts}/{tb}",
				"-f",
				"null",
				"-",
			]),
		progress,
		read_times,
	)?;
	if frames.status.success() {
		if let Some(times) = frames.stdout.filter(|times| !times.is_empty()) {
			return Ok(times);
		}
	}
	Err(Failure::new(Reason::MediaDecodeError, "cannot read video presentation times"))
}

async fn read_times(pipe: ChildStdout, advanced: &Cell<u64>) -> io::Result<Option<Vec<f64>>> {
	let mut times = Vec::new();
	let mut lines = BufReader::new(pipe).lines();
	let mut complete = true;
	while let Some(line) = lines.next_line().await? {
		let fields = || line.split('|').filter_map(|field| field.split_once('='));
		if fields().any(|(key, flags)| key == "flags" && flags.contains('D')) {
			continue;
		}
		let Some((kind, stamp)) = fields().find(|(key, _)| matches!(*key, "pts_time" | "decoded")) else {
			continue;
		};
		let seconds = if kind == "decoded" { decode_seconds(stamp) } else { stamp.parse::<f64>().ok() };
		let Some(stamp) = seconds.filter(|stamp| stamp.is_finite()) else {
			complete = false;
			continue;
		};
		if times.len() >= MAX_TIMES {
			return Err(io::Error::new(io::ErrorKind::InvalidData, "too many video timestamps"));
		}
		times.push(stamp);
		advanced.set(advanced.get() + 1);
	}
	Ok(complete.then_some(times))
}

fn decode_seconds(stamp: &str) -> Option<f64> {
	let (pts, time_base) = stamp.split_once('/')?;
	let (num, den) = time_base.split_once('/')?;
	let pts = pts.parse::<i64>().ok().filter(|pts| *pts != i64::MIN)?;
	Some(pts as f64 * num.parse::<f64>().ok()? / den.parse::<f64>().ok()?)
}

pub(super) fn timeline(source: &[f64], output: &[f64]) -> Option<String> {
	let offset = output[0] - source[0];
	source.iter().zip(output).enumerate().find_map(|(index, (before, after))| {
		let error = after - before - offset;
		(error.abs() > 0.001_001).then(|| format!("frame {index} differs by {error:.6} s after alignment"))
	})
}

pub(super) fn eyes(
	settings: SourceComparison<'_>,
	file: &Path,
	source: &[f64],
	output: &[f64],
	watch: &Watch,
	progress: &mut Progress,
) -> Result<(), Failure> {
	let mut samples = vec![0, source.len() / 2, source.len() - 1];
	samples.dedup();
	let (width, height) = match settings.packing {
		Packing::SideBySide => (SIDE * 2, SIDE),
		Packing::TopBottom => (SIDE, SIDE * 2),
	};
	let mut margin = 0;
	for (step, &index) in samples.iter().enumerate() {
		let packed =
			fingerprint(settings.path, "0:V:0", seek(source, index), (width, height), true, watch, progress)?;
		let mut halves = match settings.packing {
			Packing::SideBySide => [0, SIDE * 3].map(|start| {
				packed
					.chunks_exact(width * 3)
					.flat_map(|row| row[start..start + SIDE * 3].iter().copied())
					.collect::<Vec<_>>()
			}),
			Packing::TopBottom => [packed[..PIXELS].to_vec(), packed[PIXELS..].to_vec()],
		};
		if matches!(settings.eye_order, EyeOrder::RightFirst) {
			halves.swap(0, 1);
		}
		let at = seek(output, index);
		let left = fingerprint(file, "0:V:0:vpos:left", at, (SIDE, SIDE), false, watch, progress)?;
		let right = fingerprint(file, "0:V:0:vpos:right", at, (SIDE, SIDE), false, watch, progress)?;
		let correct = [distance(&halves[0], &left), distance(&halves[1], &right)];
		let swapped = [distance(&halves[0], &right), distance(&halves[1], &left)];
		let difference = swapped.iter().sum::<i32>() - correct.iter().sum::<i32>();
		if difference < -MIN_MARGIN && swapped.iter().all(|&error| error <= MAX_COLOR_ERROR) {
			return Err(Failure::new(
				Reason::EyeAssignmentMismatch,
				format!("frame {index}: left and right are swapped"),
			));
		}
		if correct
			.iter()
			.zip(swapped.into_iter().rev())
			.any(|(&correct, swapped)| correct.min(swapped) > MAX_COLOR_ERROR)
		{
			return Err(Failure::new(
				Reason::EyeContentMismatch,
				format!("frame {index}: an eye does not match either source half"),
			));
		}
		margin += difference;
		progress.advance(65.0 + 10.0 * (step + 1) as f64);
	}
	if margin < MIN_MARGIN * samples.len() as i32 {
		return Err(Failure::new(
			Reason::EyeAssignmentUnverified,
			"sampled eyes do not consistently match distinct source halves",
		));
	}
	Ok(())
}

fn seek(times: &[f64], index: usize) -> Option<f64> {
	(index > 0).then(|| (times[index - 1] + times[index]) / 2.0)
}

fn fingerprint(
	file: &Path,
	stream: &str,
	at: Option<f64>,
	(width, height): (usize, usize),
	packed: bool,
	watch: &Watch,
	progress: &mut Progress,
) -> Result<Vec<u8>, Failure> {
	let mut command = Command::new("ffmpeg");
	command.args(["-nostdin", "-hide_banner", "-v", "error", "-xerror", "-threads", "4"]);
	if packed {
		command.args(["-hwaccel", "videotoolbox"]);
	}
	if let Some(at) = at {
		command.args(["-seek_timestamp", "1", "-ss", &format!("{at:.6}")]);
	}
	let filter = format!("scale={width}:{height}:flags=area,format=rgb24");
	command.arg("-i").arg(file).args([
		"-map",
		stream,
		"-vf",
		&filter,
		"-frames:v",
		"1",
		"-c:v",
		"rawvideo",
		"-threads:v",
		"1",
		"-f",
		"rawvideo",
		"pipe:1",
	]);
	let output = watch.output(&mut command, progress, collect)?;
	if !output.status.success() || output.stdout.len() != width * height * 3 {
		return Err(Failure::new(
			Reason::MediaDecodeError,
			format!("cannot read sample from {stream} at {at:?}"),
		));
	}
	Ok(output.stdout)
}

fn distance(a: &[u8], b: &[u8]) -> i32 {
	assert_eq!(a.len(), b.len());
	a.iter().zip(b).map(|(&a, &b)| i32::from(a.abs_diff(b))).sum()
}
