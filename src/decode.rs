use crate::error::SpatialError;
use crate::stall::{StallClock, TICK};
use signal_hook::consts::SIGCONT;
use signal_hook::SigId;
use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdout, Command};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

const MAX_DIMENSION: u64 = 16384;
const QUEUED_TIMES: usize = 256;
const STDERR_LINE_BYTES: u64 = 4096;
const STDERR_KEPT_BYTES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YuvFormat {
	Nv12,
	P010,
}

impl YuvFormat {
	fn pix_fmt(self) -> &'static str {
		match self {
			Self::Nv12 => "nv12",
			Self::P010 => "p010le",
		}
	}

	pub fn frame_bytes(self, width: u32, height: u32) -> usize {
		let (width, height) = (width as usize, height as usize);
		let samples = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
		match self {
			Self::Nv12 => samples,
			Self::P010 => samples * 2,
		}
	}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameTime {
	pub pts: i64,
	pub timebase_num: u32,
	pub timebase_den: u32,
}

impl FrameTime {
	pub fn seconds(self) -> f64 {
		self.pts as f64 * f64::from(self.timebase_num) / f64::from(self.timebase_den)
	}
}

pub struct YuvFrame {
	pub time: FrameTime,
	pub data: Vec<u8>,
}

pub struct SourceTiming {
	pub end: FrameTime,
	pub durations: Vec<i64>,
}

#[derive(Debug)]
pub enum DecodeError {
	ToolUnavailable(String),
	Probe(String),
	NoVideo,
	UnsupportedVideo(String),
	Media(String),
	Stalled(Duration),
}

impl fmt::Display for DecodeError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::ToolUnavailable(detail) => write!(f, "cannot start {detail}"),
			Self::Probe(detail) => write!(f, "cannot probe the source: {detail}"),
			Self::NoVideo => write!(f, "the source has no video stream"),
			Self::UnsupportedVideo(detail) => write!(f, "unsupported video: {detail}"),
			Self::Media(detail) => write!(f, "decoding failed: {detail}"),
			Self::Stalled(stall) => write!(f, "no data from ffmpeg for {} s", stall.as_secs()),
		}
	}
}

impl std::error::Error for DecodeError {}

impl From<DecodeError> for SpatialError {
	fn from(e: DecodeError) -> Self {
		SpatialError::Other(e.to_string())
	}
}

struct Source {
	width: u32,
	height: u32,
	format: YuvFormat,
	declared_frames: Option<u64>,
	declares_slots: bool,
	declared_end: Option<f64>,
}

struct Stall {
	limit: Duration,
	steps: Arc<AtomicU64>,
	resumed: Arc<AtomicBool>,
	signal: SigId,
}

impl Stall {
	fn new(limit: Duration) -> Self {
		let resumed = Arc::<AtomicBool>::default();
		let signal =
			signal_hook::flag::register(SIGCONT, Arc::clone(&resumed)).expect("SIGCONT can be handled");
		Self { limit, steps: Arc::default(), resumed, signal }
	}

	async fn limit<F: Future>(&self, work: F) -> Result<F::Output, DecodeError> {
		let mut work = std::pin::pin!(work);
		let mut clock = StallClock::start();
		while clock.idle() < self.limit {
			if let Ok(done) = tokio::time::timeout(TICK, &mut work).await {
				self.steps.fetch_add(1, Ordering::SeqCst);
				return Ok(done);
			}
			clock.tick(&self.resumed);
		}
		Err(DecodeError::Stalled(self.limit))
	}
}

impl Drop for Stall {
	fn drop(&mut self) {
		signal_hook::low_level::unregister(self.signal);
	}
}

pub struct YuvDecoder {
	input: PathBuf,
	declared_frames: Option<u64>,
	declares_slots: bool,
	width: u32,
	height: u32,
	format: YuvFormat,
	stall: Stall,
	child: Child,
	stdout: ChildStdout,
	times: mpsc::Receiver<FrameTime>,
	errors: JoinHandle<String>,
	frames: u64,
	ended: bool,
	delivered: Vec<FrameTime>,
	timing: Option<SourceTiming>,
	declared_end: Option<f64>,
}

impl YuvDecoder {
	pub async fn open(input: &Path, stall: Duration) -> Result<Self, DecodeError> {
		Self::open_with_pipeline(input, stall, false).await
	}

	pub(crate) async fn open_for_job(input: &Path, stall: Duration) -> Result<Self, DecodeError> {
		Self::open_with_pipeline(input, stall, true).await
	}

	async fn open_with_pipeline(input: &Path, stall: Duration, job_pipeline: bool) -> Result<Self, DecodeError> {
		let stall = Stall::new(stall);
		let source = probe(input, &stall).await?;
		let Source { width, height, format, .. } = source;

		let mut command = Command::new("ffmpeg");
		command.args(["-v", "error", "-nostats", "-xerror", "-copyts"]);
		if job_pipeline {
			command.args(["-hwaccel", "auto"]);
		}
		command.arg("-i").arg(input)
			.args(["-map", "0:V:0", "-vf", &format!("scale={width}:{height}")])
			.args(["-fps_mode", "passthrough", "-enc_time_base:v", "filter"])
			.args(["-stats_enc_pre:v", "pipe:2", "-stats_enc_pre_fmt:v", "pts {pts} {tb}"]);
		if job_pipeline {
			command.args(["-threads:v", "1"]);
		}
		command.args(["-pix_fmt", format.pix_fmt(), "-f", "rawvideo", "pipe:1"]);
		Self::spawn(command, input, source, stall)
	}

	fn spawn(mut command: Command, input: &Path, source: Source, stall: Stall) -> Result<Self, DecodeError> {
		let Source { width, height, format, declared_frames, declares_slots, declared_end } = source;
		let mut child = command
			.stdin(Stdio::null())
			.stdout(Stdio::piped())
			.stderr(Stdio::piped())
			.kill_on_drop(true)
			.spawn()
			.map_err(|e| DecodeError::ToolUnavailable(format!("ffmpeg: {e}")))?;

		let stdout = child.stdout.take().expect("stdout is piped");
		let stderr = child.stderr.take().expect("stderr is piped");
		let (sender, times) = mpsc::channel(QUEUED_TIMES);
		let errors = tokio::spawn(read_stderr(stderr, sender));

		Ok(Self {
			input: input.to_path_buf(),
			declared_frames,
			declares_slots,
			width,
			height,
			format,
			stall,
			child,
			stdout,
			times,
			errors,
			frames: 0,
			ended: false,
			delivered: Vec::new(),
			timing: None,
			declared_end,
		})
	}

	pub fn width(&self) -> u32 {
		self.width
	}

	pub fn height(&self) -> u32 {
		self.height
	}

	pub fn format(&self) -> YuvFormat {
		self.format
	}

	pub fn count_steps(&mut self, steps: Arc<AtomicU64>) {
		self.stall.steps = steps;
	}

	pub fn timing(&self) -> Option<&SourceTiming> {
		self.timing.as_ref()
	}

	pub async fn next_frame(&mut self) -> Result<Option<YuvFrame>, DecodeError> {
		let mut data = Vec::new();
		Ok(self.next_frame_into(&mut data).await?.map(|time| YuvFrame { time, data }))
	}

	pub(crate) async fn next_frame_into(&mut self, data: &mut Vec<u8>) -> Result<Option<FrameTime>, DecodeError> {
		assert!(!self.ended, "next_frame called after the stream ended or failed");
		self.ended = true;

		let size = self.format.frame_bytes(self.width, self.height);
		data.resize(size, 0);
		let (stdout, times) = (&mut self.stdout, &mut self.times);
		let frame = async {
			let filled = read_full(stdout, data).await?;
			let time = if filled == size { times.recv().await } else { None };
			std::io::Result::Ok((filled, time))
		};
		let (filled, time) = self
			.stall
			.limit(frame)
			.await?
			.map_err(|e| DecodeError::Media(format!("cannot read frames: {e}")))?;

		if filled < size {
			self.finish().await?;
			return match filled {
				0 => {
					self.timing = self.source_timing().await?;
					Ok(None)
				}
				_ => Err(DecodeError::Media(format!("partial frame of {filled} bytes"))),
			};
		}

		let time = time.ok_or_else(|| DecodeError::Media("frame without a presentation time".to_string()))?;
		self.frames += 1;
		self.delivered.push(time);
		self.ended = false;
		Ok(Some(time))
	}

	async fn finish(&mut self) -> Result<(), DecodeError> {
		let (missing, status, errors) = self.stall.limit(async {
			let mut missing = 0u64;
			while self.times.recv().await.is_some() {
				missing += 1;
			}
			let status = self.child.wait().await
				.map_err(|e| DecodeError::Media(format!("cannot wait for ffmpeg: {e}")))?;
			let errors = (&mut self.errors).await
				.map_err(|e| DecodeError::Media(format!("cannot read ffmpeg errors: {e}")))?;
			Ok::<_, DecodeError>((missing, status, errors))
		}).await??;

		if !status.success() || !errors.is_empty() {
			return Err(DecodeError::Media(format!("ffmpeg {status}: {}", errors.trim())));
		}
		if missing > 0 {
			return Err(DecodeError::Media(format!("{missing} frames missing after frame {}", self.frames)));
		}
		if self.frames == 0 {
			return Err(DecodeError::Media("no frames".to_string()));
		}
		self.check_complete().await
	}

	async fn source_timing(&self) -> Result<Option<SourceTiming>, DecodeError> {
		let last = *self.delivered.last().expect("a finished stream has a frame");
		let ticks_per_second = f64::from(last.timebase_den) / f64::from(last.timebase_num);
		let ticks = |seconds: f64| (seconds * ticks_per_second).round() as i64;
		let stored = packet_durations(&self.input, &self.stall, ticks).await?;
		let durations: Option<Vec<i64>> =
			self.delivered.iter().map(|time| stored.get(&time.pts).copied()).collect();
		Ok(durations.map(|durations| {
			let by_last_frame = last.pts + durations.last().expect("one per frame");
			let declared = self.declared_end.map(ticks).filter(|&end| end > last.pts);
			let end = declared.unwrap_or(by_last_frame);
			let drift = durations.iter().sum::<i64>() - (end - self.delivered[0].pts);
			let durations = if drift.abs() > ticks(0.001) { self.gaps(end) } else { durations };
			SourceTiming { end: FrameTime { pts: end, ..last }, durations }
		}))
	}

	fn gaps(&self, end: i64) -> Vec<i64> {
		let next = self.delivered.iter().skip(1).map(|time| time.pts).chain([end]);
		self.delivered.iter().zip(next).map(|(time, next)| next - time.pts).collect()
	}

	async fn check_complete(&self) -> Result<(), DecodeError> {
		let Some(declared) = self.declared_frames.filter(|&declared| self.frames < declared) else {
			return Ok(());
		};
		let packets = scan_packets(&self.input, &self.stall).await?;
		let present = if self.declares_slots { packets.slots } else { packets.count };
		if present < declared {
			return Err(DecodeError::Media(format!(
				"short stream: the file holds {present} of {declared} declared frames"
			)));
		}
		Ok(())
	}
}

impl Drop for YuvDecoder {
	fn drop(&mut self) {
		self.errors.abort();
	}
}

async fn read_full(stdout: &mut ChildStdout, data: &mut [u8]) -> std::io::Result<usize> {
	let mut filled = 0;
	while filled < data.len() {
		match stdout.read(&mut data[filled..]).await? {
			0 => break,
			read => filled += read,
		}
	}
	Ok(filled)
}

struct Packets {
	count: u64,
	slots: u64,
}

async fn scan_packets(input: &Path, stall: &Stall) -> Result<Packets, DecodeError> {
	let mut child = Command::new("ffprobe")
		.args(["-v", "error", "-ignore_editlist", "1", "-select_streams", "V:0"])
		.args(["-show_entries", "packet=dts", "-of", "csv=p=0"])
		.arg(input)
		.stdin(Stdio::null())
		.stdout(Stdio::piped())
		.stderr(Stdio::null())
		.kill_on_drop(true)
		.spawn()
		.map_err(|e| DecodeError::ToolUnavailable(format!("ffprobe: {e}")))?;
	let mut lines = BufReader::new(child.stdout.take().expect("stdout is piped")).lines();
	let read_error = |e| DecodeError::Media(format!("cannot count packets: {e}"));
	let mut packets = Packets { count: 0, slots: 0 };
	while let Some(line) = stall.limit(lines.next_line()).await?.map_err(read_error)? {
		packets.count += 1;
		if let Ok(dts) = line.trim_end_matches(',').parse::<u64>() {
			packets.slots = dts + 1;
		}
	}
	let status = stall.limit(child.wait()).await?.map_err(read_error)?;
	if !status.success() {
		return Err(DecodeError::Media(format!("cannot count packets: ffprobe {status}")));
	}
	Ok(packets)
}

async fn packet_durations(
	input: &Path,
	stall: &Stall,
	ticks: impl Fn(f64) -> i64,
) -> Result<HashMap<i64, i64>, DecodeError> {
	let mut child = Command::new("ffprobe")
		.args(["-v", "error", "-select_streams", "V:0"])
		.args(["-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0"])
		.arg(input)
		.stdin(Stdio::null())
		.stdout(Stdio::piped())
		.stderr(Stdio::null())
		.kill_on_drop(true)
		.spawn()
		.map_err(|e| DecodeError::ToolUnavailable(format!("ffprobe: {e}")))?;
	let mut lines = BufReader::new(child.stdout.take().expect("stdout is piped")).lines();
	let read_error = |e| DecodeError::Media(format!("cannot read frame durations: {e}"));
	let mut durations = HashMap::new();
	while let Some(line) = stall.limit(lines.next_line()).await?.map_err(read_error)? {
		let mut fields = line.split(',').map(str::parse::<f64>);
		if let (Some(Ok(time)), Some(Ok(duration))) = (fields.next(), fields.next()) {
			if ticks(duration) > 0 {
				durations.insert(ticks(time), ticks(duration));
			}
		}
	}
	let status = stall.limit(child.wait()).await?.map_err(read_error)?;
	if !status.success() {
		return Err(DecodeError::Media(format!("cannot read frame durations: ffprobe {status}")));
	}
	Ok(durations)
}

async fn read_stderr(stderr: ChildStderr, times: mpsc::Sender<FrameTime>) -> String {
	let mut reader = BufReader::new(stderr);
	let mut errors = String::new();
	let mut line = Vec::new();
	loop {
		line.clear();
		match (&mut reader).take(STDERR_LINE_BYTES).read_until(b'\n', &mut line).await {
			Ok(0) => return errors,
			Ok(_) => {}
			Err(e) => return format!("{errors}{e}"),
		}
		let text = String::from_utf8_lossy(&line);
		match parse_time(&text) {
			Some(time) => {
				let _ = times.send(time).await;
			}
			None if errors.len() < STDERR_KEPT_BYTES => errors.push_str(&text),
			None => {}
		}
	}
}

fn parse_time(line: &str) -> Option<FrameTime> {
	let (pts, timebase) = line.strip_prefix("pts ")?.trim_end().split_once(' ')?;
	let (num, den) = timebase.split_once('/')?;
	Some(FrameTime {
		pts: pts.parse().ok()?,
		timebase_num: num.parse().ok()?,
		timebase_den: den.parse().ok()?,
	})
}

async fn probe(input: &Path, stall: &Stall) -> Result<Source, DecodeError> {
	let entries = "stream=width,height,pix_fmt,nb_frames,start_time,duration:stream_side_data=rotation:\
		 format=format_name:pixel_format";
	let mut command = Command::new("ffprobe");
	command
		.args(["-v", "error", "-select_streams", "V:0", "-show_pixel_formats"])
		.args(["-show_entries", entries, "-of", "json"])
		.arg(input)
		.kill_on_drop(true);
	let output = stall
		.limit(command.output())
		.await?
		.map_err(|e| DecodeError::ToolUnavailable(format!("ffprobe: {e}")))?;
	if !output.status.success() {
		return Err(DecodeError::Probe(String::from_utf8_lossy(&output.stderr).trim().to_string()));
	}
	let json: serde_json::Value =
		serde_json::from_slice(&output.stdout).map_err(|e| DecodeError::Probe(e.to_string()))?;

	let stream = json["streams"].get(0).ok_or(DecodeError::NoVideo)?;
	let dimension = |name: &str| match stream[name].as_u64() {
		Some(value @ 1..=MAX_DIMENSION) => Ok(value as u32),
		_ => Err(DecodeError::UnsupportedVideo(format!("{name} {}", stream[name]))),
	};
	let (mut width, mut height) = (dimension("width")?, dimension("height")?);
	let rotation = stream["side_data_list"]
		.as_array()
		.and_then(|list| list.iter().find_map(|side_data| side_data["rotation"].as_i64()))
		.unwrap_or(0);
	if rotation.rem_euclid(180) == 90 {
		std::mem::swap(&mut width, &mut height);
	}

	let pix_fmt = &stream["pix_fmt"];
	let bit_depth = json["pixel_formats"]
		.as_array()
		.and_then(|formats| formats.iter().find(|format| format["name"] == *pix_fmt))
		.and_then(|format| format["components"][0]["bit_depth"].as_u64());
	let format = match bit_depth {
		Some(1..=8) => YuvFormat::Nv12,
		Some(9..=10) => YuvFormat::P010,
		_ => return Err(DecodeError::UnsupportedVideo(format!("pixel format {pix_fmt}"))),
	};

	let declared_frames = stream["nb_frames"].as_str().and_then(|frames| frames.parse().ok());
	let declares_slots = json["format"]["format_name"] == "avi";

	let seconds = |name: &str| stream[name].as_str().and_then(|seconds| seconds.parse::<f64>().ok());
	let mov = json["format"]["format_name"].as_str().is_some_and(|name| name.starts_with("mov,"));
	let declared_end =
		seconds("start_time").zip(seconds("duration")).filter(|_| mov).map(|(start, length)| start + length);

	Ok(Source { width, height, format, declared_frames, declares_slots, declared_end })
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::test_process::{TestChild, TestCommand};

	const STALL: Duration = Duration::from_secs(60);
	const DEADLINE: Duration = Duration::from_secs(60);
	const VFR: &str = "settb=1/90000,setpts='(N+floor(N/8)+0.2*mod(N,3))/30/TB'";

	fn signal(name: &str, target: &str) {
		let output = std::process::Command::new("kill").args([name, "--", target]).test_output().unwrap();
		assert!(output.status.success(), "kill {name} {target} failed");
	}

	async fn by_deadline<F: Future>(work: F) -> F::Output {
		tokio::time::timeout(DEADLINE, work).await.expect("ran past the test deadline")
	}

	fn run(program: &str, args: &[&str], path: &Path) -> Vec<u8> {
		let output = std::process::Command::new(program).args(args).arg(path).test_output().unwrap();
		assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
		output.stdout
	}

	fn clip(dir: &Path, name: &str, pix_fmt: &str, extra: &[&str]) -> PathBuf {
		let path = dir.join(name);
		let source = "testsrc2=s=640x360:r=30:d=1";
		let mut args = vec!["-v", "error", "-f", "lavfi", "-i", source, "-vf", VFR, "-pix_fmt", pix_fmt];
		args.extend(["-c:v", "libx264", "-fps_mode", "passthrough", "-enc_time_base", "1/90000"]);
		args.extend(["-video_track_timescale", "90000", "-movflags", "+faststart"]);
		args.extend(extra);
		run("ffmpeg", &args, &path);
		path
	}

	fn probe_json(path: &Path, entries: &str) -> serde_json::Value {
		let args = ["-v", "error", "-select_streams", "V:0", "-show_entries", entries, "-of", "json"];
		serde_json::from_slice(&run("ffprobe", &args, path)).unwrap()
	}

	async fn decode(path: &Path) -> Result<(YuvDecoder, Vec<YuvFrame>), DecodeError> {
		by_deadline(async {
			let mut decoder = YuvDecoder::open(path, STALL).await?;
			let mut frames = Vec::new();
			while let Some(frame) = decoder.next_frame().await? {
				frames.push(frame);
			}
			Ok((decoder, frames))
		})
		.await
	}

	async fn assert_matches_ffprobe(path: &Path) -> (YuvDecoder, Vec<YuvFrame>) {
		let (decoder, frames) = decode(path).await.unwrap();
		let json = probe_json(path, "stream=width,height,pix_fmt:frame=pts_time");
		let stream = &json["streams"][0];
		let ten_bit = stream["pix_fmt"].as_str().unwrap().contains("10");
		assert_eq!(decoder.format(), if ten_bit { YuvFormat::P010 } else { YuvFormat::Nv12 });
		assert_eq!(u64::from(decoder.width()), stream["width"].as_u64().unwrap());
		assert_eq!(u64::from(decoder.height()), stream["height"].as_u64().unwrap());

		let expected = json["frames"].as_array().unwrap();
		assert_eq!(frames.len(), expected.len(), "{}", path.display());
		for (index, (frame, probed)) in frames.iter().zip(expected).enumerate() {
			let seconds: f64 = probed["pts_time"].as_str().unwrap().parse().unwrap();
			let error = (frame.time.seconds() - seconds).abs();
			assert!(error <= 0.001, "{} frame {index}: off by {error} s", path.display());
			assert_eq!(frame.data.len(), decoder.format().frame_bytes(decoder.width(), decoder.height()));
		}
		(decoder, frames)
	}

	#[tokio::test]
	async fn keeps_variable_frame_times_and_a_nonzero_start() {
		let dir = tempfile::tempdir().unwrap();
		let base = clip(dir.path(), "vfr.mp4", "yuv420p", &[]);
		let offset = dir.path().join("offset.mp4");
		let args = ["-v", "error", "-i", base.to_str().unwrap(), "-c", "copy", "-output_ts_offset", "5"];
		run("ffmpeg", &args, &offset);

		let (_, frames) = assert_matches_ffprobe(&offset).await;
		assert!((frames[0].time.seconds() - 5.0).abs() < 0.001);
	}

	#[tokio::test]
	async fn reports_where_the_last_frame_ends() {
		let dir = tempfile::tempdir().unwrap();
		let base = clip(dir.path(), "vfr.mp4", "yuv420p", &[]);
		for name in ["offset.mp4", "offset.mkv"] {
			let path = dir.path().join(name);
			let args = ["-v", "error", "-i", base.to_str().unwrap(), "-c", "copy", "-output_ts_offset", "5"];
			run("ffmpeg", &args, &path);

			let (decoder, frames) = decode(&path).await.unwrap();
			let timing = decoder.timing().expect("the source stores it");
			let json = probe_json(&path, "stream=start_time,duration:frame=pts_time,duration_time");
			let seconds = |value: &serde_json::Value| value.as_str().unwrap().parse::<f64>().unwrap();
			let probed = json["frames"].as_array().unwrap();
			assert_eq!(timing.durations.len(), frames.len());
			if name.ends_with(".mp4") {
				for (&ticks, frame) in timing.durations.iter().zip(probed) {
					let duration = FrameTime { pts: ticks, ..timing.end }.seconds();
					assert!((duration - seconds(&frame["duration_time"])).abs() <= 0.001, "{name}: {duration}");
				}
			} else {
				let starts = frames.iter().skip(1).map(|frame| frame.time.pts).chain([timing.end.pts]);
				for ((&ticks, frame), next) in timing.durations.iter().zip(&frames).zip(starts) {
					assert_eq!(frame.time.pts + ticks, next, "{name}");
				}
			}
			let expected = if name.ends_with(".mp4") {
				let track = &json["streams"][0];
				seconds(&track["start_time"]) + seconds(&track["duration"])
			} else {
				let last = probed.last().unwrap();
				seconds(&last["pts_time"]) + seconds(&last["duration_time"])
			};
			let end = timing.end.seconds();
			assert!((end - expected).abs() <= 0.001, "{name}: ends at {end}, not {expected}");
		}
	}

	#[tokio::test]
	async fn delivers_10_bit_samples_unchanged_in_p010() {
		let dir = tempfile::tempdir().unwrap();
		let path = clip(dir.path(), "ten.mp4", "yuv420p10le", &[]);
		let (_, frames) = assert_matches_ffprobe(&path).await;

		let args = ["-v", "error", "-i", path.to_str().unwrap(), "-frames:v", "1", "-f", "rawvideo"];
		let planar = run("ffmpeg", &args, Path::new("pipe:1"));
		let luma = 640 * 360 * 2;
		let sample = |bytes: &[u8]| u16::from_le_bytes([bytes[0], bytes[1]]);
		for (p010, source) in frames[0].data[..luma].chunks(2).zip(planar[..luma].chunks(2)) {
			assert_eq!(sample(p010), sample(source) << 6);
		}
	}

	#[tokio::test]
	async fn job_pipeline_keeps_samples_and_times_with_reused_storage() {
		let dir = tempfile::tempdir().unwrap();
		let hevc = dir.path().join("hevc.mp4");
		run("ffmpeg", &[
			"-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=0.5",
			"-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-tag:v", "hvc1",
			"-x265-params", "pools=1:log-level=error",
		], &hevc);
		let avc = clip(dir.path(), "avc.mp4", "yuv420p", &[]);
		for path in [hevc, avc] {
			let (baseline, frames) = decode(&path).await.unwrap();
			let mut decoder = YuvDecoder::open_for_job(&path, STALL).await.unwrap();
			let mut data = Vec::new();
			for expected in frames {
				assert_eq!(decoder.next_frame_into(&mut data).await.unwrap(), Some(expected.time));
				assert!(data == expected.data, "samples changed at {} s", expected.time.seconds());
			}
			assert!(decoder.next_frame_into(&mut data).await.unwrap().is_none());
			assert_eq!(decoder.timing().unwrap().durations, baseline.timing().unwrap().durations);
		}
	}

	#[tokio::test]
	async fn applies_source_rotation_to_the_frame_size() {
		let dir = tempfile::tempdir().unwrap();
		let base = clip(dir.path(), "flat.mp4", "yuv420p", &[]);
		let rotated = dir.path().join("rotated.mp4");
		let args = ["-v", "error", "-display_rotation", "90", "-i", base.to_str().unwrap(), "-c", "copy"];
		run("ffmpeg", &args, &rotated);

		let (decoder, frames) = decode(&rotated).await.unwrap();
		assert_eq!((decoder.width(), decoder.height(), frames.len()), (360, 640, 30));
	}

	#[tokio::test]
	async fn truncated_source_is_an_error_not_a_short_stream() {
		let dir = tempfile::tempdir().unwrap();
		let path = clip(dir.path(), "whole.mp4", "yuv420p", &[]);
		let bytes = std::fs::read(&path).unwrap();
		std::fs::write(&path, &bytes[..bytes.len() * 2 / 3]).unwrap();

		let error = decode(&path).await.err().expect("truncated input must fail");
		assert!(matches!(error, DecodeError::Media(_)), "{error}");
	}

	#[tokio::test]
	async fn stopped_ffmpeg_is_a_stall() {
		let dir = tempfile::tempdir().unwrap();
		let path = clip(dir.path(), "stall.mp4", "yuv420p", &[]);
		let mut decoder = by_deadline(YuvDecoder::open(&path, Duration::from_secs(2))).await.unwrap();
		assert!(by_deadline(decoder.next_frame()).await.unwrap().is_some());

		signal("-STOP", &decoder.child.id().unwrap().to_string());
		let error = loop {
			match by_deadline(decoder.next_frame()).await {
				Ok(Some(_)) => {}
				Ok(None) => panic!("a stopped ffmpeg ended the stream"),
				Err(error) => break error,
			}
		};
		assert!(matches!(error, DecodeError::Stalled(_)), "{error}");
	}

	fn assert_ffmpeg_accepts(path: &Path) {
		let output = std::process::Command::new("ffmpeg")
			.args(["-v", "error", "-xerror", "-i"])
			.arg(path)
			.args(["-f", "null", "-"])
			.test_output()
			.unwrap();
		assert!(output.status.success() && output.stderr.is_empty(), "ffmpeg must not notice the cut");
	}

	#[tokio::test]
	async fn mp4_cut_between_packets_is_an_error() {
		let dir = tempfile::tempdir().unwrap();
		let path = clip(dir.path(), "whole.mp4", "yuv420p", &[]);
		let args = ["-v", "error", "-select_streams", "V:0", "-show_entries", "packet=pos", "-of", "json"];
		let json: serde_json::Value = serde_json::from_slice(&run("ffprobe", &args, &path)).unwrap();
		let cut: usize = json["packets"][15]["pos"].as_str().unwrap().parse().unwrap();
		std::fs::write(&path, &std::fs::read(&path).unwrap()[..cut]).unwrap();

		assert_ffmpeg_accepts(&path);
		let error = decode(&path).await.err().expect("a short stream must fail");
		assert!(error.to_string().contains("15 of 30 declared frames"), "{error}");
	}

	#[tokio::test]
	async fn matroska_cut_between_clusters_is_an_error() {
		let dir = tempfile::tempdir().unwrap();
		let source = clip(dir.path(), "whole.mp4", "yuv420p", &[]);
		let path = dir.path().join("whole.mkv");
		let args =
			["-v", "error", "-i", source.to_str().unwrap(), "-c", "copy", "-cluster_time_limit", "100"];
		run("ffmpeg", &args, &path);
		let bytes = std::fs::read(&path).unwrap();
		let clusters: Vec<usize> =
			(0..bytes.len() - 4).filter(|&at| bytes[at..at + 4] == [0x1f, 0x43, 0xb6, 0x75]).collect();
		std::fs::write(&path, &bytes[..clusters[clusters.len() / 2]]).unwrap();

		let error = decode(&path).await.err().expect("a short stream must fail");
		assert!(error.to_string().contains("ended prematurely"), "{error}");
	}

	#[tokio::test]
	async fn edit_list_trim_is_not_a_short_stream() {
		let dir = tempfile::tempdir().unwrap();
		let source = clip(dir.path(), "whole.mp4", "yuv420p", &[]);
		let path = dir.path().join("trimmed.mp4");
		let args = ["-v", "error", "-ss", "0.5", "-i", source.to_str().unwrap(), "-c", "copy"];
		run("ffmpeg", &args, &path);

		let (_, frames) = decode(&path).await.unwrap();
		let json = probe_json(&path, "stream=nb_frames");
		let declared: usize = json["streams"][0]["nb_frames"].as_str().unwrap().parse().unwrap();
		assert!(frames.len() < declared, "{} of {declared}", frames.len());
	}

	fn avi(dir: &Path, name: &str, filter: &str) -> PathBuf {
		let path = dir.join(name);
		let source = "testsrc2=s=320x180:r=30:d=2";
		let mut args = vec!["-v", "error", "-f", "lavfi", "-i", source, "-vf", filter];
		args.extend(["-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-bf", "2"]);
		run("ffmpeg", &args, &path);
		path
	}

	#[tokio::test]
	async fn avi_cut_between_packets_is_an_error() {
		let dir = tempfile::tempdir().unwrap();
		let path = avi(dir.path(), "whole.avi", "null");
		let args = ["-v", "error", "-select_streams", "V:0", "-show_entries", "packet=pos", "-of", "json"];
		let json: serde_json::Value = serde_json::from_slice(&run("ffprobe", &args, &path)).unwrap();
		let cut: usize = json["packets"][30]["pos"].as_str().unwrap().parse().unwrap();
		std::fs::write(&path, &std::fs::read(&path).unwrap()[..cut]).unwrap();

		assert_ffmpeg_accepts(&path);
		let error = decode(&path).await.err().expect("a short stream must fail");
		assert!(error.to_string().contains("of 60 declared frames"), "{error}");
	}

	#[tokio::test]
	async fn variable_rate_avi_with_empty_slots_is_not_a_short_stream() {
		let dir = tempfile::tempdir().unwrap();
		let path = avi(dir.path(), "vfr.avi", VFR);

		let (_, frames) = decode(&path).await.unwrap();
		let json = probe_json(&path, "stream=nb_frames");
		let declared: usize = json["streams"][0]["nb_frames"].as_str().unwrap().parse().unwrap();
		assert!(frames.len() < declared, "{} of {declared}", frames.len());
	}

	fn scripted(script: &str, limit: Duration) -> YuvDecoder {
		let mut command = Command::new("sh");
		command.args(["-c", script]);
		let source = Source {
			width: 64,
			height: 64,
			format: YuvFormat::Nv12,
			declared_frames: None,
			declares_slots: false,
			declared_end: None,
		};
		YuvDecoder::spawn(command, Path::new("scripted"), source, Stall::new(limit)).unwrap()
	}

	async fn assert_stalls(script: &str) {
		let mut decoder = scripted(script, Duration::from_secs(2));
		let result = by_deadline(decoder.next_frame()).await;
		assert!(matches!(result, Err(DecodeError::Stalled(_))), "the frame did not stall");
	}

	#[tokio::test]
	async fn trickle_of_bytes_without_a_frame_is_a_stall() {
		assert_stalls("while printf x; do sleep 0.2; done").await;
	}

	#[tokio::test]
	async fn frame_bytes_and_time_share_one_limit() {
		assert_stalls("sleep 1.5; head -c 6144 /dev/zero; sleep 1.5; echo 'pts 0 1/30' >&2; exec sleep 5")
			.await;
	}

	#[tokio::test]
	async fn a_delayed_loop_still_times_out() {
		let stall = Stall::new(Duration::from_secs(1));
		let delays = async {
			for _ in 0..30 {
				tokio::time::sleep(Duration::from_millis(1)).await;
				std::thread::sleep(Duration::from_millis(600));
			}
		};
		tokio::select! {
			result = stall.limit(std::future::pending::<()>()) => {
				assert!(matches!(result, Err(DecodeError::Stalled(_))));
			}
			() = delays => panic!("scheduling delays kept the stall timer from expiring"),
		}
	}

	#[tokio::test]
	async fn stopped_time_does_not_count_toward_the_stall() {
		const CHILD: &str = "SPATIAL_MAKER_PAUSED_CHILD";
		if let Some(resume) = std::env::var_os(CHILD) {
			let resume = PathBuf::from(resume);
			let stall = Stall::new(Duration::from_secs(3));
			std::fs::write(resume.with_extension("ready"), []).unwrap();
			stall.limit(async {
				while !resume.exists() {
					tokio::time::sleep(TICK).await;
				}
			}).await.unwrap();
			return;
		}

		let dir = tempfile::tempdir().unwrap();
		let resume = dir.path().join("resume");
		let mut child = TestChild::spawn(
			std::process::Command::new(std::env::current_exe().unwrap())
				.args(["decode::tests::stopped_time_does_not_count_toward_the_stall", "--exact"])
				.env(CHILD, &resume),
		).unwrap();
		while !resume.with_extension("ready").exists() {
			assert!(child.try_wait().unwrap().is_none(), "the child exited before it was ready");
			std::thread::sleep(TICK);
		}

		let group = format!("-{}", child.id());
		std::thread::sleep(Duration::from_millis(500));
		signal("-STOP", &group);
		std::thread::sleep(Duration::from_secs(4));
		signal("-CONT", &group);
		std::thread::sleep(Duration::from_millis(2500));
		std::fs::write(resume, []).unwrap();

		let output = child.wait_with_output().unwrap();
		assert!(output.status.success(), "the pause was counted as a stall: {}", String::from_utf8_lossy(&output.stdout));
	}

	#[tokio::test]
	#[ignore = "needs: uv run scripts/make_stereo_fixtures.py samples/stereo"]
	async fn stereo_fixtures_match_ffprobe() {
		let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("samples/stereo");
		let mut clips = 0;
		for entry in std::fs::read_dir(dir).expect("generate the fixtures first") {
			let path = entry.unwrap().path();
			if path.extension().is_some_and(|extension| extension == "mp4") {
				let (decoder, frames) = assert_matches_ffprobe(&path).await;
				println!("{} {:?} {} frames", path.display(), decoder.format(), frames.len());
				clips += 1;
			}
		}
		assert_eq!(clips, 9);
	}
}
