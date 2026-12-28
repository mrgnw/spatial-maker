use crate::error::SpatialError;
use std::fmt;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdout, Command};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

const STALL_TICK: Duration = Duration::from_millis(250);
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
}

pub struct YuvDecoder {
	input: PathBuf,
	declared_frames: Option<u64>,
	width: u32,
	height: u32,
	format: YuvFormat,
	stall: Duration,
	child: Child,
	stdout: ChildStdout,
	times: mpsc::Receiver<FrameTime>,
	errors: JoinHandle<String>,
	frames: u64,
	ended: bool,
}

impl YuvDecoder {
	pub async fn open(input: &Path, stall: Duration) -> Result<Self, DecodeError> {
		let source = probe(input, stall).await?;
		let Source { width, height, format, .. } = source;

		let mut command = Command::new("ffmpeg");
		command
			.args(["-v", "error", "-nostats", "-xerror", "-copyts", "-i"])
			.arg(input)
			.args(["-map", "0:V:0", "-vf", &format!("scale={width}:{height}")])
			.args(["-fps_mode", "passthrough", "-enc_time_base:v", "filter"])
			.args(["-stats_enc_pre:v", "pipe:2", "-stats_enc_pre_fmt:v", "pts {pts} {tb}"])
			.args(["-pix_fmt", format.pix_fmt(), "-f", "rawvideo", "pipe:1"]);
		Self::spawn(command, input, source, stall)
	}

	fn spawn(
		mut command: Command,
		input: &Path,
		source: Source,
		stall: Duration,
	) -> Result<Self, DecodeError> {
		let Source { width, height, format, declared_frames } = source;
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

	pub async fn next_frame(&mut self) -> Result<Option<YuvFrame>, DecodeError> {
		assert!(!self.ended, "next_frame called after the stream ended or failed");
		self.ended = true;

		let mut data = vec![0; self.format.frame_bytes(self.width, self.height)];
		let filled = before_stall(self.stall, read_full(&mut self.stdout, &mut data))
			.await?
			.map_err(|e| DecodeError::Media(format!("cannot read frames: {e}")))?;

		if filled < data.len() {
			self.finish().await?;
			return match filled {
				0 => Ok(None),
				_ => Err(DecodeError::Media(format!("partial frame of {filled} bytes"))),
			};
		}

		let time = before_stall(self.stall, self.times.recv())
			.await?
			.ok_or_else(|| DecodeError::Media("frame without a presentation time".to_string()))?;
		self.frames += 1;
		self.ended = false;
		Ok(Some(YuvFrame { time, data }))
	}

	async fn finish(&mut self) -> Result<(), DecodeError> {
		let mut missing = 0u64;
		while before_stall(self.stall, self.times.recv()).await?.is_some() {
			missing += 1;
		}
		let status = before_stall(self.stall, self.child.wait())
			.await?
			.map_err(|e| DecodeError::Media(format!("cannot wait for ffmpeg: {e}")))?;
		let errors = before_stall(self.stall, &mut self.errors)
			.await?
			.map_err(|e| DecodeError::Media(format!("cannot read ffmpeg errors: {e}")))?;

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

	async fn check_complete(&self) -> Result<(), DecodeError> {
		let Some(declared) = self.declared_frames.filter(|&declared| self.frames < declared) else {
			return Ok(());
		};
		let present = count_packets(&self.input, self.stall).await?;
		if present < declared {
			return Err(DecodeError::Media(format!(
				"short stream: the file holds {present} of {declared} declared frames"
			)));
		}
		Ok(())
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

async fn count_packets(input: &Path, stall: Duration) -> Result<u64, DecodeError> {
	let mut child = Command::new("ffprobe")
		.args(["-v", "error", "-ignore_editlist", "1", "-select_streams", "V:0"])
		.args(["-show_entries", "packet=stream_index", "-of", "csv=p=0"])
		.arg(input)
		.stdin(Stdio::null())
		.stdout(Stdio::piped())
		.stderr(Stdio::null())
		.kill_on_drop(true)
		.spawn()
		.map_err(|e| DecodeError::ToolUnavailable(format!("ffprobe: {e}")))?;
	let mut lines = BufReader::new(child.stdout.take().expect("stdout is piped")).lines();
	let read_error = |e| DecodeError::Media(format!("cannot count packets: {e}"));
	let mut packets = 0;
	while before_stall(stall, lines.next_line()).await?.map_err(read_error)?.is_some() {
		packets += 1;
	}
	let status = before_stall(stall, child.wait()).await?.map_err(read_error)?;
	if !status.success() {
		return Err(DecodeError::Media(format!("cannot count packets: ffprobe {status}")));
	}
	Ok(packets)
}

async fn before_stall<F: Future>(stall: Duration, work: F) -> Result<F::Output, DecodeError> {
	let mut work = std::pin::pin!(work);
	let mut running = Duration::ZERO;
	let mut last = Instant::now();
	while running < stall {
		if let Ok(done) = tokio::time::timeout(STALL_TICK, &mut work).await {
			return Ok(done);
		}
		let elapsed = last.elapsed();
		last = Instant::now();
		running = if elapsed > 2 * STALL_TICK { Duration::ZERO } else { running + elapsed };
	}
	Err(DecodeError::Stalled(stall))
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

async fn probe(input: &Path, stall: Duration) -> Result<Source, DecodeError> {
	let entries =
		"stream=width,height,pix_fmt,nb_frames:stream_side_data=rotation:format=format_name:pixel_format";
	let mut command = Command::new("ffprobe");
	command
		.args(["-v", "error", "-select_streams", "V:0", "-show_pixel_formats"])
		.args(["-show_entries", entries, "-of", "json"])
		.arg(input)
		.kill_on_drop(true);
	let output = before_stall(stall, command.output())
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

	let mov = json["format"]["format_name"].as_str().is_some_and(|name| name.starts_with("mov,"));
	let declared_frames = stream["nb_frames"].as_str().filter(|_| mov).and_then(|frames| frames.parse().ok());

	Ok(Source { width, height, format, declared_frames })
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::io::{BufRead, Write};
	use std::os::unix::process::CommandExt;

	const STALL: Duration = Duration::from_secs(60);
	const VFR: &str = "settb=1/90000,setpts='(N+floor(N/8)+0.2*mod(N,3))/30/TB'";

	fn run(program: &str, args: &[&str], path: &Path) -> Vec<u8> {
		let output = std::process::Command::new(program).args(args).arg(path).output().unwrap();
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
		let mut decoder = YuvDecoder::open(path, STALL).await?;
		let mut frames = Vec::new();
		while let Some(frame) = decoder.next_frame().await? {
			frames.push(frame);
		}
		Ok((decoder, frames))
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
		let mut decoder = YuvDecoder::open(&path, Duration::from_secs(2)).await.unwrap();
		assert!(decoder.next_frame().await.unwrap().is_some());

		let pid = decoder.child.id().unwrap().to_string();
		assert!(std::process::Command::new("kill").args(["-STOP", &pid]).status().unwrap().success());
		let error = loop {
			match decoder.next_frame().await {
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
			.output()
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

	#[tokio::test]
	async fn trickle_of_bytes_without_a_frame_is_a_stall() {
		let mut command = Command::new("sh");
		command.args(["-c", "while printf x; do sleep 0.2; done"]);
		let source = Source { width: 64, height: 64, format: YuvFormat::Nv12, declared_frames: None };
		let mut decoder =
			YuvDecoder::spawn(command, Path::new("trickle"), source, Duration::from_secs(2)).unwrap();

		let result = tokio::time::timeout(Duration::from_secs(10), decoder.next_frame())
			.await
			.expect("a trickle of bytes never stalled");
		assert!(matches!(result, Err(DecodeError::Stalled(_))));
	}

	#[tokio::test]
	async fn stopped_time_does_not_count_toward_the_stall() {
		const CHILD: &str = "SPATIAL_MAKER_PAUSED_CHILD";
		if std::env::var_os(CHILD).is_some() {
			println!("waiting");
			let mut byte = [0];
			let read = before_stall(Duration::from_secs(3), tokio::io::stdin().read_exact(&mut byte)).await;
			read.unwrap().unwrap();
			return;
		}

		let mut child = std::process::Command::new(std::env::current_exe().unwrap())
			.args(["decode::tests::stopped_time_does_not_count_toward_the_stall", "--exact", "--nocapture"])
			.env(CHILD, "1")
			.process_group(0)
			.stdin(Stdio::piped())
			.stdout(Stdio::piped())
			.spawn()
			.unwrap();
		let mut output = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
		assert!(output.any(|line| line.unwrap().contains("waiting")));

		let group = format!("-{}", child.id());
		let signal = |name: &str| {
			let status = std::process::Command::new("kill").args([name, "--", &group]).status().unwrap();
			assert!(status.success());
		};
		std::thread::sleep(Duration::from_millis(500));
		signal("-STOP");
		std::thread::sleep(Duration::from_secs(4));
		signal("-CONT");
		std::thread::sleep(Duration::from_millis(2500));
		child.stdin.take().unwrap().write_all(b"x").unwrap();

		output.for_each(drop);
		assert!(child.wait().unwrap().success(), "the pause was counted as a stall");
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
