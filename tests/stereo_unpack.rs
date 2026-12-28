#![cfg(all(target_os = "macos", feature = "coreml"))]

use spatial_maker::decode::{YuvDecoder, YuvFormat};
use spatial_maker::eyes::EyeSplitter;
use spatial_maker::job::{EyeOrder, Fullness, Packing};
use spatial_maker::spatial_video::{
	ColorTags, PixelFormat, Projection, SpatialMetadata, SpatialVideoWriter, VideoFormat,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const CLIPS: [(&str, Packing, Fullness); 8] = [
	("sbs", Packing::SideBySide, Fullness::Full),
	("hsbs", Packing::SideBySide, Fullness::Half),
	("ou", Packing::TopBottom, Fullness::Full),
	("hou", Packing::TopBottom, Fullness::Half),
	("vr180_sbs", Packing::SideBySide, Fullness::Full),
	("sbs_10bit_hevc", Packing::SideBySide, Fullness::Full),
	("sbs_vfr", Packing::SideBySide, Fullness::Full),
	("sbs_multitrack", Packing::SideBySide, Fullness::Full),
];

#[derive(Debug, PartialEq)]
enum Eyes {
	InOrder,
	Swapped,
}

fn run(command: &mut Command) -> Vec<u8> {
	let output = command.output().unwrap();
	assert!(output.status.success(), "{command:?}: {}", String::from_utf8_lossy(&output.stderr));
	output.stdout
}

fn frame_seconds(path: &Path) -> Vec<f64> {
	let mut command = Command::new("ffprobe");
	command
		.args(["-v", "error", "-select_streams", "V:0", "-show_entries", "frame=pts_time"])
		.args(["-of", "default=nw=1:nk=1"])
		.arg(path);
	String::from_utf8(run(&mut command))
		.unwrap()
		.split_whitespace()
		.map(|time| time.parse().unwrap())
		.collect()
}

fn decode(path: &Path, map: &str, filter: &str) -> Vec<u8> {
	let mut command = Command::new("ffmpeg");
	command
		.args(["-v", "error", "-i"])
		.arg(path)
		.args(["-map", map, "-vf", filter, "-fps_mode", "passthrough"])
		.args(["-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]);
	run(&mut command)
}

async fn unpack(
	source: &Path,
	output: &Path,
	packing: Packing,
	fullness: Fullness,
	eye_order: EyeOrder,
) -> (u32, u32) {
	let mut decoder = YuvDecoder::open(source, Duration::from_secs(60)).await.unwrap();
	let splitter =
		EyeSplitter::new(decoder.format(), decoder.width(), decoder.height(), packing, fullness, eye_order)
			.unwrap();
	let (width, height) = splitter.eye_size();
	let format = VideoFormat {
		width,
		height,
		pixel_format: match decoder.format() {
			YuvFormat::Nv12 => PixelFormat::Nv12,
			YuvFormat::P010 => PixelFormat::P010,
		},
		projection: Projection::Rectilinear,
		color: ColorTags::BT709,
	};
	let mut writer = SpatialVideoWriter::new(output, None, &format, &SpatialMetadata::default()).unwrap();
	while let Some(frame) = decoder.next_frame().await.unwrap() {
		let [left, right] = splitter.split(&frame.data);
		writer.append_raw(&left, &right, frame.time).unwrap();
	}
	match decoder.end() {
		Some(end) => writer.finish_at(end).unwrap(),
		None => writer.finish().unwrap(),
	}
	(width, height)
}

fn source_halves(source: &Path, packing: Packing, width: u32, height: u32) -> [Vec<u8>; 2] {
	let (crop, second) = match packing {
		Packing::SideBySide => ("crop=iw/2:ih", "iw/2:0"),
		Packing::TopBottom => ("crop=iw:ih/2", "0:ih/2"),
	};
	["0:0", second].map(|at| decode(source, "0:V:0", &format!("{crop}:{at},scale={width}:{height}")))
}

fn error(a: &[u8], b: &[u8]) -> f64 {
	a.iter().zip(b).map(|(&x, &y)| f64::from(x.abs_diff(y))).sum::<f64>() / a.len() as f64
}

fn assignment(output: &Path, halves: &[Vec<u8>; 2], width: u32, height: u32) -> Eyes {
	let frame = (width * height * 3 / 2) as usize;
	let views = ["left", "right"].map(|view| decode(output, &format!("0:v:0:vpos:{view}"), "null"));
	let mut found = Vec::new();
	for (view, decoded) in views.iter().enumerate() {
		assert_eq!(decoded.len(), halves[view].len(), "view {view} frame count");
		for (index, picture) in decoded.chunks_exact(frame).enumerate() {
			let [first, second] = [0, 1].map(|half| error(picture, &halves[half][index * frame..][..frame]));
			let (near, far, half) = if first < second { (first, second, 0) } else { (second, first, 1) };
			assert!(near * 2.0 < far, "view {view} frame {index}: {first:.2} and {second:.2}");
			found.push(if half == view { Eyes::InOrder } else { Eyes::Swapped });
		}
	}
	let first = found.swap_remove(0);
	assert!(found.iter().all(|eyes| *eyes == first), "the eyes change places between frames");
	first
}

fn assert_same_times(source: &Path, output: &Path, name: &str) {
	let (expected, written) = (frame_seconds(source), frame_seconds(output));
	assert_eq!(written.len(), expected.len(), "{name} frame count");
	let offset = written[0] - expected[0];
	let worst = written.iter().zip(&expected).map(|(w, e)| (w - e - offset).abs()).fold(0.0, f64::max);
	println!("{name}: {} frames, worst time error {:.6} ms", written.len(), worst * 1000.0);
	assert!(worst <= 0.001, "{name}: a frame time is off by {worst} s");
	let error = video_length(output) - video_length(source);
	assert!(error.abs() <= 0.001, "{name}: the video ends {error} s off");
}

#[tokio::test]
#[ignore = "needs: uv run scripts/make_stereo_fixtures.py samples/stereo"]
async fn unpacked_fixtures_keep_frame_times_and_eyes() {
	let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("samples/stereo");
	let dir = tempfile::tempdir().unwrap();
	for (name, packing, fullness) in CLIPS {
		let source = fixtures.join(format!("{name}.mp4"));
		for (eye_order, expected) in
			[(EyeOrder::LeftFirst, Eyes::InOrder), (EyeOrder::RightFirst, Eyes::Swapped)]
		{
			let output = dir.path().join(format!("{name}-{expected:?}.mov"));
			let (width, height) = unpack(&source, &output, packing, fullness, eye_order).await;
			assert_same_times(&source, &output, name);
			let halves = source_halves(&source, packing, width, height);
			assert_eq!(assignment(&output, &halves, width, height), expected, "{name}");
		}
	}
}

fn ffmpeg(args: &[&str], output: &Path) {
	run(Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).arg(output));
}

fn video_length(path: &Path) -> f64 {
	let mut command = Command::new("ffprobe");
	command
		.args(["-v", "error", "-select_streams", "V:0", "-show_entries", "stream=duration"])
		.args(["-of", "default=nw=1:nk=1"])
		.arg(path);
	String::from_utf8(run(&mut command)).unwrap().trim().parse().unwrap()
}

fn clip_ending_on(dir: &Path, name: &str, b_frames: &str, last_ticks: u32) -> PathBuf {
	let even = dir.join(format!("{name}-even.mp4"));
	let source = "testsrc2=s=320x180:r=30:d=0.5";
	let args = ["-f", "lavfi", "-i", source, "-c:v", "libx264", "-bf", b_frames, "-pix_fmt", "yuv420p"];
	ffmpeg(&[&args[..], &["-video_track_timescale", "90000"]].concat(), &even);
	let path = dir.join(format!("{name}.mp4"));
	let filter = format!("setts=pts=PTS:dts=DTS:duration='if(eq(N,14),{last_ticks},DURATION)'");
	ffmpeg(&["-i", even.to_str().unwrap(), "-c", "copy", "-bsf:v", &filter], &path);
	path
}

#[tokio::test]
async fn the_last_frame_keeps_its_source_duration() {
	let dir = tempfile::tempdir().unwrap();
	let cases = [("long", "0", 90000), ("short", "0", 900), ("b_long", "2", 90000), ("b_short", "2", 900)];
	for (name, b_frames, last_ticks) in cases {
		let source = clip_ending_on(dir.path(), name, b_frames, last_ticks);
		let length = video_length(&source);
		let made = 14.0 / 30.0 + f64::from(last_ticks) / 90000.0;
		assert!((length - made).abs() < 0.001, "{name}: the clip lasts {length}");

		let output = dir.path().join(format!("{name}.mov"));
		unpack(&source, &output, Packing::SideBySide, Fullness::Full, EyeOrder::LeftFirst).await;
		assert_same_times(&source, &output, name);
		assert!(has_b_frames(&output), "{name}: the test needs a reordered output");
		let last = last_frame_duration(&output);
		let expected = f64::from(last_ticks) / 90000.0;
		assert!((last - expected).abs() <= 0.001, "{name}: the last presented frame lasts {last} s");
	}
}

fn has_b_frames(path: &Path) -> bool {
	let mut command = Command::new("ffprobe");
	command
		.args(["-v", "error", "-select_streams", "V:0", "-show_entries", "stream=has_b_frames"])
		.args(["-of", "default=nw=1:nk=1"])
		.arg(path);
	String::from_utf8(run(&mut command)).unwrap().trim() != "0"
}

fn last_frame_duration(path: &Path) -> f64 {
	let mut command = Command::new("ffprobe");
	command
		.args(["-v", "error", "-select_streams", "V:0", "-show_entries", "frame=duration_time"])
		.args(["-of", "default=nw=1:nk=1"])
		.arg(path);
	String::from_utf8(run(&mut command)).unwrap().split_whitespace().last().unwrap().parse().unwrap()
}
