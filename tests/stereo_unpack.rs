#![cfg(all(target_os = "macos", feature = "coreml"))]

mod common;

use common::TestCommand;
use spatial_maker::decode::{YuvDecoder, YuvFormat};
use spatial_maker::eyes::EyeSplitter;
use spatial_maker::job::{EyeOrder, Fullness, Packing};
use spatial_maker::spatial_video::{
	ColorTags, PixelFormat, Projection, SpatialMetadata, SpatialVideoWriter, VideoFormat,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const BINARY: &str = env!("CARGO_BIN_EXE_spatial-maker");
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
	let output = command.test_output().unwrap();
	assert!(output.status.success(), "{command:?}: {}", String::from_utf8_lossy(&output.stderr));
	output.stdout
}

fn frame_spans(path: &Path) -> Vec<(f64, f64)> {
	let mut command = Command::new("ffprobe");
	command
		.args(["-v", "error", "-select_streams", "V:0", "-show_frames"])
		.args(["-show_entries", "frame=pts_time,duration_time", "-of", "csv=p=0"])
		.arg(path);
	String::from_utf8(run(&mut command))
		.unwrap()
		.lines()
		.filter_map(|line| {
			let mut fields = line.split(',').map(str::parse);
			Some((fields.next()?.ok()?, fields.next()?.ok()?))
		})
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
		bit_rate: None,
	};
	let mut writer = SpatialVideoWriter::new(output, None, &format, &SpatialMetadata::default()).unwrap();
	while let Some(frame) = decoder.next_frame().await.unwrap() {
		let [left, right] = splitter.split(&frame.data);
		writer.append_raw(&left, &right, frame.time).unwrap();
	}
	match decoder.timing() {
		Some(timing) => writer.finish_with(timing).unwrap(),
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

fn assert_same_frames(source: &Path, output: &Path, name: &str) {
	let (expected, written) = (frame_spans(source), frame_spans(output));
	assert_eq!(written.len(), expected.len(), "{name} frame count");
	let offset = written[0].0 - expected[0].0;
	for (index, (&(time, duration), &(source_time, source_duration))) in
		written.iter().zip(&expected).enumerate()
	{
		let moved = time - source_time - offset;
		assert!(moved.abs() <= 0.001, "{name} frame {index}: {moved} s off its time");
		let longer = duration - source_duration;
		assert!(longer.abs() <= 0.001, "{name} frame {index}: lasts {duration} s, not {source_duration} s");
	}
	let error = video_length(output) - video_length(source);
	assert!(error.abs() <= 0.001, "{name}: the video ends {error} s off");
}

fn run_job(source: &Path, output: &Path, packing: Packing, fullness: Fullness, eye_order: &str) -> (u32, u32) {
	let work_dir = output.parent().unwrap();
	let job = serde_json::json!({
		"contract": 1,
		"mode": "existing_stereo",
		"source": source,
		"output": output,
		"work_dir": work_dir,
		"stereo": {
			"packing": match packing {
				Packing::SideBySide => "side_by_side",
				Packing::TopBottom => "top_bottom",
			},
			"fullness": match fullness {
				Fullness::Full => "full",
				Fullness::Half => "half",
			},
			"eye_order": eye_order,
		},
		"projection": {"kind": "half_equirect", "hfov": null},
		"tracks": {"audio": "copy", "subtitles": "copy"},
		"video": {"bit_rate": null, "max_bit_rate": null},
		"limits": {"stall_seconds": 60, "max_output_bytes": 1_000_000_000u64}
	});
	let file = work_dir.join("job.json");
	std::fs::write(&file, job.to_string()).unwrap();
	let stdout = run(Command::new(BINARY).args(["job", "run"]).arg(file));
	let stdout = String::from_utf8(stdout).unwrap();
	let result: serde_json::Value = serde_json::from_str(stdout.lines().last().unwrap()).unwrap();
	run(Command::new(BINARY).arg("verify").arg(output).arg("--source").arg(source).args([
		"--json", "--projection", "half_equirect", "--eye-order", eye_order,
		"--packing", job["stereo"]["packing"].as_str().unwrap(),
		"--fullness", job["stereo"]["fullness"].as_str().unwrap(),
	]));
	["eye_width", "eye_height"].map(|key| result[key].as_u64().unwrap() as u32).into()
}

#[test]
#[ignore = "needs: uv run scripts/make_stereo_fixtures.py samples/stereo"]
fn job_run_keeps_frame_times_and_eyes_of_the_fixtures() {
	let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("samples/stereo");
	for pair in CLIPS.chunks(2) {
		std::thread::scope(|scope| {
			for &(name, packing, fullness) in pair {
				let fixture = fixtures.join(format!("{name}.mp4"));
				scope.spawn(move || {
					let dir = tempfile::tempdir().unwrap();
					let root = dir.path().canonicalize().unwrap();
					let source = fixture;
					for (eye_order, expected) in [("left_first", Eyes::InOrder), ("right_first", Eyes::Swapped)] {
						let work_dir = root.join(eye_order);
						std::fs::create_dir(&work_dir).unwrap();
						let output = work_dir.join("spatial.mov");
						let (width, height) = run_job(&source, &output, packing, fullness, eye_order);
						assert_same_frames(&source, &output, name);
						let halves = source_halves(&source, packing, width, height);
						assert_eq!(assignment(&output, &halves, width, height), expected, "{name}");
					}
				});
			}
		});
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

fn clip_ending_on(dir: &Path, name: &str, filter: &str, b_frames: &str, last_ticks: u32) -> PathBuf {
	let even = dir.join(format!("{name}-even.mp4"));
	let source = "testsrc2=s=320x180:r=30:d=0.5";
	let mut args = vec!["-f", "lavfi", "-i", source, "-vf", filter, "-c:v", "libx264", "-bf", b_frames];
	args.extend(["-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-enc_time_base", "1/90000"]);
	args.extend(["-video_track_timescale", "90000"]);
	ffmpeg(&args, &even);
	let path = dir.join(format!("{name}.mp4"));
	let last = format!("setts=pts=PTS:dts=DTS:duration='if(eq(N,14),{last_ticks},DURATION)'");
	ffmpeg(&["-i", even.to_str().unwrap(), "-c", "copy", "-bsf:v", &last], &path);
	path
}

#[tokio::test]
async fn every_frame_keeps_its_source_time_and_duration() {
	const EVEN: &str = "null";
	const VARIABLE: &str = "settb=1/90000,setpts='(N+floor(N/8)+0.2*mod(N,3))/30/TB'";
	let dir = tempfile::tempdir().unwrap();
	for (name, filter, b_frames, last_ticks) in [
		("long", EVEN, "0", 90000),
		("short", EVEN, "0", 900),
		("b_long", EVEN, "2", 90000),
		("b_short", EVEN, "2", 900),
		("vfr_b_long", VARIABLE, "2", 90000),
		("vfr_b_short", VARIABLE, "2", 900),
	] {
		let source = clip_ending_on(dir.path(), name, filter, b_frames, last_ticks);
		let last = frame_spans(&source).last().unwrap().1;
		assert!((last - f64::from(last_ticks) / 90000.0).abs() < 0.001, "{name}: the clip ends on {last} s");

		let output = dir.path().join(format!("{name}.mov"));
		unpack(&source, &output, Packing::SideBySide, Fullness::Full, EyeOrder::LeftFirst).await;
		assert!(has_b_frames(&output), "{name}: the test needs a reordered output");
		assert_same_frames(&source, &output, name);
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
