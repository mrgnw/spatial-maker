#![cfg(all(target_os = "macos", feature = "coreml"))]

mod common;

use common::TestCommand;
use serde_json::{json, Value};
use spatial_maker::decode::FrameTime;
use spatial_maker::spatial_video::{
	ColorTags, PixelFormat, Projection, SpatialMetadata, SpatialVideoWriter, VideoFormat,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const BINARY: &str = env!("CARGO_BIN_EXE_spatial-maker");

fn ffmpeg(args: &[&str], output: &Path) {
	let status = Command::new("ffmpeg")
		.args(["-v", "error"])
		.args(args)
		.arg(output)
		.test_output()
		.unwrap().status;
	assert!(status.success(), "ffmpeg could not make {}", output.display());
}

fn spatial_clip(dir: &Path) -> PathBuf {
	let path = dir.join("spatial.mov");
	let format = VideoFormat {
		width: 320,
		height: 240,
		pixel_format: PixelFormat::Nv12,
		projection: Projection::HalfEquirectangular,
		color: ColorTags::BT709,
		bit_rate: None,
	};
	let metadata = SpatialMetadata {
		horizontal_fov_degrees: Some(180.0),
		..SpatialMetadata::default()
	};
	let eye = vec![128; PixelFormat::Nv12.frame_bytes(320, 240)];
	let mut writer = SpatialVideoWriter::new(&path, None, &format, &metadata).unwrap();
	for pts in 0..6 {
		let time = FrameTime { pts, timebase_num: 1, timebase_den: 30 };
		writer.append_raw(&eye, &eye, time).unwrap();
	}
	writer.finish().unwrap();
	path
}

#[track_caller]
fn verify(file: &Path, options: &[&str]) -> Value {
	let output = Command::new(BINARY)
		.arg("verify")
		.arg(file)
		.arg("--json")
		.args(options)
		.test_output()
		.unwrap();
	let stdout = String::from_utf8(output.stdout).unwrap();
	assert_eq!(stdout.lines().count(), 1, "{stdout}");
	let report: Value = serde_json::from_str(&stdout).unwrap();
	assert_eq!(report["contract"], 1);
	assert_eq!(report.as_object().unwrap().len(), 9, "{report}");
	let expected_code = i32::from(report["ok"] != true);
	assert_eq!(output.status.code(), Some(expected_code), "{report}");
	report
}

#[test]
fn spatial_video_is_read_back() {
	let dir = tempfile::tempdir().unwrap();
	let report = verify(&spatial_clip(dir.path()), &[]);
	assert_eq!(report["ok"], true, "{report}");
	assert_eq!(report["reason"], Value::Null);
	let video = &report["video"];
	for (key, expected) in [
		("eye_width", json!(320)),
		("eye_height", json!(240)),
		("frames", json!(6)),
		("duration", json!("1/5")),
		("bit_depth", json!(8)),
		("range", json!("tv")),
		("primaries", json!("bt709")),
		("transfer", json!("bt709")),
		("matrix", json!("bt709")),
		("views", json!([0, 1])),
		("left_eye", json!(true)),
		("right_eye", json!(true)),
		("primary_eye", json!("left")),
		("baseline_mm", json!(65.0)),
		("hfov", json!(180.0)),
		("projection", json!("half_equirect")),
	] {
		assert_eq!(video[key], expected, "{key}: {report}");
	}
	assert!(video["bit_rate"].as_u64().unwrap() > 0);
	assert_eq!(report["audio"], json!([]));
	assert_eq!(report["subtitles"], 0);
	assert_eq!(report["source_bit_rate"], Value::Null);
	assert_eq!(
		report["checks"],
		json!([{"reason": "unexpected_multiview_format", "ok": true, "detail": null}])
	);
}

#[test]
fn a_copied_source_brand_does_not_change_the_container() {
	let dir = tempfile::tempdir().unwrap();
	let clip = spatial_clip(dir.path());
	let branded = dir.path().join("branded.mov");
	ffmpeg(
		&[
			"-i",
			clip.to_str().unwrap(),
			"-c",
			"copy",
			"-strict",
			"unofficial",
			"-movflags",
			"use_metadata_tags",
			"-metadata",
			"major_brand=isom",
		],
		&branded,
	);
	let report = verify(&branded, &[]);
	assert_eq!(report["ok"], true, "{report}");
}

#[test]
fn projection_and_field_of_view_are_checked_when_given() {
	let dir = tempfile::tempdir().unwrap();
	let clip = spatial_clip(dir.path());
	let matching = verify(&clip, &["--projection", "half_equirect", "--hfov", "180"]);
	assert_eq!(matching["ok"], true, "{matching}");
	assert_eq!(matching["checks"].as_array().unwrap().len(), 2);
	for options in [
		&["--projection", "equirect"][..],
		&["--projection", "rectilinear"],
		&["--projection", "half_equirect", "--hfov", "90"],
	] {
		let report = verify(&clip, options);
		assert_eq!(report["reason"], "unexpected_projection", "{report}");
		assert!(report["video"].is_object());
	}
}

#[test]
fn audio_and_text_subtitles_are_listed() {
	let dir = tempfile::tempdir().unwrap();
	let clip = spatial_clip(dir.path());
	let subtitles = dir.path().join("subtitles.srt");
	fs::write(&subtitles, "1\n00:00:00,000 --> 00:00:00,200\nhello\n").unwrap();
	let muxed = dir.path().join("muxed.mov");
	ffmpeg(
		&[
			"-i",
			clip.to_str().unwrap(),
			"-f",
			"lavfi",
			"-i",
			"sine=d=0.2",
			"-i",
			subtitles.to_str().unwrap(),
			"-map",
			"0:v",
			"-map",
			"1",
			"-map",
			"1",
			"-map",
			"2",
			"-c:v",
			"copy",
			"-c:a",
			"aac",
			"-c:s",
			"mov_text",
			"-metadata:s:a:0",
			"language=eng",
			"-metadata:s:a:0",
			"title=Main mix",
		],
		&muxed,
	);
	let report = verify(&muxed, &[]);
	assert_eq!(report["ok"], true, "{report}");
	assert_eq!(report["subtitles"], 1);
	let audio = report["audio"].as_array().unwrap();
	assert_eq!(audio.len(), 2);
	assert_eq!(audio[0]["codec"], "aac");
	assert!(audio[0]["packets"].as_u64().unwrap() > 0);
	assert_eq!(audio[0]["language"], "eng");
	assert_eq!(audio[0]["name"], "Main mix");
	assert_eq!(audio[1]["language"], "und");
	assert_eq!(audio[1]["name"], Value::Null);
	assert!(audio[1]["offset_ms"].as_f64().unwrap().abs() < 1.0, "{report}");
}

#[test]
fn mono_video_is_not_spatial() {
	let dir = tempfile::tempdir().unwrap();
	for (name, encoder, tag) in [
		("h264.mov", "libx264", "avc1"),
		("hevc.mov", "hevc_videotoolbox", "hvc1"),
	] {
		let clip = dir.path().join(name);
		ffmpeg(
			&[
				"-f",
				"lavfi",
				"-i",
				"testsrc2=s=320x240:d=0.2",
				"-pix_fmt",
				"yuv420p",
				"-c:v",
				encoder,
				"-tag:v",
				tag,
			],
			&clip,
		);
		let report = verify(&clip, &[]);
		assert_eq!(report["reason"], "unexpected_multiview_format", "{report}");
		assert_eq!(report["video"]["views"], Value::Null);
		assert_eq!(report["video"]["left_eye"], Value::Null);
		assert_eq!(report["video"]["projection"], Value::Null);
	}
}

#[test]
fn unreadable_files_report_no_video() {
	let dir = tempfile::tempdir().unwrap();
	let garbage = dir.path().join("garbage.mov");
	fs::write(&garbage, "not a movie").unwrap();
	let audio_only = dir.path().join("audio.mov");
	ffmpeg(&["-f", "lavfi", "-i", "sine=d=0.2"], &audio_only);
	for (file, reason) in [
		(dir.path().join("missing.mov"), "source_unavailable"),
		(dir.path().to_path_buf(), "source_unavailable"),
		(garbage, "invalid_probe_output"),
		(audio_only, "video_missing"),
	] {
		let report = verify(&file, &[]);
		assert_eq!(report["reason"], reason, "{report}");
		assert_eq!(report["video"], Value::Null);
		assert_eq!(report["checks"], json!([]));
	}
}

#[test]
fn usage_errors_write_nothing_to_stdout() {
	for args in [
		&["verify", "clip.mov"][..],
		&["verify", "clip.mov", "--json", "--hfov", "90"],
		&["verify", "clip.mov", "--json", "--projection", "cube"],
	] {
		let output = Command::new(BINARY).args(args).test_output().unwrap();
		assert_eq!(output.status.code(), Some(2), "{args:?}");
		assert!(output.stdout.is_empty());
	}
}

#[tokio::test]
async fn source_comparison_rejects_wrong_eyes_and_timelines() {
	use spatial_maker::decode::YuvDecoder;
	use spatial_maker::eyes::EyeSplitter;
	use spatial_maker::job::{EyeOrder, Fullness, Packing};
	use std::time::Duration;

	let dir = tempfile::tempdir().unwrap();
	let source = dir.path().join("stereo.mp4");
	let stereo = "testsrc2=s=320x240:r=24:d=0.5,split[a][b];[a]drawbox=y=ih*7/8:w=iw:h=ih/8:color=red:t=fill[l];[b]drawbox=y=ih*7/8:w=iw:h=ih/8:color=blue:t=fill[r];[l][r]hstack";
	ffmpeg(&["-f", "lavfi", "-i", stereo, "-pix_fmt", "yuv420p"], &source);
	let mut decoder = YuvDecoder::open(&source, Duration::from_secs(10)).await.unwrap();
	let split = EyeSplitter::new(decoder.format(), 640, 240, Packing::SideBySide, Fullness::Full, EyeOrder::LeftFirst).unwrap();
	let mut frames = Vec::new();
	while let Some(frame) = decoder.next_frame().await.unwrap() {
		frames.push((split.split(&frame.data), frame.time));
	}

	let options = ["--source", source.to_str().unwrap(), "--packing", "side_by_side", "--eye-order", "left_first", "--projection", "rectilinear"];
	for (defect, reason) in [
		("none", Value::Null),
		("reversed", json!("eye_assignment_mismatch")),
		("repeated", json!("eye_assignment_unverified")),
		("unrelated", json!("eye_content_mismatch")),
		("dropped", json!("unexpected_decoded_frame_count")),
		("variable", json!("unexpected_video_timeline")),
		("projection", json!("unexpected_projection")),
		("fov", json!("unexpected_projection")),
	] {
		let file = dir.path().join(format!("{defect}.mov"));
		let projection = if defect == "projection" { Projection::HalfEquirectangular } else { Projection::Rectilinear };
		let format = VideoFormat { width: 320, height: 240, pixel_format: PixelFormat::Nv12, projection, color: ColorTags::BT709, bit_rate: None };
		let mut metadata = SpatialMetadata { horizontal_fov_degrees: None, ..SpatialMetadata::default() };
		if defect == "fov" {
			metadata.horizontal_fov_degrees = Some(110.0);
		}
		let mut writer = SpatialVideoWriter::new(&file, None, &format, &metadata).unwrap();
		let flat = vec![0; PixelFormat::Nv12.frame_bytes(320, 240)];
		for (index, ([left, right], time)) in frames.iter().enumerate() {
			if defect == "dropped" && index == 3 { continue; }
			let mut time = *time;
			if defect == "variable" && index == 3 { time.pts += i64::from(time.timebase_den / 100); }
			let (left, right) = match defect {
				"reversed" => (right, left),
				"repeated" => (left, left),
				"unrelated" => (left, &flat),
				_ => (left, right),
			};
			writer.append_raw(left, right, time).unwrap();
		}
		writer.finish().unwrap();
		let report = verify(&file, &options);
		assert_eq!(report["reason"], reason, "{defect}: {report}");
		if defect == "none" {
			assert!(report["source_bit_rate"].as_u64().unwrap() > 0);
		}
	}
}

#[test]
fn source_comparison_rejects_lower_depth_and_missing_tracks() {
	let dir = tempfile::tempdir().unwrap();
	let output = spatial_clip(dir.path());
	for (name, input, format, reason) in [
		("depth", vec![], "yuv420p10le", "bit_depth_lower"),
		("audio", vec!["-f", "lavfi", "-i", "sine=d=0.2"], "yuv420p", "audio_missing"),
	] {
		let source = dir.path().join(format!("{name}.mp4"));
		let mut args = vec!["-f", "lavfi", "-i", "testsrc2=s=640x240:r=30:d=0.2"];
		args.extend(input);
		args.extend(["-pix_fmt", format]);
		ffmpeg(&args, &source);
		let report = verify(&output, &[
			"--source", source.to_str().unwrap(), "--packing", "side_by_side", "--eye-order", "left_first",
			"--projection", "half_equirect", "--hfov", "180",
		]);
		assert_eq!(report["reason"], reason, "{report}");
	}
}
