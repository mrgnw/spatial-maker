#![cfg(all(target_os = "macos", feature = "coreml"))]

mod common;

use common::TestCommand;
use serde_json::Value;
use spatial_maker::decode::{FrameTime, SourceTiming};
use spatial_maker::spatial_video::{
    ColorTags, PixelFormat, Projection, SpatialMetadata, SpatialVideoWriter, VideoFormat,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};

const WIDTH: u32 = 330;
const HEIGHT: u32 = 250;
const FRAMES: usize = 6;

fn run(program: &str, args: &[&str]) -> Vec<u8> {
	let output = Command::new(program).args(args).test_output().unwrap();
    assert!(
        output.status.success(),
        "{program} {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn probe(path: &Path) -> Value {
    let json = run(
        "ffprobe",
        &[
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-of",
            "json",
            path.to_str().unwrap(),
        ],
    );
    serde_json::from_slice::<Value>(&json).unwrap()["streams"][0].clone()
}

fn output_path(dir: &tempfile::TempDir, name: &str) -> PathBuf {
    std::env::var_os("SPATIAL_WRITER_OUTPUT_DIR")
        .map_or_else(|| dir.path().to_path_buf(), PathBuf::from)
        .join(name)
}

fn format(pixel_format: PixelFormat) -> VideoFormat {
    VideoFormat {
        width: WIDTH,
        height: HEIGHT,
        pixel_format,
        projection: Projection::Rectilinear,
        color: ColorTags::BT709,
        bit_rate: None,
    }
}

fn at(index: usize) -> FrameTime {
    FrameTime {
        pts: index as i64,
        timebase_num: 1,
        timebase_den: 30,
    }
}

fn eye_samples(luma_base: u16, cb: u16, cr: u16) -> Vec<u16> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let luma = (0..w * h).map(|i| luma_base + (i % w) as u16 / 2 + (i / w) as u16 / 2);
    let chroma = (0..w * h / 2).map(|i| if i % 2 == 0 { cb } else { cr });
    luma.chain(chroma).collect()
}

fn to_bytes(samples: &[u16], pixel_format: PixelFormat) -> Vec<u8> {
    match pixel_format {
        PixelFormat::P010 => samples
            .iter()
            .flat_map(|s| (s << 6).to_le_bytes())
            .collect(),
        PixelFormat::Nv12 => samples.iter().map(|s| (s >> 2) as u8).collect(),
        PixelFormat::Rgb8 => unreachable!(),
    }
}

fn to_codes(bytes: &[u8], pixel_format: PixelFormat) -> Vec<f64> {
    match pixel_format {
        PixelFormat::P010 => bytes
            .chunks_exact(2)
            .map(|b| (u16::from_le_bytes([b[0], b[1]]) >> 6) as f64)
            .collect(),
        _ => bytes.iter().map(|&b| b as f64).collect(),
    }
}

fn decode_view(path: &Path, view: &str, pix_fmt: &str) -> Vec<u8> {
    let map = format!("0:v:0:vpos:{view}");
    run(
        "ffmpeg",
        &[
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-map",
            &map,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ],
    )
}

fn mean_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() / a.len() as f64
}

fn write_yuv(path: &Path, format: &VideoFormat) -> [Vec<u8>; 2] {
    write_yuv_with(path, format, &SpatialMetadata::default())
}

fn write_yuv_with(path: &Path, format: &VideoFormat, metadata: &SpatialMetadata) -> [Vec<u8>; 2] {
    let eyes = [eye_samples(200, 401, 602), eye_samples(501, 602, 401)]
        .map(|samples| to_bytes(&samples, format.pixel_format));
    let mut writer = SpatialVideoWriter::new(path, None, format, metadata).unwrap();
    for index in 0..FRAMES {
        writer.append_raw(&eyes[0], &eyes[1], at(index)).unwrap();
    }
    writer.finish().unwrap();
    eyes
}

fn assert_two_views(stream: &Value) {
    assert_eq!(stream["codec_name"], "hevc");
    assert_eq!(stream["width"], WIDTH);
    assert_eq!(stream["height"], HEIGHT);
    assert_eq!(stream["nb_frames"], FRAMES.to_string());
    assert_eq!(stream["view_ids_available"], "0,1", "{stream}");
}

fn assert_eyes_match(path: &Path, eyes: &[Vec<u8>; 2], pixel_format: PixelFormat, pix_fmt: &str) {
    for (view, eye) in ["left", "right"].iter().zip(eyes) {
        let decoded = decode_view(path, view, pix_fmt);
        let error = mean_error(
            &to_codes(&decoded, pixel_format),
            &to_codes(eye, pixel_format),
        );
        println!("{pix_fmt} {view} mean error {error:.3}");
        assert!(error < 1.0, "{pix_fmt} {view} eye differs by {error} codes");
    }
}

#[test]
fn p010_input_writes_main10_with_both_eyes() {
    let dir = tempfile::tempdir().unwrap();
    let path = output_path(&dir, "p010.mov");
    let eyes = write_yuv(&path, &format(PixelFormat::P010));
    let stream = probe(&path);
    assert_two_views(&stream);
    assert!(
        stream["profile"].as_str().unwrap().contains("Main 10"),
        "{stream}"
    );
    assert_eq!(stream["pix_fmt"], "yuv420p10le");
    assert_eyes_match(&path, &eyes, PixelFormat::P010, "p010le");
}

#[test]
fn nv12_input_writes_8_bit_with_both_eyes() {
    let dir = tempfile::tempdir().unwrap();
    let path = output_path(&dir, "nv12.mov");
    let eyes = write_yuv(&path, &format(PixelFormat::Nv12));
    let stream = probe(&path);
    assert_two_views(&stream);
    assert_eq!(stream["pix_fmt"], "yuv420p");
    assert_eyes_match(&path, &eyes, PixelFormat::Nv12, "nv12");
}

#[test]
fn odd_eye_size_is_rejected_for_yuv() {
    let dir = tempfile::tempdir().unwrap();
    let odd = VideoFormat {
        width: WIDTH + 1,
        ..format(PixelFormat::Nv12)
    };
    let result = SpatialVideoWriter::new(
        &output_path(&dir, "odd.mov"),
        None,
        &odd,
        &SpatialMetadata::default(),
    );
    assert!(result.is_err());
}

fn side_data<'a>(stream: &'a Value, kind: &str) -> &'a Value {
    stream["side_data_list"]
        .as_array()
        .and_then(|list| list.iter().find(|entry| entry["side_data_type"] == kind))
        .unwrap_or_else(|| panic!("no {kind} side data: {stream}"))
}

fn with_fov(horizontal_fov_degrees: Option<f64>) -> SpatialMetadata {
    SpatialMetadata {
        horizontal_fov_degrees,
        ..SpatialMetadata::default()
    }
}

#[test]
fn projection_and_field_of_view_come_from_the_caller() {
    let dir = tempfile::tempdir().unwrap();
    for (projection, fov, probed_kind, probed_fov) in [
        (
            Projection::Rectilinear,
            Some(71.5),
            "rectilinear",
            "71500/1000",
        ),
        (
            Projection::HalfEquirectangular,
            Some(180.0),
            "half equirectangular",
            "180000/1000",
        ),
        (
            Projection::Equirectangular,
            Some(360.0),
            "equirectangular",
            "360000/1000",
        ),
        (Projection::Fisheye, Some(190.0), "fisheye", "190000/1000"),
    ] {
        let path = output_path(&dir, &format!("{projection:?}.mov"));
        let format = VideoFormat {
            projection,
            ..format(PixelFormat::P010)
        };
        write_yuv_with(&path, &format, &with_fov(fov));
        let stream = probe(&path);
        assert_two_views(&stream);
        assert_eq!(
            side_data(&stream, "Spherical Mapping")["projection"],
            probed_kind
        );
        assert_eq!(
            side_data(&stream, "Stereo 3D")["horizontal_field_of_view"],
            probed_fov
        );
    }
}

#[test]
fn unknown_field_of_view_is_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = output_path(&dir, "no-fov.mov");
    let format = VideoFormat {
        projection: Projection::HalfEquirectangular,
        ..format(PixelFormat::P010)
    };
    write_yuv_with(&path, &format, &with_fov(None));
    let stream = probe(&path);
    assert_eq!(
        side_data(&stream, "Spherical Mapping")["projection"],
        "half equirectangular"
    );
    assert_eq!(
        side_data(&stream, "Stereo 3D")["horizontal_field_of_view"],
        "0/1"
    );
}

#[test]
fn fisheye_without_field_of_view_writes_no_field_of_view() {
	let dir = tempfile::tempdir().unwrap();
	let path = output_path(&dir, "fisheye-no-fov.mov");
	let format = VideoFormat {
		projection: Projection::Fisheye,
		..format(PixelFormat::P010)
	};
	write_yuv_with(&path, &format, &with_fov(None));
	let stream = probe(&path);
	assert_two_views(&stream);
	assert_eq!(
		side_data(&stream, "Spherical Mapping")["projection"],
		"fisheye"
	);
	assert_eq!(
		side_data(&stream, "Stereo 3D")["horizontal_field_of_view"],
		"0/1"
	);
}

#[test]
fn unusable_field_of_view_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    for (projection, fov) in [
        (Projection::Rectilinear, Some(0.0)),
        (Projection::Equirectangular, Some(361.0)),
        (Projection::Rectilinear, Some(f64::NAN)),
    ] {
        let format = VideoFormat {
            projection,
            ..format(PixelFormat::Nv12)
        };
        let path = output_path(&dir, "bad-fov.mov");
        assert!(SpatialVideoWriter::new(&path, None, &format, &with_fov(fov)).is_err());
    }
}

fn color_stream(primaries: &str, transfer: &str, matrix: &str, range: &str) -> Value {
    serde_json::json!({
        "color_primaries": primaries,
        "color_transfer": transfer,
        "color_space": matrix,
        "color_range": range,
    })
}

fn assert_same_color(actual: &Value, expected: &Value) {
    for key in [
        "color_primaries",
        "color_transfer",
        "color_space",
        "color_range",
    ] {
        let expected = expected[key].as_str().unwrap_or("unknown");
        assert_eq!(actual[key].as_str().unwrap_or("unknown"), expected, "{key}");
    }
}

#[test]
fn hdr_side_by_side_source_keeps_color_depth_and_eyes() {
    let dir = tempfile::tempdir().unwrap();
    let source = output_path(&dir, "source-pq-sbs.mp4");
    let graph = format!(
        "testsrc2=s={WIDTH}x{HEIGHT}:r=30:d=0.2,format=yuv420p10le,split[l][r];[r]hue=h=90[r2];\
         [l][r2]hstack,setparams=range=tv:color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
    );
    run(
        "ffmpeg",
        &[
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &graph,
            "-c:v",
            "libx264",
            "-qp",
            "4",
            "-pix_fmt",
            "yuv420p10le",
            source.to_str().unwrap(),
        ],
    );
    let source_stream = probe(&source);
    assert_eq!(source_stream["color_transfer"], "smpte2084");
    let eyes = [0, WIDTH].map(|x| {
        let crop = format!("crop={WIDTH}:{HEIGHT}:{x}:0");
        run(
            "ffmpeg",
            &[
                "-v",
                "error",
                "-i",
                source.to_str().unwrap(),
                "-vf",
                &crop,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "p010le",
                "-",
            ],
        )
    });

    let path = output_path(&dir, "pq.mov");
    let format = VideoFormat {
        projection: Projection::HalfEquirectangular,
        color: ColorTags::from_ffprobe_stream(&source_stream).unwrap(),
        bit_rate: None,
        ..format(PixelFormat::P010)
    };
    let mut writer = SpatialVideoWriter::new(&path, None, &format, &with_fov(Some(180.0))).unwrap();
    let frame_bytes = PixelFormat::P010.frame_bytes(WIDTH, HEIGHT);
    for (index, (left, right)) in eyes[0]
        .chunks_exact(frame_bytes)
        .zip(eyes[1].chunks_exact(frame_bytes))
        .enumerate()
    {
        writer.append_raw(left, right, at(index)).unwrap();
    }
    writer.finish().unwrap();

    let stream = probe(&path);
    assert_two_views(&stream);
    assert_eq!(stream["pix_fmt"], "yuv420p10le");
    assert_same_color(&stream, &source_stream);
    let codes = |bytes: &[u8]| to_codes(bytes, PixelFormat::P010);
    for (view, own, other) in [("left", 0, 1), ("right", 1, 0)] {
        let decoded = codes(&decode_view(&path, view, "p010le"));
        let own_error = mean_error(&decoded, &codes(&eyes[own][..frame_bytes]));
        let other_error = mean_error(&decoded, &codes(&eyes[other][..frame_bytes]));
        println!("pq {view} error: own half {own_error:.2}, other half {other_error:.2}");
        assert!(
            own_error * 2.0 < other_error,
            "{view}: {own_error} {other_error}"
        );
    }
}

#[test]
fn color_tags_come_from_the_caller() {
    let dir = tempfile::tempdir().unwrap();
    for (index, (pixel_format, color, written)) in [
        (
            PixelFormat::P010,
            color_stream("bt2020", "arib-std-b67", "bt2020nc", "tv"),
            color_stream("bt2020", "arib-std-b67", "bt2020nc", "tv"),
        ),
        (
            PixelFormat::P010,
            color_stream("smpte432", "bt709", "bt709", "pc"),
            color_stream("smpte432", "bt709", "bt709", "pc"),
        ),
        (
            PixelFormat::P010,
            color_stream("unknown", "unknown", "unknown", "tv"),
            color_stream("bt709", "bt709", "bt709", "tv"),
        ),
        (
            PixelFormat::Nv12,
            color_stream("smpte170m", "bt709", "smpte170m", "tv"),
            color_stream("smpte170m", "bt709", "smpte170m", "tv"),
        ),
        (
            PixelFormat::Nv12,
            color_stream("bt709", "bt709", "bt709", "pc"),
            color_stream("bt709", "bt709", "bt709", "pc"),
        ),
        (
            PixelFormat::Nv12,
            color_stream("unknown", "unknown", "smpte170m", "tv"),
            color_stream("bt709", "bt709", "smpte170m", "tv"),
        ),
    ]
    .iter()
    .enumerate()
    {
        let path = output_path(&dir, &format!("color-{index}.mov"));
        let format = VideoFormat {
            color: ColorTags::from_ffprobe_stream(color).unwrap(),
            bit_rate: None,
            ..format(*pixel_format)
        };
        let eyes = write_yuv(&path, &format);
        assert_same_color(&probe(&path), written);
        let pix_fmt = if *pixel_format == PixelFormat::P010 {
            "p010le"
        } else {
            "nv12"
        };
        assert_eyes_match(&path, &eyes, *pixel_format, pix_fmt);
    }
}

#[test]
fn missing_color_tags_are_bt709_video_range() {
    assert_eq!(
        ColorTags::from_ffprobe_stream(&serde_json::json!({})).unwrap(),
        ColorTags::BT709
    );
}

#[test]
fn missing_color_tags_are_written_as_bt709() {
	let dir = tempfile::tempdir().unwrap();
	let path = output_path(&dir, "untagged.mov");
	let format = VideoFormat {
		color: ColorTags::from_ffprobe_stream(&serde_json::json!({})).unwrap(),
		bit_rate: None,
		..format(PixelFormat::P010)
	};
	write_yuv(&path, &format);
	let stream = probe(&path);
	assert_two_views(&stream);
	assert_same_color(&stream, &color_stream("bt709", "bt709", "bt709", "tv"));
}

#[test]
fn color_that_cannot_be_stored_is_rejected() {
    for color in [
        color_stream("film", "bt709", "bt709", "tv"),
        color_stream("bt709", "bt470m", "bt709", "tv"),
        color_stream("bt2020", "smpte2084", "bt2020c", "tv"),
        color_stream("bt2020", "smpte2084", "ictcp", "tv"),
    ] {
        assert!(ColorTags::from_ffprobe_stream(&color).is_err(), "{color}");
    }
}

#[test]
fn rgb_input_writes_bt709_and_refuses_other_matrices() {
    let dir = tempfile::tempdir().unwrap();
    let path = output_path(&dir, "rgb.mov");
    let rgb = format(PixelFormat::Rgb8);
    let eye = |color| {
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            WIDTH,
            HEIGHT,
            image::Rgb(color),
        ))
    };
    let mut writer =
        SpatialVideoWriter::new(&path, None, &rgb, &SpatialMetadata::default()).unwrap();
    for index in 0..FRAMES {
        writer
            .append(&eye([200, 30, 40]), &eye([40, 200, 30]), at(index))
            .unwrap();
    }
    writer.finish().unwrap();
    let stream = probe(&path);
    assert_two_views(&stream);
    assert_eq!(stream["pix_fmt"], "yuv420p");
    assert_same_color(&stream, &color_stream("bt709", "bt709", "bt709", "tv"));
    assert_eq!(
        side_data(&stream, "Spherical Mapping")["projection"],
        "rectilinear"
    );
    assert_eq!(
        side_data(&stream, "Stereo 3D")["horizontal_field_of_view"],
        "65000/1000"
    );
    for (view, luma) in [("left", 73), ("right", 148)] {
        let decoded = decode_view(&path, view, "nv12")[0];
        assert!(
            decoded.abs_diff(luma) <= 1,
            "{view} luma {decoded}, expected {luma}"
        );
    }

    for color in [
        color_stream("bt2020", "smpte2084", "bt2020nc", "tv"),
        color_stream("bt709", "bt709", "bt709", "pc"),
    ] {
        let format = VideoFormat {
            color: ColorTags::from_ffprobe_stream(&color).unwrap(),
            bit_rate: None,
            ..rgb
        };
        assert!(
            SpatialVideoWriter::new(&path, None, &format, &SpatialMetadata::default()).is_err()
        );
    }
}

#[test]
fn one_process_can_write_many_files() {
    let dir = tempfile::tempdir().unwrap();
    for _ in 0..60 {
        write_yuv(&dir.path().join("many.mov"), &format(PixelFormat::Nv12));
    }
}

#[test]
fn audio_is_written_next_to_the_video() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("tone.m4a");
    run(
        "ffmpeg",
        &[
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=d=0.5",
            audio.to_str().unwrap(),
        ],
    );
    let path = output_path(&dir, "audio.mov");
    let format = format(PixelFormat::P010);
    let eye = to_bytes(&eye_samples(200, 401, 602), PixelFormat::P010);
    let mut writer =
        SpatialVideoWriter::new(&path, Some(&audio), &format, &SpatialMetadata::default()).unwrap();
    for index in 0..15 {
        writer.append_raw(&eye, &eye, at(index)).unwrap();
    }
    writer.finish().unwrap();
    let probed = run(
        "ffprobe",
        &[
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nw=1:nk=1",
            path.to_str().unwrap(),
        ],
    );
    assert_eq!(
        String::from_utf8(probed)
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["hevc", "aac"]
    );
}

fn writer_failure(path: &Path, audio: Option<&Path>) -> String {
	match SpatialVideoWriter::new(
		path,
		audio,
		&format(PixelFormat::Nv12),
		&SpatialMetadata::default(),
	) {
		Ok(_) => panic!("the writer started for {}", path.display()),
		Err(error) => error.to_string(),
	}
}

#[test]
fn a_writer_failure_reports_its_cause() {
	let dir = tempfile::tempdir().unwrap();
	let path = dir.path().join("missing").join("out.mov");
	let error = writer_failure(&path, None);
	assert!(error.contains("Failed to start MV-HEVC writer"), "{error}");
	assert!(error.contains("startWriting"), "{error}");
}

#[test]
fn writers_failing_together_keep_their_own_causes() {
	let dir = tempfile::tempdir().unwrap();
	let silent = dir.path().join("silent.mp4");
	run(
		"ffmpeg",
		&[
			"-v",
			"error",
			"-y",
			"-f",
			"lavfi",
			"-i",
			"testsrc2=s=64x64:r=10:d=0.2",
			"-an",
			"-c:v",
			"libx264",
			"-qp",
			"4",
			silent.to_str().unwrap(),
		],
	);
	let missing_directory = dir.path().join("missing").join("out.mov");
	let silent_audio = output_path(&dir, "silent-audio.mov");
	let barrier = Arc::new(Barrier::new(2));

	let missing = {
		let barrier = Arc::clone(&barrier);
		std::thread::spawn(move || {
			barrier.wait();
			writer_failure(&missing_directory, None)
		})
	};
	let audio = {
		let barrier = Arc::clone(&barrier);
		std::thread::spawn(move || {
			barrier.wait();
			writer_failure(&silent_audio, Some(&silent))
		})
	};

	let missing_error = missing.join().unwrap();
	let audio_error = audio.join().unwrap();
	assert!(missing_error.contains("out.mov"), "{missing_error}");
	assert!(!missing_error.contains("no audio track"), "{missing_error}");
	assert!(audio_error.contains("no audio track"), "{audio_error}");
	assert!(!audio_error.contains("startWriting"), "{audio_error}");
}

fn frame_seconds(path: &Path) -> Vec<f64> {
	let times = run(
		"ffprobe",
		&[
			"-v",
			"error",
			"-select_streams",
			"v:0",
			"-show_entries",
			"frame=pts_time",
			"-of",
			"default=nw=1:nk=1",
			path.to_str().unwrap(),
		],
	);
	String::from_utf8(times)
		.unwrap()
		.split_whitespace()
		.map(|time| time.parse().unwrap())
		.collect()
}

#[test]
fn frame_times_come_from_the_caller() {
	let dir = tempfile::tempdir().unwrap();
	let format = format(PixelFormat::Nv12);
	let eye = to_bytes(&eye_samples(200, 401, 602), PixelFormat::Nv12);
	for (name, pts, timebase_num, timebase_den) in [
		("vfr", [0, 3000, 3750, 12000, 12001 * 3, 90000], 1, 90000),
		("late", [450_000, 453_003, 456_006, 465_000, 468_003, 900_000], 1, 90000),
		("negative", [-2002, -1001, 0, 1001, 4004, 5005], 1, 30000),
		("ntsc", [0, 1, 2, 5, 6, 40], 1001, 60000),
	] {
		let path = output_path(&dir, &format!("times-{name}.mov"));
		let times = pts.map(|pts| FrameTime {
			pts,
			timebase_num,
			timebase_den,
		});
		let mut writer =
			SpatialVideoWriter::new(&path, None, &format, &SpatialMetadata::default()).unwrap();
		for time in times {
			writer.append_raw(&eye, &eye, time).unwrap();
		}
		writer.finish().unwrap();

		let written = frame_seconds(&path);
		assert_eq!(written.len(), times.len(), "{name}");
		for (frame, time) in written.iter().zip(times) {
			let expected = time.seconds() - times[0].seconds();
			let error = (frame - written[0] - expected).abs();
			assert!(error <= 0.001, "{name}: {written:?}");
		}
	}
}

fn audio_start_and_end(path: &Path) -> (f64, f64) {
    let spans = run(
        "ffprobe",
        &[
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "frame=pts_time,duration_time",
            "-of",
            "csv=p=0",
            path.to_str().unwrap(),
        ],
    );
    let spans: Vec<(f64, f64)> = String::from_utf8(spans)
        .unwrap()
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::parse);
            Some((fields.next()?.ok()?, fields.next()?.ok()?))
        })
        .collect();
    let (last, duration) = spans[spans.len() - 1];
    (spans[0].0, last + duration)
}

#[test]
fn audio_keeps_its_offset_from_the_video_and_its_length() {
    let dir = tempfile::tempdir().unwrap();
    let eye = to_bytes(&eye_samples(200, 401, 602), PixelFormat::Nv12);
    for (name, video_delay, audio_delay) in
        [("audio-first", "0.5", "0"), ("video-first", "0", "0.5")]
    {
        let source = dir.path().join(format!("{name}.mp4"));
        let mut args = vec!["-v", "error", "-itsoffset", video_delay, "-f", "lavfi"];
        args.extend([
            "-i",
            "testsrc2=s=64x64:r=30:d=0.5",
            "-itsoffset",
            audio_delay,
        ]);
        args.extend([
            "-f",
            "lavfi",
            "-i",
            "sine=r=48000:d=1.5",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
        ]);
        args.push(source.to_str().unwrap());
        run("ffmpeg", &args);
        let video_start = frame_seconds(&source)[0];
        let (audio_start, audio_end) = audio_start_and_end(&source);

        let path = output_path(&dir, &format!("{name}.mov"));
        let mut writer = SpatialVideoWriter::new(
            &path,
            Some(&source),
            &format(PixelFormat::Nv12),
            &SpatialMetadata::default(),
        )
        .unwrap();
        let first = (video_start * 30.0).round() as usize;
        for index in first..first + 15 {
            writer.append_raw(&eye, &eye, at(index)).unwrap();
        }
        writer.finish().unwrap();

        let (written_start, written_end) = audio_start_and_end(&path);
        let offset_error = (written_start - frame_seconds(&path)[0]) - (audio_start - video_start);
        assert!(
            offset_error.abs() <= 0.001,
            "{name}: audio moved {offset_error} s against the video"
        );
        let length_error = (written_end - written_start) - (audio_end - audio_start);
        assert!(
            length_error.abs() <= 0.05,
            "{name}: audio length changed by {length_error} s"
        );
    }
}

#[test]
fn an_end_time_sets_the_last_frame_and_keeps_the_audio() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("tone.m4a");
    run(
        "ffmpeg",
        &[
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=r=48000:d=1.5",
            audio.to_str().unwrap(),
        ],
    );
    let path = output_path(&dir, "end.mov");
    let eye = to_bytes(&eye_samples(200, 401, 602), PixelFormat::Nv12);
    let mut writer = SpatialVideoWriter::new(
        &path,
        Some(&audio),
        &format(PixelFormat::Nv12),
        &SpatialMetadata::default(),
    )
    .unwrap();
    for index in 0..15 {
        writer.append_raw(&eye, &eye, at(index)).unwrap();
    }
    let mut durations = vec![1; 15];
    durations[14] = 16;
    writer.finish_with(&SourceTiming { end: at(30), durations }).unwrap();

    let seconds = |selector: &str| -> f64 {
        let args = [
            "-v",
            "error",
            "-select_streams",
            selector,
            "-show_entries",
            "stream=duration",
        ];
        let probed = run(
            "ffprobe",
            &[&args[..], &["-of", "default=nw=1:nk=1", path.to_str().unwrap()]].concat(),
        );
        String::from_utf8(probed).unwrap().trim().parse().unwrap()
    };
    assert!(
        (seconds("v:0") - 1.0).abs() <= 0.001,
        "video lasts {} s",
        seconds("v:0")
    );
    assert!(
        (seconds("a:0") - 1.5).abs() <= 0.05,
        "audio lasts {} s",
        seconds("a:0")
    );
}

#[test]
fn a_time_that_does_not_advance_is_rejected() {
	let dir = tempfile::tempdir().unwrap();
	let path = dir.path().join("repeat.mov");
	let eye = to_bytes(&eye_samples(200, 401, 602), PixelFormat::Nv12);
	let mut writer =
		SpatialVideoWriter::new(&path, None, &format(PixelFormat::Nv12), &SpatialMetadata::default())
			.unwrap();
	writer.append_raw(&eye, &eye, at(1)).unwrap();
	for index in [1, 0] {
		let error = writer.append_raw(&eye, &eye, at(index)).unwrap_err();
		assert!(error.to_string().contains("is not after"), "{error}");
	}
}

#[test]
fn a_dropped_writer_leaves_no_file() {
	let dir = tempfile::tempdir().unwrap();
	let tone = output_path(&dir, "tone.m4a");
	run(
		"ffmpeg",
		&["-v", "error", "-f", "lavfi", "-i", "sine=d=20", tone.to_str().unwrap()],
	);
	for audio in [None, Some(tone.as_path())] {
		let path = output_path(&dir, "dropped.mov");
		let format = format(PixelFormat::Nv12);
		let eye = vec![128; format.pixel_format.frame_bytes(format.width, format.height)];
		let mut writer =
			SpatialVideoWriter::new(&path, audio, &format, &SpatialMetadata::default()).unwrap();
		writer.append_raw(&eye, &eye, at(0)).unwrap();
		drop(writer);
		assert!(!path.exists(), "audio {audio:?}");
	}
}

fn video_bit_rate(path: &Path) -> f64 {
	probe(path)["bit_rate"].as_str().unwrap().parse().unwrap()
}

#[test]
fn the_bit_rate_comes_from_the_caller() {
	let dir = tempfile::tempdir().unwrap();
	let [low, high] = [300_000, 3_000_000].map(|target| {
		let path = output_path(&dir, &format!("{target}.mov"));
		let format = VideoFormat {
			bit_rate: Some(target),
			..format(PixelFormat::Nv12)
		};
		let mut writer =
			SpatialVideoWriter::new(&path, None, &format, &SpatialMetadata::default()).unwrap();
		let mut noise = 1u32;
		for index in 0..90 {
			let eye: Vec<u8> = (0..format.pixel_format.frame_bytes(format.width, format.height))
				.map(|_| {
					noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
					96 + (noise >> 26) as u8
				})
				.collect();
			writer.append_raw(&eye, &eye, at(index)).unwrap();
		}
		writer.finish().unwrap();
		video_bit_rate(&path)
	});
	assert!(low < 1_000_000.0 && high > 1_500_000.0 && high < 4_500_000.0, "{low} and {high}");
}

#[test]
fn an_unknown_baseline_is_left_out() {
	let dir = tempfile::tempdir().unwrap();
	let path = output_path(&dir, "no_baseline.mov");
	let metadata = SpatialMetadata {
		baseline_mm: 0.0,
		..with_fov(None)
	};
	write_yuv_with(&path, &format(PixelFormat::Nv12), &metadata);
	let stream = probe(&path);
	assert_two_views(&stream);
	assert_eq!(side_data(&stream, "Stereo 3D")["baseline"], 0, "{stream}");
}
