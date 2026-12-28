#![cfg(all(target_os = "macos", feature = "coreml"))]

use serde_json::Value;
use spatial_maker::spatial_video::{
    PixelFormat, Projection, SpatialMetadata, SpatialVideoWriter, VideoFormat,
};
use std::path::{Path, PathBuf};
use std::process::Command;

const WIDTH: u32 = 330;
const HEIGHT: u32 = 250;
const FRAMES: usize = 6;

fn run(program: &str, args: &[&str]) -> Vec<u8> {
    let output = Command::new(program).args(args).output().unwrap();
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
        fps: 30.0,
        pixel_format,
        projection: Projection::Rectilinear,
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
    for _ in 0..FRAMES {
        writer.append_raw(&eyes[0], &eyes[1]).unwrap();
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
fn unusable_field_of_view_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    for (projection, fov) in [
        (Projection::Fisheye, None),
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
