use super::audio::{is_text_subtitle, AudioTrack};
use super::encode::Encoded;
use super::events::{emit, Failure, Phase, Progress, Reason};
use super::preflight::{bit_depth, ffprobe, video_stream};
use super::process::Watch;
use super::spec::Job;
use super::CONTRACT;
use crate::mov_end::TIMESCALE;
use serde::Serialize;
use serde_json::Value;
use std::fs::{self, File};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

// ponytail: verify has no job file to carry stall_seconds; make it an option if a probe ever needs longer
const STALL_SECONDS: u64 = 600;

#[derive(Serialize)]
struct Report {
	contract: u32,
	ok: bool,
	reason: Option<Reason>,
	detail: Option<String>,
	video: Option<Video>,
	audio: Vec<Audio>,
	subtitles: usize,
	source_bit_rate: Option<u64>,
	checks: Vec<Check>,
}

#[derive(Serialize)]
struct Video {
	eye_width: Option<u64>,
	eye_height: Option<u64>,
	frames: Option<u64>,
	duration: Option<String>,
	bit_depth: Option<u64>,
	range: Option<String>,
	primaries: Option<String>,
	transfer: Option<String>,
	matrix: Option<String>,
	views: Option<Vec<u64>>,
	left_eye: Option<bool>,
	right_eye: Option<bool>,
	primary_eye: Option<String>,
	baseline_mm: Option<f64>,
	hfov: Option<f64>,
	projection: Option<String>,
	bit_rate: Option<u64>,
}

#[derive(Serialize)]
pub(super) struct Audio {
	codec: Option<String>,
	packets: Option<u64>,
	language: String,
	name: Option<String>,
	offset_ms: Option<f64>,
}

#[derive(Serialize)]
struct Check {
	reason: Reason,
	ok: bool,
	detail: Option<String>,
}

impl Check {
	fn new(reason: Reason, ok: bool, detail: impl FnOnce() -> String) -> Self {
		Self {
			reason,
			ok,
			detail: (!ok).then(detail),
		}
	}
}

struct Contents {
	video_start: Option<f64>,
	container: Option<String>,
	codec: Option<String>,
	codec_tag: Option<String>,
	video: Video,
	audio: Vec<Audio>,
	subtitles: usize,
}

pub fn run(file: &Path, projection: Option<&str>, hfov: Option<f64>) -> i32 {
	let contents = catch_unwind(AssertUnwindSafe(|| read(file))).unwrap_or_else(|_| {
		Err(Failure::new(
			Reason::InternalError,
			"spatial-maker panicked, see stderr",
		))
	});
	let report = report(contents, projection, hfov);
	emit(&report);
	i32::from(!report.ok)
}

pub(super) fn bit_rate(file: &Path, watch: &Watch, progress: &mut Progress) -> Result<u64, Failure> {
	let video = probe(file, watch, progress)?.video;
	video
		.bit_rate
		.ok_or_else(|| Failure::new(Reason::EncodeFailed, "the encoded video has no bit rate"))
}

pub(super) fn check_encoded(
	job: &Job,
	encoded: &Encoded,
	audio: &[AudioTrack],
	subtitles: usize,
	file: &Path,
	watch: &Watch,
) -> Result<String, Failure> {
	let mut progress = Progress::start(Phase::Verify);
	let contents = probe(file, watch, &mut progress)?;
	let video = &contents.video;
	let size = (video.eye_width, video.eye_height);
	let expected_size = (Some(encoded.eye_width.into()), Some(encoded.eye_height.into()));
	let checks = [
		check_multiview(&contents),
		Check::new(Reason::EyeSizeMismatch, size == expected_size, || {
			format!("eye {size:?}, expected {expected_size:?}")
		}),
		Check::new(Reason::BitDepthLower, video.bit_depth >= Some(encoded.bit_depth), || {
			format!("bit depth {:?}, source {}", video.bit_depth, encoded.bit_depth)
		}),
		Check::new(Reason::UnexpectedDecodedFrameCount, video.frames == Some(encoded.frames), || {
			format!("{:?} frames, source {}", video.frames, encoded.frames)
		}),
		check_projection(video, job.projection.name(), job.hfov),
		Check::new(Reason::SubtitleMissing, contents.subtitles == subtitles, || {
			format!("{} text subtitle tracks, source {subtitles}", contents.subtitles)
		}),
	];
	if let Some(failed) = checks.into_iter().chain(check_audio(&contents.audio, audio)).find(|check| !check.ok) {
		return Err(Failure::new(failed.reason, failed.detail.unwrap_or_default()));
	}
	// ffprobe counts the reorder delay into the duration of a video that starts late
	let late_length = encoded.length.filter(|_| contents.video_start.is_some_and(|start| start > 0.0));
	let duration = late_length
		.map(|seconds| reduced((seconds * f64::from(TIMESCALE)).round() as u64, TIMESCALE.into()))
		.or(contents.video.duration)
		.ok_or_else(|| Failure::new(Reason::InvalidProbeOutput, "the output has no duration"))?;
	progress.finish();
	Ok(duration)
}

fn check_audio(found: &[Audio], expected: &[AudioTrack]) -> Vec<Check> {
	let mut checks = vec![Check::new(Reason::AudioMissing, found.len() == expected.len(), || {
		format!("{} audio tracks, source {}", found.len(), expected.len())
	})];
	for (index, (found, expected)) in found.iter().zip(expected).enumerate() {
		let codec = found.codec.as_deref();
		let same_media = match expected.packets {
			Some(packets) => codec == Some(&expected.codec) && found.packets == Some(packets),
			None => codec == Some("aac"),
		};
		checks.extend([
			Check::new(Reason::AudioChanged, same_media, || {
				format!(
					"audio track {index}: {codec:?} with {:?} packets, source {} with {:?}",
					found.packets, expected.codec, expected.packets
				)
			}),
			Check::new(Reason::AudioLanguageMissing, found.language == expected.language, || {
				format!("audio track {index}: language {}, source {}", found.language, expected.language)
			}),
			Check::new(Reason::AudioNameMissing, expected.name.is_none() || found.name == expected.name, || {
				format!("audio track {index}: name {:?}, source {:?}", found.name, expected.name)
			}),
			Check::new(
				Reason::UnexpectedAudioTimeline,
				found.offset_ms.is_some_and(|found| (found - expected.offset_ms).abs() <= 1.0),
				|| {
					format!(
						"audio track {index}: starts {:?} ms after the video, source {:.3}",
						found.offset_ms, expected.offset_ms
					)
				},
			),
		]);
	}
	checks
}

fn report(contents: Result<Contents, Failure>, projection: Option<&str>, hfov: Option<f64>) -> Report {
	let mut report = Report {
		contract: CONTRACT,
		ok: false,
		reason: None,
		detail: None,
		video: None,
		audio: Vec::new(),
		subtitles: 0,
		source_bit_rate: None,
		checks: Vec::new(),
	};
	let contents = match contents {
		Ok(contents) => contents,
		Err(failure) => {
			report.reason = Some(failure.reason);
			report.detail = Some(failure.detail);
			return report;
		}
	};
	report.checks.push(check_multiview(&contents));
	if let Some(expected) = projection {
		report
			.checks
			.push(check_projection(&contents.video, expected, hfov));
	}
	if let Some(failed) = report.checks.iter().find(|check| !check.ok) {
		report.reason = Some(failed.reason);
		report.detail.clone_from(&failed.detail);
	}
	report.ok = report.reason.is_none();
	report.video = Some(contents.video);
	report.audio = contents.audio;
	report.subtitles = contents.subtitles;
	report
}

fn check_multiview(contents: &Contents) -> Check {
	let video = &contents.video;
	let ok = contents.container.as_deref() == Some("qt")
		&& contents.codec.as_deref() == Some("hevc")
		&& contents.codec_tag.as_deref() == Some("hvc1")
		&& video.views.as_deref() == Some(&[0, 1])
		&& video.left_eye == Some(true)
		&& video.right_eye == Some(true);
	Check::new(Reason::UnexpectedMultiviewFormat, ok, || {
		format!(
			"brand {:?}, codec {:?}, tag {:?}, views {:?}, left eye {:?}, right eye {:?}",
			contents.container,
			contents.codec,
			contents.codec_tag,
			video.views,
			video.left_eye,
			video.right_eye
		)
	})
}

fn check_projection(video: &Video, expected: &str, hfov: Option<f64>) -> Check {
	let found = video.projection.as_deref();
	let kind_matches = found == Some(expected) || (expected == "rectilinear" && found.is_none());
	let hfov_matches = hfov.map_or(true, |expected| {
		video.hfov.is_some_and(|found| (found - expected).abs() < 0.001)
	});
	Check::new(Reason::UnexpectedProjection, kind_matches && hfov_matches, || {
		let expected_hfov = hfov.map_or(String::new(), |degrees| format!(" hfov {degrees}"));
		format!(
			"projection {} hfov {:?}, expected {expected}{expected_hfov}",
			found.unwrap_or("untagged"),
			video.hfov
		)
	})
}

fn read(file: &Path) -> Result<Contents, Failure> {
	let mut watch = Watch::install()?;
	watch.set_stall_seconds(STALL_SECONDS);
	let contents = probe(file, &watch, &mut Progress::silent());
	watch.check_cancelled()?;
	contents
}

fn probe(file: &Path, watch: &Watch, progress: &mut Progress) -> Result<Contents, Failure> {
	let unavailable = |detail: String| Failure::new(Reason::SourceUnavailable, detail);
	let path = fs::canonicalize(file).map_err(|error| unavailable(error.to_string()))?;
	if !path.is_file() {
		return Err(unavailable("not a regular file".into()));
	}
	File::open(&path).map_err(|error| unavailable(error.to_string()))?;

	let probe = ffprobe(&path, watch, progress)?;
	let stream = video_stream(&probe)?;
	let streams = probe["streams"].as_array().expect("video_stream found a list");
	let of_type = |kind: &'static str| streams.iter().filter(move |stream| stream["codec_type"] == kind);
	Ok(Contents {
		video_start: start_seconds(stream),
		container: text(&probe["format"]["tags"]["major_brand"]).map(|brands| file_brand(&brands)),
		codec: text(&stream["codec_name"]),
		codec_tag: text(&stream["codec_tag_string"]),
		video: video(&probe, stream),
		audio: of_type("audio").map(|audio| audio_track(audio, stream)).collect(),
		subtitles: streams.iter().filter(|track| is_text_subtitle(track)).count(),
	})
}

// a copied source `major_brand` tag is appended after the one in `ftyp`, as "qt  ;isom"
fn file_brand(brands: &str) -> String {
	brands.split(';').next().unwrap_or_default().trim().into()
}

fn video(probe: &Value, stream: &Value) -> Video {
	let side_data = |kind: &str| {
		stream["side_data_list"]
			.as_array()
			.and_then(|list| list.iter().find(|data| data["side_data_type"] == kind))
			.unwrap_or(&Value::Null)
	};
	let stereo = side_data("Stereo 3D");
	let (left_eye, right_eye) = match stereo["view"].as_str() {
		Some("packed") => (Some(true), Some(true)),
		Some("left") => (Some(true), Some(false)),
		Some("right") => (Some(false), Some(true)),
		_ => (None, None),
	};
	let projection = text(&side_data("Spherical Mapping")["projection"]).map(|kind| match kind.as_str() {
		"half equirectangular" => "half_equirect".into(),
		"equirectangular" => "equirect".into(),
		_ => kind,
	});
	Video {
		eye_width: stream["width"].as_u64(),
		eye_height: stream["height"].as_u64(),
		frames: number(&stream["nb_frames"]),
		duration: duration(stream),
		bit_depth: stream["pix_fmt"]
			.as_str()
			.and_then(|format| bit_depth(probe, format)),
		range: text(&stream["color_range"]),
		primaries: text(&stream["color_primaries"]),
		transfer: text(&stream["color_transfer"]),
		matrix: text(&stream["color_space"]),
		views: stream["view_ids_available"]
			.as_str()
			.and_then(|ids| ids.split(',').map(|id| id.parse().ok()).collect()),
		left_eye,
		right_eye,
		primary_eye: text(&stereo["primary_eye"]).filter(|eye| eye != "none"),
		baseline_mm: stereo["baseline"]
			.as_u64()
			.filter(|micrometers| *micrometers > 0)
			.map(|micrometers| micrometers as f64 / 1000.0),
		hfov: fraction(&stereo["horizontal_field_of_view"])
			.filter(|(degrees, _)| *degrees > 0)
			.map(|(numerator, denominator)| numerator as f64 / denominator as f64),
		projection,
		bit_rate: number(&stream["bit_rate"]),
	}
}

fn audio_track(audio: &Value, video: &Value) -> Audio {
	let tags = &audio["tags"];
	Audio {
		codec: text(&audio["codec_name"]),
		packets: number(&audio["nb_frames"]),
		language: text(&tags["language"]).unwrap_or_else(|| "und".into()),
		name: text(&tags["name"]).or_else(|| text(&tags["title"])),
		offset_ms: start_seconds(audio)
			.zip(start_seconds(video))
			.map(|(audio, video)| ((audio - video) * 1_000_000.0).round() / 1000.0),
	}
}

pub(super) fn text(value: &Value) -> Option<String> {
	value
		.as_str()
		.filter(|text| *text != "unknown")
		.map(str::to_owned)
}

fn number(value: &Value) -> Option<u64> {
	value.as_str()?.parse().ok()
}

fn fraction(value: &Value) -> Option<(u64, u64)> {
	let (numerator, denominator) = value.as_str()?.split_once('/')?;
	let denominator = denominator.parse().ok().filter(|denominator| *denominator > 0)?;
	Some((numerator.parse().ok()?, denominator))
}

pub(super) fn start_seconds(stream: &Value) -> Option<f64> {
	let (numerator, denominator) = fraction(&stream["time_base"])?;
	Some(stream["start_pts"].as_i64()? as f64 * numerator as f64 / denominator as f64)
}

fn reduced(numerator: u64, denominator: u64) -> String {
	let (mut divisor, mut remainder) = (numerator, denominator);
	while remainder > 0 {
		(divisor, remainder) = (remainder, divisor % remainder);
	}
	format!("{}/{}", numerator / divisor, denominator / divisor)
}

fn duration(stream: &Value) -> Option<String> {
	let (numerator, denominator) = fraction(&stream["time_base"])?;
	let ticks = stream["duration_ts"].as_u64().filter(|ticks| *ticks > 0)?;
	Some(reduced(ticks.checked_mul(numerator)?, denominator))
}
