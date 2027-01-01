use super::audio::{self, is_text_subtitle, AudioTrack};
use super::compare::{self, SourceComparison};
use super::encode::Encoded;
use super::events::{emit, Failure, Phase, Progress, Reason};
use super::preflight::{bit_depth, ffprobe, oriented_dimensions, video_stream};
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
pub(super) struct Video {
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
	fn failed(failure: Failure) -> Self {
		Self { reason: failure.reason, ok: false, detail: Some(failure.detail) }
	}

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
	run_with_source(file, projection, hfov, None)
}

pub fn run_with_source(file: &Path, projection: Option<&str>, hfov: Option<f64>, source: Option<SourceComparison<'_>>) -> i32 {
	let report = catch_unwind(AssertUnwindSafe(|| {
		let mut watch = Watch::install()?;
		watch.set_stall_seconds(STALL_SECONDS);
		let mut progress = Progress::silent();
		let contents = probe(file, &watch, &mut progress)?;
		let mut source_rate = None;
		let mut checks = basic_checks(&contents, projection, hfov, source.is_some());
		if let Some(source) = source {
			if let Err(failure) = compare_source(file, &contents, source, &watch, &mut progress, &mut checks, &mut source_rate) {
				checks.push(Check::failed(failure));
			}
		}
		watch.check_cancelled()?;
		Ok(make_report(Ok(contents), checks, source_rate))
	})).unwrap_or_else(|_| Err(Failure::new(Reason::InternalError, "spatial-maker panicked, see stderr")));
	let report = report.unwrap_or_else(|error| make_report(Err(error), Vec::new(), None));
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
	source: &super::preflight::Video,
	encoded: &Encoded,
	file: &Path,
	watch: &Watch,
) -> Result<String, Failure> {
	let mut progress = Progress::start(Phase::Verify);
	let contents = probe(file, watch, &mut progress)?;
	let mut checks = basic_checks(&contents, Some(job.projection.name()), job.hfov, true);
	let size = (u64::from(encoded.eye_width), u64::from(encoded.eye_height));
	checks.extend(metadata_checks(&contents, &source.metadata, size, source.extra.subtitles.len())?);
	checks.push(frame_count(&contents.video, encoded.frames));
	if checks.iter().all(|check| check.ok) {
		let audio = audio::expected_tracks(&job.source, &source.audio, encoded.start, watch, &mut progress)?;
		checks.extend(check_audio(&contents.audio, &audio));
	}
	if job.source_check && checks.iter().all(|check| check.ok) {
		let source = SourceComparison { path: &job.source, packing: job.packing, fullness: job.fullness, eye_order: job.eye_order };
		compare_source(file, &contents, source, watch, &mut progress, &mut checks, &mut None)?;
	}
	if let Some(failed) = checks.into_iter().find(|check| !check.ok) {
		return Err(Failure::new(failed.reason, failed.detail.unwrap_or_default()));
	}
	let late_length = encoded.length.filter(|_| contents.video_start.is_some_and(|start| start > 0.0));
	let probed_duration = contents.video.duration
		.ok_or_else(|| Failure::new(Reason::InvalidProbeOutput, "the output has no duration"))?;
	let duration = late_length
		.map(|seconds| reduced((seconds * f64::from(TIMESCALE)).round() as u64, TIMESCALE.into()))
		.unwrap_or(probed_duration);
	progress.finish();
	Ok(duration)
}

fn basic_checks(contents: &Contents, projection: Option<&str>, hfov: Option<f64>, strict: bool) -> Vec<Check> {
	let mut checks = vec![check_multiview(contents)];
	if let Some(expected) = projection {
		checks.push(check_projection(&contents.video, expected, hfov, strict));
	}
	checks
}

fn compare_source(
	file: &Path,
	contents: &Contents,
	settings: SourceComparison<'_>,
	watch: &Watch,
	progress: &mut Progress,
	checks: &mut Vec<Check>,
	source_rate: &mut Option<u64>,
) -> Result<(), Failure> {
	let raw = probe_values(settings.path, watch, progress)?;
	let stream = video_stream(&raw)?;
	let source = video(&raw, stream);
	*source_rate = source.bit_rate;
	let (width, height) = source.eye_width.zip(source.eye_height)
		.ok_or_else(|| Failure::new(Reason::InvalidProbeOutput, "unknown source dimensions"))?;
	let (width, height) = oriented_dimensions(stream, width, height);
	let expected_size = compare::dimensions(width, height, settings.packing, settings.fullness);
	let found = &contents.video;
	let subtitle_count = raw["streams"].as_array().into_iter().flatten().filter(|stream| is_text_subtitle(stream)).count();
	checks.extend(metadata_checks(contents, &source, expected_size, subtitle_count)?);
	if checks.iter().any(|check| !check.ok) {
		return Ok(());
	}
	progress.advance(20.0);
	let expected = compare::times(settings.path, watch, progress)?;
	progress.advance(35.0);
	let written = compare::times(file, watch, progress)?;
	progress.advance(50.0);
	let count_matches = expected.len() == written.len() && found.frames == Some(expected.len() as u64);
	checks.push(Check::new(Reason::UnexpectedDecodedFrameCount, count_matches, || {
		format!("{} output frames ({:?} declared), source {}", written.len(), found.frames, expected.len())
	}));
	if !count_matches {
		return Ok(());
	}
	let diff = compare::timeline(&expected, &written);
	checks.push(Check::new(Reason::UnexpectedVideoTimeline, diff.is_none(), || diff.unwrap_or_default()));
	let audio = audio::expected_tracks(settings.path, &audio::sources(&raw), expected[0], watch, progress)?;
	checks.extend(check_audio(&contents.audio, &audio));
	if checks.iter().any(|check| !check.ok) {
		return Ok(());
	}
	progress.advance(65.0);
	let eyes = compare::eyes(settings, file, &expected, &written, watch, progress);
	match eyes {
		Ok(()) => checks.extend([Reason::EyeContentMismatch, Reason::EyeAssignmentMismatch, Reason::EyeAssignmentUnverified]
			.map(|reason| Check::new(reason, true, String::new))),
		Err(error) => checks.push(Check::failed(error)),
	}
	Ok(())
}

fn metadata_checks(contents: &Contents, source: &Video, expected_size: (u64, u64), subtitle_count: usize) -> Result<[Check; 4], Failure> {
	let found = &contents.video;
	let size = found.eye_width.zip(found.eye_height);
	let depth = source.bit_depth.ok_or_else(|| Failure::new(Reason::InvalidProbeOutput, "unknown source bit depth"))?;
	Ok([
		Check::new(Reason::EyeSizeMismatch, size == Some(expected_size), || {
			format!("eye {size:?}, expected {expected_size:?}")
		}),
		Check::new(Reason::BitDepthLower, found.bit_depth >= Some(depth), || {
			format!("bit depth {:?}, source {depth}", found.bit_depth)
		}),
		check_color(found, source),
		Check::new(Reason::SubtitleMissing, contents.subtitles == subtitle_count, || {
			format!("{} text subtitle tracks, source {subtitle_count}", contents.subtitles)
		}),
	])
}

fn frame_count(video: &Video, expected: u64) -> Check {
	Check::new(Reason::UnexpectedDecodedFrameCount, video.frames == Some(expected), || {
		format!("{:?} frames, expected {expected}", video.frames)
	})
}

fn check_color(found: &Video, source: &Video) -> Check {
	let fields = [
		("range", found.range.as_deref(), source.range.as_deref().unwrap_or("tv")),
		("primaries", found.primaries.as_deref(), source.primaries.as_deref().unwrap_or("bt709")),
		("transfer", found.transfer.as_deref(), source.transfer.as_deref().unwrap_or("bt709")),
		("matrix", found.matrix.as_deref(), source.matrix.as_deref().unwrap_or("bt709")),
	];
	let mismatch = fields.into_iter().find(|(_, actual, expected)| *actual != Some(*expected));
	Check::new(Reason::ColorMismatch, mismatch.is_none(), || {
		let (field, actual, expected) = mismatch.expect("a failed color check has a mismatch");
		format!("{field} {:?}, source {expected}", actual)
	})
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

fn make_report(contents: Result<Contents, Failure>, checks: Vec<Check>, source_bit_rate: Option<u64>) -> Report {
	let mut report = Report {
		contract: CONTRACT,
		ok: false,
		reason: None,
		detail: None,
		video: None,
		audio: Vec::new(),
		subtitles: 0,
		source_bit_rate,
		checks,
	};
	let contents = match contents {
		Ok(contents) => contents,
		Err(failure) => {
			report.reason = Some(failure.reason);
			report.detail = Some(failure.detail);
			return report;
		}
	};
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

fn check_projection(video: &Video, expected: &str, hfov: Option<f64>, strict: bool) -> Check {
	let found = video.projection.as_deref();
	let kind_matches = found == Some(expected) || (expected == "rectilinear" && found.is_none());
	let hfov_matches = hfov.map_or(!strict || video.hfov.is_none(), |expected| {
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

fn probe_values(file: &Path, watch: &Watch, progress: &mut Progress) -> Result<Value, Failure> {
	let unavailable = |detail: String| Failure::new(Reason::SourceUnavailable, detail);
	let path = fs::canonicalize(file).map_err(|error| unavailable(error.to_string()))?;
	if !path.is_file() {
		return Err(unavailable("not a regular file".into()));
	}
	File::open(&path).map_err(|error| unavailable(error.to_string()))?;

	ffprobe(&path, watch, progress)
}

fn probe(file: &Path, watch: &Watch, progress: &mut Progress) -> Result<Contents, Failure> {
	let probe = probe_values(file, watch, progress)?;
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

pub(super) fn video(probe: &Value, stream: &Value) -> Video {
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
