use super::audio::{self, AudioSource};
use super::events::{Failure, Progress, Reason};
use super::process::{collect, Watch};
use super::scratch::rename_without_replacing;
use super::spec::{Fullness, Job, Packing};
use super::verify::TEXT_SUBTITLES;
use crate::spatial_video::ColorTags;
use serde_json::Value;
use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{ChildStdout, Command};

const EYE_LIMIT: u64 = 8192;
const PAST_THE_END: [&str; 2] = ["-read_intervals", "999999999%"];
const SEEK_LIMIT: Duration = Duration::from_secs(30);
const HDR_TRANSFERS: [&str; 2] = ["smpte2084", "arib-std-b67"];
const SAMPLE_POSITIONS: [f64; 8] = [0.0, 0.5, 0.9, 0.25, 0.75, 0.1, 0.4, 0.6];
const INFORMATIVE_SAMPLES: usize = 3;
const HALF: usize = 128;
const BLOCK: usize = 16;
const MAX_PARALLAX: usize = 8;
const MAX_VERTICAL_OFFSET: usize = 1;
const MIN_BLOCK_DETAIL: f64 = 4.0;
const MIN_TEXTURED_BLOCKS: usize = 4;
const MATCH_ERROR: f64 = 0.4;
const MIN_MATCHED_SHARE: f64 = 0.15;

pub struct Video {
	stream: u64,
	pub duration: f64,
	pub color: ColorTags,
	pub audio: Vec<AudioSource>,
	uncopied: Vec<String>,
}

pub fn check(job: &Job, watch: &Watch, progress: &mut Progress) -> Result<Video, Failure> {
	check_paths(job)?;
	std::env::set_var("TMPDIR", &job.work_dir);
	let video = probe(job, watch, progress)?;
	progress.advance(25.0);
	check_stereo(job, &video, watch, progress)?;
	if !video.uncopied.is_empty() {
		return Err(Failure::new(
			Reason::UnsupportedMode,
			format!("this build cannot copy {} yet", video.uncopied.join(", ")),
		));
	}
	Ok(video)
}

fn uncopied(probe: &Value) -> Vec<String> {
	let count = |list: &str, wanted: fn(&Value) -> bool| {
		probe[list].as_array().map_or(0, |items| items.iter().filter(|item| wanted(item)).count())
	};
	let is_text = |stream: &Value| {
		stream["codec_name"].as_str().is_some_and(|codec| TEXT_SUBTITLES.contains(&codec))
	};
	[
		("text subtitle track", count("streams", is_text)),
		("chapter", count("chapters", |_| true)),
	]
	.into_iter()
	.filter(|(_, found)| *found > 0)
	.map(|(kind, found)| format!("{found} {kind}{}", if found == 1 { "" } else { "s" }))
	.collect()
}

fn check_paths(job: &Job) -> Result<(), Failure> {
	let bad_job = |detail: String| Failure::new(Reason::BadJob, detail);
	let unavailable = |detail: String| Failure::new(Reason::SourceUnavailable, detail);

	let source = fs::metadata(&job.source).map_err(|error| unavailable(format!("source: {error}")))?;
	if !source.is_file() {
		return Err(unavailable("source: not a regular file".into()));
	}
	File::open(&job.source).map_err(|error| unavailable(format!("source: {error}")))?;

	let work_dir = fs::metadata(&job.work_dir).map_err(|error| bad_job(format!("work_dir: {error}")))?;
	if !work_dir.is_dir() {
		return Err(bad_job("work_dir: not a directory".into()));
	}
	let real_source =
		fs::canonicalize(&job.source).map_err(|error| unavailable(format!("source: {error}")))?;
	let real_work_dir =
		fs::canonicalize(&job.work_dir).map_err(|error| bad_job(format!("work_dir: {error}")))?;
	if real_source.starts_with(real_work_dir) {
		return Err(bad_job("source: inside work_dir".into()));
	}

	if !job.output.as_os_str().to_string_lossy().ends_with(".mov") {
		return Err(bad_job("output: does not end in .mov".into()));
	}
	match fs::symlink_metadata(&job.output) {
		Ok(output) if (output.dev(), output.ino()) == (source.dev(), source.ino()) => {
			return Err(bad_job("output: is the source".into()));
		}
		Ok(_) => return Err(Failure::new(Reason::OutputExists, "output exists")),
		Err(error) if error.kind() == ErrorKind::NotFound => {}
		Err(error) => return Err(bad_job(format!("output: {error}"))),
	}
	let parent = job.output.parent().expect("an absolute .mov path has a parent");
	let parent = fs::metadata(parent).map_err(|error| bad_job(format!("output parent: {error}")))?;
	if !parent.is_dir() || parent.dev() != work_dir.dev() {
		return Err(bad_job(
			"output: parent is not a directory on the work_dir filesystem".into(),
		));
	}

	check_writable(job)
}

fn check_writable(job: &Job) -> Result<(), Failure> {
	let [trial, moved] =
		["write", "move"].map(|step| job.work_dir.join(format!("sm-{step}-test-{}", std::process::id())));
	OpenOptions::new()
		.write(true)
		.create_new(true)
		.open(&trial)
		.and_then(|_| {
			rename_without_replacing(&trial, &moved).inspect_err(|_| drop(fs::remove_file(&trial)))
		})
		.and_then(|()| fs::remove_file(&moved))
		.map_err(|error| {
			let reason = match error.kind() {
				ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem => Reason::BadJob,
				_ => Reason::FilesystemError,
			};
			Failure::new(reason, format!("work_dir: {error}"))
		})
}

pub(super) fn ffprobe(path: &Path, watch: &Watch, progress: &mut Progress) -> Result<Value, Failure> {
	let invalid = |detail: &str| Failure::new(Reason::InvalidProbeOutput, detail);
	let output = watch.output(
		Command::new("ffprobe")
			.args([
				"-v",
				"error",
				"-show_streams",
				"-show_format",
				"-show_chapters",
				"-show_pixel_formats",
				"-of",
				"json",
			])
			.arg(path),
		progress,
		collect,
	)?;
	if !output.status.success() {
		return Err(invalid("ffprobe cannot read the file"));
	}
	serde_json::from_slice(&output.stdout).map_err(|_| invalid("ffprobe wrote invalid JSON"))
}

pub(super) fn video_stream(probe: &Value) -> Result<&Value, Failure> {
	probe["streams"]
		.as_array()
		.ok_or_else(|| Failure::new(Reason::InvalidProbeOutput, "no stream list"))?
		.iter()
		.find(|stream| stream["codec_type"] == "video" && stream["disposition"]["attached_pic"] != 1)
		.ok_or_else(|| Failure::new(Reason::VideoMissing, "no video stream"))
}

pub(super) fn bit_depth(probe: &Value, pixel_format: &str) -> Option<u64> {
	probe["pixel_formats"]
		.as_array()?
		.iter()
		.find(|format| format["name"] == pixel_format)?["components"][0]["bit_depth"]
		.as_u64()
}

fn probe(job: &Job, watch: &Watch, progress: &mut Progress) -> Result<Video, Failure> {
	let invalid = |detail: &str| Failure::new(Reason::InvalidProbeOutput, detail);
	let probe = ffprobe(&job.source, watch, progress)?;
	let stream = video_stream(&probe)?;

	if stream["codec_name"] == "hevc" && has_two_views(&stream["view_ids_available"]) {
		return Err(Failure::new(
			Reason::AlreadyMultiview,
			"source has two HEVC views",
		));
	}

	let (Some(index), Some(mut width), Some(mut height), Some(pixel_format)) = (
		stream["index"].as_u64(),
		stream["width"].as_u64().filter(|width| *width > 0),
		stream["height"].as_u64().filter(|height| *height > 0),
		stream["pix_fmt"].as_str(),
	) else {
		return Err(invalid("video size or pixel format is unknown"));
	};
	let bit_depth = bit_depth(&probe, pixel_format).ok_or_else(|| invalid("bit depth is unknown"))?;
	let transfer = stream["color_transfer"].as_str().unwrap_or_default();
	if bit_depth > 10 || HDR_TRANSFERS.contains(&transfer) {
		let detail = format!("{bit_depth}-bit, transfer {transfer}");
		return Err(Failure::new(Reason::UnsupportedVideoProperties, detail));
	}
	let color = ColorTags::from_ffprobe_stream(stream)
		.map_err(|error| Failure::new(Reason::UnsupportedVideoProperties, error.to_string()))?;

	let rotation = stream["side_data_list"]
		.as_array()
		.and_then(|list| list.iter().find_map(|data| data["rotation"].as_i64()))
		.unwrap_or(0);
	if rotation.rem_euclid(180) == 90 {
		std::mem::swap(&mut width, &mut height);
	}
	check_eye_size(job, width, height)?;

	let container = probe["format"]["format_name"].as_str().unwrap_or_default();
	let duration = match declared_seconds(container, stream) {
		Some(seconds) => seconds,
		None => {
			let start = clock_seconds(&probe["format"]["start_time"]).unwrap_or(0.0);
			last_packet_end(job, index, watch, progress)? - start
		}
	};
	Ok(Video {
		stream: index,
		duration,
		color,
		audio: audio::sources(&probe),
		uncopied: uncopied(&probe),
	})
}

fn declared_seconds(container: &str, stream: &Value) -> Option<f64> {
	let declared = if container.starts_with("mov,") {
		&stream["duration"]
	} else {
		&stream["tags"]["DURATION"]
	};
	clock_seconds(declared)
}

fn last_packet_end(job: &Job, stream: u64, watch: &Watch, progress: &mut Progress) -> Result<f64, Failure> {
	match packet_end(job, stream, &PAST_THE_END, &watch.with_stall_limit(SEEK_LIMIT), progress) {
		Ok(Some(end)) => return Ok(end),
		Err(failure) if failure.reason != Reason::Stalled => return Err(failure),
		_ => eprintln!("preflight: no packets after a seek to the end, reading them all"),
	}
	packet_end(job, stream, &[], watch, progress)?
		.ok_or_else(|| Failure::new(Reason::InvalidProbeOutput, "cannot read the video packet times"))
}

fn packet_end(
	job: &Job,
	stream: u64,
	interval: &[&str],
	watch: &Watch,
	progress: &mut Progress,
) -> Result<Option<f64>, Failure> {
	let output = watch.output(
		Command::new("ffprobe")
			.args(["-v", "error", "-select_streams", &stream.to_string()])
			.args(interval)
			.args(["-show_entries", "packet=pts_time,dts_time,duration_time", "-of", "csv=p=0"])
			.arg(&job.source),
		progress,
		latest_end,
	)?;
	Ok(output.stdout.filter(|_| output.status.success()))
}

async fn latest_end(pipe: ChildStdout, advanced: &Cell<u64>) -> io::Result<Option<f64>> {
	let mut latest: Option<f64> = None;
	let mut lines = BufReader::new(pipe).lines();
	while let Some(line) = lines.next_line().await? {
		advanced.set(advanced.get() + 1);
		let mut fields = line.split(',').map(|field| field.parse::<f64>().ok());
		let [shown, decoded, duration] = [(); 3].map(|()| fields.next().flatten());
		if let Some(time) = shown.or(decoded) {
			let end = time + duration.unwrap_or(0.0);
			latest = Some(latest.map_or(end, |latest: f64| latest.max(end)));
		}
	}
	Ok(latest)
}

fn clock_seconds(value: &Value) -> Option<f64> {
	value
		.as_str()?
		.split(':')
		.try_fold(0.0, |total, part| Some(total * 60.0 + part.parse::<f64>().ok()?))
}

fn has_two_views(view_ids: &Value) -> bool {
	view_ids
		.as_str()
		.and_then(|ids| ids.split_once(','))
		.is_some_and(|(first, second)| first != second)
}

fn check_eye_size(job: &Job, width: u64, height: u64) -> Result<(), Failure> {
	let (packed, other) = match job.packing {
		Packing::SideBySide => (width, height),
		Packing::TopBottom => (height, width),
	};
	let (eye_width, eye_height) = match (job.fullness, job.packing) {
		(Fullness::Half, _) => (width, height),
		(Fullness::Full, Packing::SideBySide) => (width / 2, height),
		(Fullness::Full, Packing::TopBottom) => (width, height / 2),
	};
	if packed % 4 != 0 || other % 2 != 0 || eye_width > EYE_LIMIT || eye_height > EYE_LIMIT {
		let detail = format!("frame {width}x{height}, eye {eye_width}x{eye_height}");
		return Err(Failure::new(Reason::UnsupportedEyeDimensions, detail));
	}
	Ok(())
}

fn check_stereo(job: &Job, video: &Video, watch: &Watch, progress: &mut Progress) -> Result<(), Failure> {
	let (width, height) = match job.packing {
		Packing::SideBySide => (HALF * 2, HALF),
		Packing::TopBottom => (HALF, HALF * 2),
	};
	let mut shares = Vec::new();
	let mut decoded = 0;
	for (index, position) in SAMPLE_POSITIONS.into_iter().enumerate() {
		if shares.len() == INFORMATIVE_SAMPLES {
			break;
		}
		let seconds = video.duration * position;
		let output = watch.output(
			Command::new("ffmpeg")
				.args([
					"-nostdin",
					"-hide_banner",
					"-nostats",
					"-v",
					"level+info",
					"-hwaccel",
					"videotoolbox",
				])
				.args(["-noaccurate_seek", "-ss", &format!("{seconds:.3}"), "-i"])
				.arg(&job.source)
				.args(["-map", &format!("0:{}", video.stream), "-frames:v", "1"])
				.args([
					"-vf",
					&format!(
						"showinfo=checksum=0,select='gte(t,0)',scale={width}:{height}:flags=area,format=gray"
					),
				])
				.args(["-f", "rawvideo", "pipe:1"]),
			progress,
			collect,
		)?;
		if !output.status.success() {
			return Err(Failure::new(
				Reason::InvalidProbeOutput,
				format!("cannot decode at {seconds:.3} s"),
			));
		}
		progress.advance(25.0 + 9.0 * (index + 1) as f64);
		if output.stdout.len() != width * height {
			continue;
		}
		decoded += 1;
		let [first, second] = halves(&output.stdout, job.packing);
		if let Some(share) = matched_share(&first, &second) {
			eprintln!("preflight: {share:.2} of blocks match across halves at {seconds:.3} s");
			shares.push(share);
		}
	}
	if decoded == 0 {
		return Err(Failure::new(
			Reason::InvalidProbeOutput,
			"no frame can be decoded",
		));
	}
	shares.sort_by(f64::total_cmp);
	match shares.get(shares.len() / 2) {
		Some(&median) if median < MIN_MATCHED_SHARE => {
			let detail = format!("only {median:.2} of blocks match across the two halves");
			Err(Failure::new(Reason::NotStereo, detail))
		}
		Some(_) => Ok(()),
		None => Err(Failure::new(
			Reason::NotStereo,
			"no sampled frame has enough detail to decide",
		)),
	}
}

fn halves(frame: &[u8], packing: Packing) -> [Vec<u8>; 2] {
	match packing {
		Packing::TopBottom => {
			let (top, bottom) = frame.split_at(HALF * HALF);
			[top.to_vec(), bottom.to_vec()]
		}
		Packing::SideBySide => [0, HALF].map(|left| {
			frame
				.chunks(HALF * 2)
				.flat_map(|row| row[left..left + HALF].to_vec())
				.collect()
		}),
	}
}

fn block(half: &[u8], x: usize, y: usize) -> impl Iterator<Item = f64> + '_ {
	half[y * HALF..(y + BLOCK) * HALF]
		.chunks(HALF)
		.flat_map(move |row| row[x..x + BLOCK].iter().map(|&pixel| f64::from(pixel)))
}

fn horizontal_spread(pixels: &[f64]) -> f64 {
	let energy: f64 = pixels
		.chunks(BLOCK)
		.map(|row| {
			let mean = row.iter().sum::<f64>() / BLOCK as f64;
			row.iter().map(|pixel| (pixel - mean).powi(2)).sum::<f64>()
		})
		.sum();
	(energy / pixels.len() as f64).sqrt()
}

fn matched_share(first: &[u8], second: &[u8]) -> Option<f64> {
	let area = (BLOCK * BLOCK) as f64;
	let last = HALF - BLOCK;
	let (mut textured, mut matched) = (0, 0);
	for y in (0..HALF).step_by(BLOCK) {
		for x in (0..HALF).step_by(BLOCK) {
			let pixels: Vec<f64> = block(first, x, y).collect();
			let spread = horizontal_spread(&pixels);
			if spread < MIN_BLOCK_DETAIL {
				continue;
			}
			textured += 1;
			let rows = y.saturating_sub(MAX_VERTICAL_OFFSET)..=(y + MAX_VERTICAL_OFFSET).min(last);
			let found = rows.into_iter().any(|row| {
				(x.saturating_sub(MAX_PARALLAX)..=(x + MAX_PARALLAX).min(last)).any(|column| {
					let difference: f64 = block(second, column, row)
						.zip(&pixels)
						.map(|(a, b)| (a - b).abs())
						.sum();
					difference / area < MATCH_ERROR * spread
				})
			});
			matched += usize::from(found);
		}
	}
	(textured >= MIN_TEXTURED_BLOCKS).then(|| matched as f64 / textured as f64)
}
