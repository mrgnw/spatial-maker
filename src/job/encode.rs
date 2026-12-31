use super::events::{Failure, Phase, Progress, Reason};
use super::process::Watch;
use super::scratch::Scratch;
use super::spec::{Job, Projection};
use super::verify;
use crate::decode::{DecodeError, YuvDecoder, YuvFormat};
use crate::error::SpatialError;
use crate::eyes::EyeSplitter;
use crate::spatial_video::{
	self, ColorTags, PixelFormat, SpatialMetadata, SpatialVideoWriter, VideoFormat,
};
use crate::stall::TICK;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const STOP_WAIT: Duration = Duration::from_secs(2);
pub const DISK_FULL: [&str; 2] = ["Code=-11807 ", "NSPOSIXErrorDomain Code=28 "];

pub struct Encoded {
	pub eye_width: u32,
	pub eye_height: u32,
	pub frames: u64,
	pub start: f64,
	pub length: Option<f64>,
}

#[derive(Default)]
struct Shared {
	decoder_steps: Arc<AtomicU64>,
	frames: AtomicU64,
	encoded_ms: AtomicU64,
	abandoned: AtomicBool,
}

impl Shared {
	async fn abandoned(&self) {
		while !self.abandoned.load(Ordering::SeqCst) {
			tokio::time::sleep(TICK).await;
		}
	}
}

impl From<DecodeError> for Failure {
	fn from(error: DecodeError) -> Self {
		let reason = match error {
			DecodeError::ToolUnavailable(_) => Reason::ToolUnavailable,
			DecodeError::Stalled(_) => Reason::Stalled,
			_ => Reason::MediaDecodeError,
		};
		Self::new(reason, error.to_string())
	}
}

fn encode_failed(error: SpatialError) -> Failure {
	let detail = error.to_string();
	let disk_full = DISK_FULL.iter().any(|code| detail.contains(code));
	let reason = if disk_full { Reason::FilesystemError } else { Reason::EncodeFailed };
	Failure::new(reason, detail)
}

pub fn run(
	job: &Job,
	color: ColorTags,
	duration: f64,
	audio_start: Option<f64>,
	scratch: &Scratch,
	watch: &Watch,
) -> Result<Encoded, Failure> {
	let mut progress = Progress::start(Phase::Encode);
	let shared = Arc::<Shared>::default();
	let worker = {
		let (job, video, shared) = (job.clone(), scratch.video().to_path_buf(), Arc::clone(&shared));
		thread::spawn(move || work(&job, color, video, audio_start, &shared))
	};

	let mut running = Duration::ZERO;
	let supervised = watch.supervise(
		"the encoder",
		&mut progress,
		|| Ok(worker.is_finished().then_some(())),
		|progress, counted| {
			running += counted;
			check_size(job, scratch)?;
			let frames = shared.frames.load(Ordering::SeqCst);
			if frames > 0 {
				let encoded = shared.encoded_ms.load(Ordering::SeqCst) as f64 / 1000.0;
				let pct = (100.0 * encoded / duration.max(0.001)).min(99.9);
				progress.encoding(pct, frames as f64 / running.as_secs_f64());
			}
			Ok(shared.decoder_steps.load(Ordering::SeqCst) + frames + scratch.bytes())
		},
	);
	if let Err(failure) = supervised {
		shared.abandoned.store(true, Ordering::SeqCst);
		let asked = Instant::now();
		while !worker.is_finished() && asked.elapsed() < STOP_WAIT {
			thread::sleep(TICK);
		}
		return Err(failure);
	}
	let encoded = worker
		.join()
		.unwrap_or_else(|_| Err(Failure::new(Reason::InternalError, "the encoder panicked, see stderr")))?;
	check_size(job, scratch)?;
	check_bit_rate(job, scratch, watch, &mut progress)?;
	progress.finish();
	Ok(encoded)
}

pub fn check_size(job: &Job, scratch: &Scratch) -> Result<(), Failure> {
	let bytes = scratch.video_bytes();
	if bytes > job.max_output_bytes {
		let detail = format!("{bytes} bytes written, limit {}", job.max_output_bytes);
		return Err(Failure::new(Reason::OutputLimit, detail));
	}
	Ok(())
}

fn check_bit_rate(
	job: &Job,
	scratch: &Scratch,
	watch: &Watch,
	progress: &mut Progress,
) -> Result<(), Failure> {
	let Some(limit) = job.max_bit_rate else {
		return Ok(());
	};
	let bit_rate = verify::bit_rate(scratch.video(), watch, progress)?;
	if bit_rate > limit {
		let detail = format!("the video has {bit_rate} bits per second, limit {limit}");
		return Err(Failure::new(Reason::OutputSizeExceeded, detail));
	}
	Ok(())
}

fn work(
	job: &Job,
	color: ColorTags,
	video: PathBuf,
	audio_start: Option<f64>,
	shared: &Shared,
) -> Result<Encoded, Failure> {
	let runtime = tokio::runtime::Builder::new_current_thread()
		.enable_all()
		.build()
		.map_err(|error| Failure::new(Reason::InternalError, format!("runtime: {error}")))?;
	runtime.block_on(async {
		tokio::select! {
			encoded = encode(job, color, video, audio_start, shared) => encoded,
			() = shared.abandoned() => Err(Failure::new(Reason::InternalError, "the encoder was stopped")),
		}
	})
}

async fn encode(
	job: &Job,
	color: ColorTags,
	video: PathBuf,
	audio_start: Option<f64>,
	shared: &Shared,
) -> Result<Encoded, Failure> {
	let mut decoder = YuvDecoder::open_for_job(&job.source, Duration::MAX).await?;
	decoder.count_steps(Arc::clone(&shared.decoder_steps));
	let splitter = EyeSplitter::new(
		decoder.format(),
		decoder.width(),
		decoder.height(),
		job.packing,
		job.fullness,
		job.eye_order,
	)
	.map_err(encode_failed)?;
	let (eye_width, eye_height) = splitter.eye_size();
	let pixel_format = match decoder.format() {
		YuvFormat::Nv12 => PixelFormat::Nv12,
		YuvFormat::P010 => PixelFormat::P010,
	};
	let format = VideoFormat {
		width: eye_width,
		height: eye_height,
		pixel_format,
		projection: match job.projection {
			Projection::Rectilinear => spatial_video::Projection::Rectilinear,
			Projection::HalfEquirect => spatial_video::Projection::HalfEquirectangular,
			Projection::Equirect => spatial_video::Projection::Equirectangular,
			Projection::Fisheye => spatial_video::Projection::Fisheye,
		},
		color,
		bit_rate: job.bit_rate,
	};
	let metadata = SpatialMetadata {
		baseline_mm: 0.0,
		horizontal_fov_degrees: job.hfov,
		disparity_adjustment: 0.0,
	};
	let mut writer = SpatialVideoWriter::new(&video, None, &format, &metadata).map_err(encode_failed)?;

	if let Some(seconds) = audio_start {
		writer.start_no_later_than(seconds);
	}

	let mut first = None;
	let mut frames = 0;
	let mut packed = Vec::new();
	let mut eyes = [Vec::new(), Vec::new()];
	while let Some(time) = decoder.next_frame_into(&mut packed).await? {
		splitter.split_into(&packed, &mut eyes);
		let [left, right] = &eyes;
		writer.append_raw(left, right, time).map_err(encode_failed)?;
		let seconds = time.seconds();
		let encoded = seconds - *first.get_or_insert(seconds);
		frames += 1;
		shared.encoded_ms.store((encoded * 1000.0) as u64, Ordering::SeqCst);
		shared.frames.store(frames, Ordering::SeqCst);
	}
	let length = decoder.timing().zip(first).map(|(timing, first)| timing.end.seconds() - first);
	match decoder.timing() {
		Some(timing) => writer.finish_with(timing),
		None => writer.finish(),
	}
	.map_err(encode_failed)?;
	let start = first.ok_or_else(|| Failure::new(Reason::MediaDecodeError, "no frame was decoded"))?;
	Ok(Encoded { eye_width, eye_height, frames, start, length })
}
