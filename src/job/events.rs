use serde::Serialize;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const DETAIL_LIMIT: usize = 1000;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(500);
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(3);

#[derive(Serialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
	Preflight,
	Decode,
	Encode,
	Mux,
	Verify,
}

#[derive(Serialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
	AlreadyMultiview,
	AudioChanged,
	AudioLanguageMissing,
	AudioMissing,
	AudioNameMissing,
	BadJob,
	BitDepthLower,
	Cancelled,
	ColorMismatch,
	EncodeFailed,
	EyeAssignmentMismatch,
	EyeAssignmentUnverified,
	EyeContentMismatch,
	EyeSizeMismatch,
	FilesystemError,
	InternalError,
	InvalidProbeOutput,
	MediaDecodeError,
	MuxFailed,
	NotStereo,
	OutputExists,
	OutputLimit,
	OutputSizeExceeded,
	SourceUnavailable,
	Stalled,
	SubtitleMissing,
	ToolUnavailable,
	UnexpectedAudioTimeline,
	UnexpectedDecodedFrameCount,
	UnexpectedMultiviewFormat,
	UnexpectedProjection,
	UnexpectedVideoTimeline,
	UnsupportedContract,
	UnsupportedEyeDimensions,
	UnsupportedMode,
	UnsupportedVideoProperties,
	VideoMissing,
}

pub struct Failure {
	pub reason: Reason,
	pub detail: String,
}

impl Failure {
	pub fn new(reason: Reason, detail: impl Into<String>) -> Self {
		Self {
			reason,
			detail: detail.into(),
		}
	}
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
	Progress {
		phase: Phase,
		pct: f64,
		fps: Option<f64>,
	},
	Result {
		ok: bool,
		phase: Phase,
		reason: Reason,
		detail: String,
	},
	#[serde(rename = "result")]
	Success {
		ok: bool,
		output: PathBuf,
		eye_width: u32,
		eye_height: u32,
		frames: u64,
		duration: String,
	},
}

impl Event {
	pub fn failure(phase: Phase, failure: Failure) -> Self {
		let phase = match (phase, failure.reason) {
			(Phase::Encode, Reason::MediaDecodeError | Reason::ToolUnavailable) => Phase::Decode,
			_ => phase,
		};
		let detail = failure.detail.chars().take(DETAIL_LIMIT).collect();
		Self::Result {
			ok: false,
			phase,
			reason: failure.reason,
			detail,
		}
	}
}

pub fn emit(event: &impl Serialize) {
	let line = serde_json::to_string(event).expect("events always serialize");
	let mut stdout = std::io::stdout().lock();
	if let Err(error) = writeln!(stdout, "{line}").and_then(|()| stdout.flush()) {
		eprintln!("cannot write event: {error}");
	}
}

pub struct Progress {
	phase: Option<Phase>,
	pct: f64,
	fps: Option<f64>,
	written: Instant,
}

impl Progress {
	pub fn start(phase: Phase) -> Self {
		emit(&Event::Progress {
			phase,
			pct: 0.0,
			fps: None,
		});
		Self {
			phase: Some(phase),
			pct: 0.0,
			fps: None,
			written: Instant::now(),
		}
	}

	pub fn silent() -> Self {
		Self {
			phase: None,
			pct: 0.0,
			fps: None,
			written: Instant::now(),
		}
	}

	pub fn advance(&mut self, pct: f64) {
		assert!(pct >= self.pct && pct <= 100.0);
		self.pct = pct;
		if self.written.elapsed() >= PROGRESS_INTERVAL {
			self.write();
		}
	}

	pub fn encoding(&mut self, pct: f64, fps: f64) {
		self.fps = Some(fps);
		self.advance(pct.max(self.pct));
	}

	pub fn finish(mut self) {
		self.pct = 100.0;
		self.write();
	}

	pub fn heartbeat(&mut self) {
		if self.written.elapsed() >= HEARTBEAT_INTERVAL {
			self.write();
		}
	}

	fn write(&mut self) {
		if let Some(phase) = self.phase {
			emit(&Event::Progress {
				phase,
				pct: self.pct,
				fps: self.fps,
			});
		}
		self.written = Instant::now();
	}
}
