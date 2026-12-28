use serde::Serialize;
use std::io::Write;
use std::time::{Duration, Instant};

const DETAIL_LIMIT: usize = 1000;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(500);
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(3);

#[derive(Serialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
	Preflight,
}

#[derive(Serialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
	AlreadyMultiview,
	BadJob,
	Cancelled,
	FilesystemError,
	InternalError,
	InvalidProbeOutput,
	NotStereo,
	OutputExists,
	SourceUnavailable,
	Stalled,
	ToolUnavailable,
	UnexpectedMultiviewFormat,
	UnexpectedProjection,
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
}

impl Event {
	pub fn failure(phase: Phase, failure: Failure) -> Self {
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
			written: Instant::now(),
		}
	}

	pub fn silent() -> Self {
		Self {
			phase: None,
			pct: 0.0,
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
				fps: None,
			});
		}
		self.written = Instant::now();
	}
}
