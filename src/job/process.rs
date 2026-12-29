use super::events::{Failure, Progress, Reason};
use crate::stall::{StallClock, TICK};
use signal_hook::consts::{SIGCONT, SIGINT, SIGTERM};
use signal_hook::flag;
use std::io::{self, BufRead, BufReader, Read};
use std::process::{ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const STDOUT_LIMIT: u64 = 16 * 1024 * 1024;

#[derive(Clone)]
pub struct Watch {
	cancelled: Arc<AtomicBool>,
	resumed: Arc<AtomicBool>,
	stall_limit: Duration,
}

pub struct Output<T> {
	pub status: ExitStatus,
	pub stdout: T,
}

pub fn collect(pipe: ChildStdout, _advanced: &AtomicU64) -> io::Result<Vec<u8>> {
	let mut bytes = Vec::new();
	pipe.take(STDOUT_LIMIT).read_to_end(&mut bytes).map(|_| bytes)
}

fn count_frames(pipe: ChildStderr, advanced: &AtomicU64) {
	for line in BufReader::new(pipe).split(b'\n').map_while(Result::ok) {
		let line = String::from_utf8_lossy(&line);
		if line.contains("Parsed_showinfo") && line.contains(" n:") {
			advanced.fetch_add(1, Ordering::SeqCst);
		} else if !line.contains("[info]") {
			eprintln!("{line}");
		}
	}
}

impl Watch {
	pub fn install() -> Result<Self, Failure> {
		let watch = Self {
			cancelled: Arc::default(),
			resumed: Arc::default(),
			stall_limit: Duration::MAX,
		};
		let signals = [
			(SIGTERM, &watch.cancelled),
			(SIGINT, &watch.cancelled),
			(SIGCONT, &watch.resumed),
		];
		for (signal, raised) in signals {
			flag::register(signal, Arc::clone(raised))
				.map_err(|error| Failure::new(Reason::InternalError, format!("signal handler: {error}")))?;
		}
		Ok(watch)
	}

	pub fn set_stall_seconds(&mut self, seconds: u64) {
		self.stall_limit = Duration::from_secs(seconds);
	}

	pub fn with_stall_limit(&self, limit: Duration) -> Self {
		Self { stall_limit: self.stall_limit.min(limit), ..self.clone() }
	}

	pub fn check_cancelled(&self) -> Result<(), Failure> {
		if self.cancelled.load(Ordering::SeqCst) {
			return Err(Failure::new(Reason::Cancelled, "received SIGTERM or SIGINT"));
		}
		Ok(())
	}

	pub fn supervise<T>(
		&self,
		task: &str,
		progress: &mut Progress,
		mut done: impl FnMut() -> Result<Option<T>, Failure>,
		mut advanced: impl FnMut(&mut Progress, Duration) -> Result<u64, Failure>,
	) -> Result<T, Failure> {
		let mut clock = StallClock::start();
		let mut seen = 0;
		loop {
			if let Some(result) = done()? {
				return Ok(result);
			}
			self.check_cancelled()?;
			thread::sleep(TICK);
			let counted = clock.tick(&self.resumed);
			let count = advanced(progress, counted)?;
			if count != seen {
				seen = count;
				clock.restart();
				progress.heartbeat();
			}
			if clock.idle() >= self.stall_limit {
				let seconds = self.stall_limit.as_secs();
				return Err(Failure::new(
					Reason::Stalled,
					format!("{task} made no progress for {seconds} s"),
				));
			}
		}
	}

	pub fn output<T: Send + 'static>(
		&self,
		command: &mut Command,
		progress: &mut Progress,
		read: impl FnOnce(ChildStdout, &AtomicU64) -> io::Result<T> + Send + 'static,
	) -> Result<Output<T>, Failure> {
		self.check_cancelled()?;
		let tool = command.get_program().to_string_lossy().into_owned();
		let mut child = command
			.stdin(Stdio::null())
			.stdout(Stdio::piped())
			.spawn()
			.map_err(|error| Failure::new(Reason::ToolUnavailable, format!("{tool}: {error}")))?;
		let pipe = child.stdout.take().expect("stdout is piped");
		let advanced = Arc::new(AtomicU64::new(0));
		let counter = Arc::clone(&advanced);
		let reader = thread::spawn(move || read(pipe, &counter));
		if let Some(pipe) = child.stderr.take() {
			let counter = Arc::clone(&advanced);
			thread::spawn(move || count_frames(pipe, &counter));
		}

		let outcome = self.supervise(
			&tool,
			progress,
			|| {
				child
					.try_wait()
					.map_err(|error| Failure::new(Reason::InternalError, format!("{tool}: {error}")))
			},
			|_, _| Ok(advanced.load(Ordering::SeqCst)),
		);

		let status = match outcome {
			Ok(status) => status,
			Err(failure) => {
				if let Err(error) = child.kill().and_then(|()| child.wait().map(drop)) {
					eprintln!("cannot stop {tool}: {error}");
				}
				return Err(failure);
			}
		};
		if !status.success() {
			thread::sleep(TICK);
		}
		self.check_cancelled()?;
		let stdout = reader
			.join()
			.expect("reader thread does not panic")
			.map_err(|error| Failure::new(Reason::FilesystemError, format!("{tool}: {error}")))?;
		Ok(Output { status, stdout })
	}
}
