use super::events::{Failure, Progress, Reason};
use signal_hook::consts::{SIGCONT, SIGINT, SIGTERM};
use signal_hook::flag;
use std::io::{self, BufRead, BufReader, Read};
use std::process::{ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(20);
const LONGEST_COUNTED_TICK: Duration = Duration::from_millis(100);
const STDOUT_LIMIT: u64 = 16 * 1024 * 1024;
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

	pub fn check_cancelled(&self) -> Result<(), Failure> {
		if self.cancelled.load(Ordering::SeqCst) {
			return Err(Failure::new(Reason::Cancelled, "received SIGTERM or SIGINT"));
		}
		Ok(())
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

		let mut idle = Duration::ZERO;
		let mut ticked = Instant::now();
		let mut seen = 0;
		let outcome = loop {
			match child.try_wait() {
				Ok(Some(status)) => break Ok(status),
				Ok(None) => {}
				Err(error) => break Err(Failure::new(Reason::InternalError, format!("{tool}: {error}"))),
			}
			if let Err(cancelled) = self.check_cancelled() {
				break Err(cancelled);
			}
			thread::sleep(TICK);
			idle += ticked.elapsed().min(LONGEST_COUNTED_TICK);
			ticked = Instant::now();
			if self.resumed.swap(false, Ordering::SeqCst) {
				idle = Duration::ZERO;
			}
			let counted = advanced.load(Ordering::SeqCst);
			if counted != seen {
				seen = counted;
				idle = Duration::ZERO;
				progress.heartbeat();
			}
			if idle >= self.stall_limit {
				let seconds = self.stall_limit.as_secs();
				break Err(Failure::new(
					Reason::Stalled,
					format!("{tool} made no progress for {seconds} s"),
				));
			}
		};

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
