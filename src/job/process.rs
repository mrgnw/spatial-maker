use super::events::{Failure, Progress, Reason};
use crate::stall::{StallClock, TICK};
use signal_hook::consts::{SIGCONT, SIGINT, SIGTERM};
use signal_hook::flag;
use std::cell::Cell;
use std::io;
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{ChildStderr, ChildStdout, Command};
use tokio::runtime::{Builder, Runtime};

const STDOUT_LIMIT: u64 = 16 * 1024 * 1024;
const LINE_LIMIT: u64 = 4096;

#[derive(Clone)]
pub struct Watch {
	runtime: Arc<Runtime>,
	cancelled: Arc<AtomicBool>,
	resumed: Arc<AtomicBool>,
	stall_limit: Duration,
}

pub struct Output<T> {
	pub status: ExitStatus,
	pub stdout: T,
}

pub async fn collect(pipe: ChildStdout, _: &Cell<u64>) -> io::Result<Vec<u8>> {
	let mut bytes = Vec::new();
	pipe.take(STDOUT_LIMIT).read_to_end(&mut bytes).await?;
	Ok(bytes)
}

async fn count_frames(pipe: ChildStderr, advanced: &Cell<u64>) -> io::Result<()> {
	let mut reader = BufReader::new(pipe);
	let mut bytes = Vec::new();
	loop {
		bytes.clear();
		if (&mut reader)
			.take(LINE_LIMIT)
			.read_until(b'\n', &mut bytes)
			.await? == 0
		{
			return Ok(());
		}
		let line = String::from_utf8_lossy(&bytes);
		if line.contains("Parsed_showinfo") && line.contains(" n:") {
			advanced.set(advanced.get() + 1);
		} else if !line.contains("[info]") {
			eprintln!("{}", line.trim_end());
		}
	}
}

impl Watch {
	pub fn install() -> Result<Self, Failure> {
		let runtime = Builder::new_current_thread()
			.enable_all()
			.build()
			.map_err(|error| {
				Failure::new(Reason::InternalError, format!("process runtime: {error}"))
			})?;
		let watch = Self {
			runtime: Arc::new(runtime),
			cancelled: Arc::default(),
			resumed: Arc::default(),
			stall_limit: Duration::from_secs(60),
		};
		let signals = [
			(SIGTERM, &watch.cancelled),
			(SIGINT, &watch.cancelled),
			(SIGCONT, &watch.resumed),
		];
		for (signal, raised) in signals {
			flag::register(signal, Arc::clone(raised)).map_err(|error| {
				Failure::new(Reason::InternalError, format!("signal handler: {error}"))
			})?;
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
			return Err(Failure::new(
				Reason::Cancelled,
				"received SIGTERM or SIGINT",
			));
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

	pub fn output<T>(
		&self,
		command: &mut Command,
		progress: &mut Progress,
		read: impl AsyncFnOnce(ChildStdout, &Cell<u64>) -> io::Result<T>,
	) -> Result<Output<T>, Failure> {
		self.runtime.block_on(async {
			self.check_cancelled()?;
			let tool = command
				.as_std()
				.get_program()
				.to_string_lossy()
				.into_owned();
			let mut child = command
				.stdin(Stdio::null())
				.stdout(Stdio::piped())
				.stderr(Stdio::piped())
				.kill_on_drop(true)
				.spawn()
				.map_err(|error| {
					Failure::new(Reason::ToolUnavailable, format!("{tool}: {error}"))
				})?;
			let stdout = child.stdout.take().expect("stdout is piped");
			let stderr = child.stderr.take().expect("stderr is piped");
			let advanced = Cell::new(0);
			let exited = Cell::new(false);
			let wait = async {
				let status = child.wait().await?;
				exited.set(true);
				Ok(status)
			};
			let mut work = std::pin::pin!(async {
				tokio::try_join!(
					wait,
					read(stdout, &advanced),
					count_frames(stderr, &advanced)
				)
			});

			let mut clock = StallClock::start();
			let mut seen = 0;
			let mut draining = false;
			loop {
				let result = tokio::time::timeout(TICK, &mut work).await;
				self.check_cancelled()?;
				if let Ok(result) = result {
					let (status, stdout, ()) = result.map_err(|error| {
						Failure::new(Reason::FilesystemError, format!("{tool}: {error}"))
					})?;
					return Ok(Output { status, stdout });
				}
				clock.tick(&self.resumed);
				if !draining && exited.get() {
					draining = true;
					clock.restart();
				} else if !draining && advanced.get() != seen {
					seen = advanced.get();
					clock.restart();
					progress.heartbeat();
				}
				if clock.idle() >= self.stall_limit {
					let seconds = self.stall_limit.as_secs();
					return Err(Failure::new(
						Reason::Stalled,
						format!("{tool} made no progress for {seconds} s"),
					));
				}
			}
		})
	}
}
