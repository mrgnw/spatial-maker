use super::events::{Failure, Progress, Reason};
use signal_hook::consts::{SIGCONT, SIGINT, SIGTERM};
use signal_hook::flag;
use std::io::Read;
use std::mem::MaybeUninit;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(20);
const LONGEST_COUNTED_TICK: Duration = Duration::from_millis(100);
const STDOUT_LIMIT: u64 = 16 * 1024 * 1024;
const WORK_WINDOW: Duration = Duration::from_millis(500);
const CPU_ADVANCE_MACH_TICKS: u64 = 24_000;

#[derive(Default)]
struct Work {
	cpu: u64,
	read: u64,
}

fn work_done(pid: u32) -> Option<Work> {
	let mut usage = MaybeUninit::<libc::rusage_info_v4>::zeroed();
	let pid = libc::c_int::try_from(pid).expect("a process id fits a c_int");
	let code = unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, usage.as_mut_ptr().cast()) };
	(code == 0).then(|| {
		let usage = unsafe { usage.assume_init() };
		Work {
			cpu: usage.ri_user_time + usage.ri_system_time,
			read: usage.ri_diskio_bytesread,
		}
	})
}

pub struct Watch {
	cancelled: Arc<AtomicBool>,
	resumed: Arc<AtomicBool>,
	stall_limit: Duration,
}

pub struct Output {
	pub status: ExitStatus,
	pub stdout: Vec<u8>,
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

	pub fn output(&self, command: &mut Command, progress: &mut Progress) -> Result<Output, Failure> {
		self.check_cancelled()?;
		let tool = command.get_program().to_string_lossy().into_owned();
		let mut child = command
			.stdin(Stdio::null())
			.stdout(Stdio::piped())
			.spawn()
			.map_err(|error| Failure::new(Reason::ToolUnavailable, format!("{tool}: {error}")))?;
		let pipe = child.stdout.take().expect("stdout is piped");
		let reader = thread::spawn(move || {
			let mut bytes = Vec::new();
			pipe.take(STDOUT_LIMIT).read_to_end(&mut bytes).map(|_| bytes)
		});

		let mut idle = Duration::ZERO;
		let mut ticked = Instant::now();
		let mut window = Duration::ZERO;
		let mut seen = Work::default();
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
			let tick = ticked.elapsed().min(LONGEST_COUNTED_TICK);
			idle += tick;
			window += tick;
			ticked = Instant::now();
			if self.resumed.swap(false, Ordering::SeqCst) {
				idle = Duration::ZERO;
			}
			if window >= WORK_WINDOW {
				window = Duration::ZERO;
				if let Some(work) = work_done(child.id()) {
					if work.read > seen.read || work.cpu >= seen.cpu + CPU_ADVANCE_MACH_TICKS {
						idle = Duration::ZERO;
						progress.heartbeat();
					}
					seen = work;
				}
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
