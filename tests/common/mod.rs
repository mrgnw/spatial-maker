use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

const DEADLINE: Duration = Duration::from_secs(60);
const TICK: Duration = Duration::from_millis(20);
const OUTPUT_LIMIT: u64 = 32 * 1024 * 1024;

pub struct TestChild {
	child: Child,
	pub stdout: File,
	stderr: File,
	deadline: Instant,
}

impl TestChild {
	pub fn spawn(command: &mut Command) -> io::Result<Self> {
		let stdout = tempfile::NamedTempFile::new()?;
		let stderr = tempfile::NamedTempFile::new()?;
		let child = command
			.process_group(0)
			.stdin(Stdio::null())
			.stdout(stdout.reopen()?)
			.stderr(stderr.reopen()?)
			.spawn()?;
		Ok(Self {
			child,
			stdout: stdout.into_file(),
			stderr: stderr.into_file(),
			deadline: Instant::now() + DEADLINE,
		})
	}

	pub fn id(&self) -> u32 {
		self.child.id()
	}

	pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
		let status = self.child.try_wait()?;
		if status.is_none() && Instant::now() >= self.deadline {
			return Err(io::Error::new(
				io::ErrorKind::TimedOut,
				format!("child {} ran past the test deadline", self.id()),
			));
		}
		Ok(status)
	}

	#[allow(dead_code)]
	pub fn read_stdout_lines(&mut self, mut line_read: impl FnMut(&str)) -> io::Result<ExitStatus> {
		let mut reader = BufReader::new(self.stdout.try_clone()?).take(OUTPUT_LIMIT);
		let mut line = String::new();
		loop {
			let status = self.try_wait()?;
			reader.read_line(&mut line)?;
			if line.ends_with('\n') {
				line_read(&line);
				line.clear();
			} else if reader.limit() == 0 {
				return Err(io::Error::other("child ran past the test output limit"));
			} else if let Some(status) = status {
				if !line.is_empty() {
					return Err(io::Error::other("child left an incomplete event"));
				}
				return Ok(status);
			} else {
				sleep(TICK);
			}
		}
	}

	pub fn wait_with_output(mut self) -> io::Result<Output> {
		let status = loop {
			if let Some(status) = self.try_wait()? {
				break status;
			}
			sleep(TICK);
		};
		let mut stdout = Vec::new();
		let mut stderr = Vec::new();
		(&mut self.stdout)
			.take(OUTPUT_LIMIT)
			.read_to_end(&mut stdout)?;
		(&mut self.stderr)
			.take(OUTPUT_LIMIT)
			.read_to_end(&mut stderr)?;
		Ok(Output {
			status,
			stdout,
			stderr,
		})
	}
}

impl Drop for TestChild {
	fn drop(&mut self) {
		if matches!(self.child.try_wait(), Ok(None)) {
			unsafe { libc::kill(-(self.id() as libc::pid_t), libc::SIGKILL) };
			let deadline = Instant::now() + Duration::from_secs(2);
			while Instant::now() < deadline && matches!(self.child.try_wait(), Ok(None)) {
				sleep(TICK);
			}
		}
	}
}

pub trait TestCommand {
	fn test_output(&mut self) -> io::Result<Output>;
}

impl TestCommand for Command {
	fn test_output(&mut self) -> io::Result<Output> {
		TestChild::spawn(self)?.wait_with_output()
	}
}
