mod events;
mod preflight;
mod process;
mod spec;
mod verify;

use events::{emit, Event, Failure, Phase, Progress, Reason};
use process::Watch;
use spec::Job;
pub use spec::{EyeOrder, Fullness, Packing};
use std::convert::Infallible;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
pub use verify::run as verify;

pub const CONTRACT: u32 = 1;

pub fn contract_line() -> String {
	format!(
		r#"{{"contract":{CONTRACT},"version":"{}"}}"#,
		env!("CARGO_PKG_VERSION")
	)
}

pub fn run(job_path: &Path) -> i32 {
	let failure = match catch_unwind(AssertUnwindSafe(|| execute(job_path))) {
		Ok(Ok(never)) => match never {},
		Ok(Err(failure)) => failure,
		Err(_) => Failure::new(Reason::InternalError, "spatial-maker panicked, see stderr"),
	};
	emit(&Event::failure(Phase::Preflight, failure));
	1
}

fn execute(job_path: &Path) -> Result<Infallible, Failure> {
	let mut watch = Watch::install()?;
	let outcome = attempt(job_path, &mut watch);
	watch.check_cancelled()?;
	outcome
}

fn attempt(job_path: &Path, watch: &mut Watch) -> Result<Infallible, Failure> {
	let mut progress = Progress::start(Phase::Preflight);
	let job = Job::load(job_path)?;
	watch.set_stall_seconds(job.stall_seconds);
	preflight::check(&job, watch, &mut progress)?;
	Err(Failure::new(
		Reason::UnsupportedMode,
		"existing_stereo encoding is not implemented in this build",
	))
}
