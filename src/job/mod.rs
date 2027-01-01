mod audio;
mod compare;
mod encode;
mod events;
mod preflight;
mod process;
mod scratch;
mod spec;
mod verify;

pub use compare::SourceComparison;
use events::{emit, Event, Failure, Phase, Progress, Reason};
use process::Watch;
use scratch::Scratch;
use spec::Job;
pub use spec::{EyeOrder, Fullness, Packing};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
pub use verify::{run as verify, run_with_source as verify_with_source};

pub const CONTRACT: u32 = 1;

pub fn contract_line() -> String {
	format!(
		r#"{{"contract":{CONTRACT},"version":"{}"}}"#,
		env!("CARGO_PKG_VERSION")
	)
}

pub fn run(job_path: &Path) -> i32 {
	let mut phase = Phase::Preflight;
	let outcome = catch_unwind(AssertUnwindSafe(|| execute(job_path, &mut phase))).unwrap_or_else(|_| {
		Err(Failure::new(
			Reason::InternalError,
			"spatial-maker panicked, see stderr",
		))
	});
	match outcome {
		Ok(success) => {
			emit(&success);
			0
		}
		Err(failure) => {
			emit(&Event::failure(phase, failure));
			1
		}
	}
}

fn execute(job_path: &Path, phase: &mut Phase) -> Result<Event, Failure> {
	let mut watch = Watch::install()?;
	attempt(job_path, &mut watch, phase).map_err(|failure| watch.check_cancelled().err().unwrap_or(failure))
}

fn attempt(job_path: &Path, watch: &mut Watch, phase: &mut Phase) -> Result<Event, Failure> {
	let mut progress = Progress::start(Phase::Preflight);
	let job = Job::load(job_path)?;
	watch.set_stall_seconds(job.stall_seconds);
	let source = preflight::check(&job, watch, &mut progress)?;
	progress.finish();

	*phase = Phase::Encode;
	let scratch = Scratch::new(&job.work_dir);
	let audio_start = audio::earliest_start(&source.audio).into_iter().chain(source.extra.start()).reduce(f64::min);
	let encoded = encode::run(&job, source.color, source.duration, audio_start, &scratch, watch)?;

	if !source.audio.is_empty() || !source.extra.is_empty() {
		*phase = Phase::Mux;
		audio::mux(&job, &source.audio, &source.extra, encoded.start.min(audio_start.unwrap_or(encoded.start)), &scratch, watch)?;
	}

	*phase = Phase::Verify;
	let duration = verify::check_encoded(&job, &source, &encoded, scratch.video(), watch)?;
	watch.check_cancelled()?;
	scratch.publish(&job.output)?;
	Ok(Event::Success {
		ok: true,
		output: job.output,
		eye_width: encoded.eye_width,
		eye_height: encoded.eye_height,
		frames: encoded.frames,
		duration,
	})
}
