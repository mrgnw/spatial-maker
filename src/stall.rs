use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const TICK: Duration = Duration::from_millis(20);
const LONGEST_COUNTED_TICK: Duration = Duration::from_millis(100);

pub struct StallClock {
	idle: Duration,
	ticked: Instant,
}

impl StallClock {
	pub fn start() -> Self {
		Self { idle: Duration::ZERO, ticked: Instant::now() }
	}

	pub fn restart(&mut self) {
		self.idle = Duration::ZERO;
	}

	pub fn tick(&mut self, resumed: &AtomicBool) -> Duration {
		let counted = self.ticked.elapsed().min(LONGEST_COUNTED_TICK);
		self.idle += counted;
		self.ticked = Instant::now();
		if resumed.swap(false, Ordering::SeqCst) {
			self.restart();
		}
		counted
	}

	pub fn idle(&self) -> Duration {
		self.idle
	}
}
