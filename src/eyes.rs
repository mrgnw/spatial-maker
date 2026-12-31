use crate::decode::YuvFormat;
use crate::error::{SpatialError, SpatialResult};
use crate::job::{EyeOrder, Fullness, Packing};
use rayon::prelude::*;

const CUBIC_QUARTER: [i32; 4] = [-9, 111, 29, -3];

#[derive(Clone, Copy)]
pub struct EyeSplitter {
	format: YuvFormat,
	width: u32,
	height: u32,
	packing: Packing,
	fullness: Fullness,
	eye_order: EyeOrder,
}

impl EyeSplitter {
	pub fn new(
		format: YuvFormat,
		width: u32,
		height: u32,
		packing: Packing,
		fullness: Fullness,
		eye_order: EyeOrder,
	) -> SpatialResult<Self> {
		let (packed, other) = match packing {
			Packing::SideBySide => (width, height),
			Packing::TopBottom => (height, width),
		};
		if width == 0 || height == 0 || packed % 4 != 0 || other % 2 != 0 {
			return Err(SpatialError::Other(format!(
				"a {width}x{height} frame does not split into two eyes with even width and height"
			)));
		}
		Ok(Self { format, width, height, packing, fullness, eye_order })
	}

	pub fn eye_size(&self) -> (u32, u32) {
		match (self.fullness, self.packing) {
			(Fullness::Half, _) => (self.width, self.height),
			(Fullness::Full, Packing::SideBySide) => (self.width / 2, self.height),
			(Fullness::Full, Packing::TopBottom) => (self.width, self.height / 2),
		}
	}

	pub fn split(&self, frame: &[u8]) -> [Vec<u8>; 2] {
		let mut eyes = [Vec::new(), Vec::new()];
		self.split_into(frame, &mut eyes);
		eyes
	}

	pub(crate) fn split_into(&self, frame: &[u8], eyes: &mut [Vec<u8>; 2]) {
		assert_eq!(frame.len(), self.format.frame_bytes(self.width, self.height));
		let halves = match self.eye_order {
			EyeOrder::LeftFirst => [0, 1],
			EyeOrder::RightFirst => [1, 0],
		};
		let (width, height) = self.eye_size();
		let bytes = self.format.frame_bytes(width, height);
		let (luma, chroma) = frame.split_at(self.row_bytes() * self.height as usize);
		for (half, eye) in halves.into_iter().zip(eyes) {
			eye.clear();
			eye.reserve(bytes);
			self.plane(luma, 1, half, eye);
			self.plane(chroma, 2, half, eye);
			assert_eq!(eye.len(), bytes);
		}
	}

	fn plane(&self, plane: &[u8], channels: usize, half: usize, eye: &mut Vec<u8>) {
		let row = self.row_bytes();
		if matches!(self.fullness, Fullness::Full) {
			match self.packing {
				Packing::SideBySide => {
					let start = half * row / 2;
					for line in plane.chunks_exact(row) {
						eye.extend_from_slice(&line[start..start + row / 2]);
					}
				}
				Packing::TopBottom => {
					let size = plane.len() / 2;
					eye.extend_from_slice(&plane[half * size..(half + 1) * size]);
				}
			}
			return;
		}

		let lines: Vec<&[u8]> = match self.packing {
			Packing::SideBySide => {
				plane.chunks_exact(row).map(|line| &line[half * row / 2..][..row / 2]).collect()
			}
			Packing::TopBottom => {
				let count = plane.len() / row / 2;
				plane.chunks_exact(row).skip(half * count).take(count).collect()
			}
		};

		let start = eye.len();
		eye.resize(start + plane.len(), 0);
		eye[start..].par_chunks_exact_mut(row).enumerate().for_each(|(y, out)| {
			let samples = self.width as usize;
			match self.packing {
				Packing::SideBySide => {
					let count = samples / 2 / channels;
					for x in 0..samples {
						let taps = taps(x / channels, count);
						self.filter(out, x, taps.map(|tap| (lines[y], tap * channels + x % channels)));
					}
				}
				Packing::TopBottom => {
					let taps = taps(y, lines.len());
					for x in 0..samples {
						self.filter(out, x, taps.map(|tap| (lines[tap], x)));
					}
				}
			}
		});
	}

	fn row_bytes(&self) -> usize {
		match self.format {
			YuvFormat::Nv12 => self.width as usize,
			YuvFormat::P010 => self.width as usize * 2,
		}
	}

	fn filter(&self, out: &mut [u8], x: usize, taps: [(&[u8], usize); 4]) {
		let sum: i32 = taps
			.iter()
			.zip(CUBIC_QUARTER)
			.map(|(&(line, at), weight)| {
				let sample = match self.format {
					YuvFormat::Nv12 => i32::from(line[at]),
					YuvFormat::P010 => i32::from(u16::from_le_bytes([line[at * 2], line[at * 2 + 1]]) >> 6),
				};
				sample * weight
			})
			.sum();
		let value = (sum + 64) >> 7;
		match self.format {
			YuvFormat::Nv12 => out[x] = value.clamp(0, 255) as u8,
			YuvFormat::P010 => {
				let code = (value.clamp(0, 1023) as u16) << 6;
				out[x * 2..x * 2 + 2].copy_from_slice(&code.to_le_bytes());
			}
		}
	}
}

// ponytail: chroma is stretched with centred siting, so left-sited chroma moves 1/4 luma pixel in
// half side-by-side. Give the chroma plane its own horizontal weights if that shows.
fn taps(doubled: usize, count: usize) -> [usize; 4] {
	let nearest = (doubled / 2) as isize;
	let toward = if doubled % 2 == 0 { -1 } else { 1 };
	[-1, 0, 1, 2].map(|step| (nearest + step * toward).clamp(0, count as isize - 1) as usize)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn splitter(width: u32, height: u32, packing: Packing, fullness: Fullness) -> EyeSplitter {
		EyeSplitter::new(YuvFormat::Nv12, width, height, packing, fullness, EyeOrder::LeftFirst).unwrap()
	}

	#[test]
	fn full_packings_cut_both_planes() {
		let frame: Vec<u8> = (0..24).collect();
		let side = splitter(8, 2, Packing::SideBySide, Fullness::Full).split(&frame);
		assert_eq!(side[0], [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19]);
		assert_eq!(side[1], [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]);

		let top = splitter(4, 4, Packing::TopBottom, Fullness::Full).split(&frame);
		assert_eq!(top[0], [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19]);
		assert_eq!(top[1], [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23]);
	}

	#[test]
	fn reusing_eye_storage_replaces_every_sample() {
		for packing in [Packing::SideBySide, Packing::TopBottom] {
			for fullness in [Fullness::Full, Fullness::Half] {
				let splitter = splitter(8, 4, packing, fullness);
				let mut eyes = splitter.split(&[20; 48]);
				let addresses = [eyes[0].as_ptr(), eyes[1].as_ptr()];
				splitter.split_into(&[150; 48], &mut eyes);
				assert_eq!([eyes[0].as_ptr(), eyes[1].as_ptr()], addresses);
				assert!(eyes.iter().flatten().all(|&sample| sample == 150));
			}
		}
	}

	#[test]
	fn right_first_swaps_the_eyes() {
		let frame: Vec<u8> = (0..24).collect();
		let ordered = splitter(8, 2, Packing::SideBySide, Fullness::Full);
		let [left, right] = ordered.split(&frame);
		let swapped = EyeSplitter { eye_order: EyeOrder::RightFirst, ..ordered };
		assert_eq!(swapped.split(&frame), [right, left]);
	}

	#[test]
	fn half_side_by_side_stretches_each_row_and_keeps_chroma_channels_apart() {
		let luma = [10, 20, 30, 40, 200, 200, 200, 200];
		let chroma = [50, 90, 50, 90, 70, 110, 70, 110];
		let frame = [luma, luma, chroma].concat();
		let halves = splitter(8, 2, Packing::SideBySide, Fullness::Half);
		assert_eq!(halves.eye_size(), (8, 2));
		let [left, right] = halves.split(&frame);
		assert_eq!(left[..8], [9, 12, 17, 23, 28, 33, 38, 41]);
		assert_eq!(left[..8], left[8..16]);
		assert_eq!(right[..16], [200; 16]);
		assert_eq!(left[16..], [50, 90, 50, 90, 50, 90, 50, 90]);
		assert_eq!(right[16..], [70, 110, 70, 110, 70, 110, 70, 110]);
	}

	#[test]
	fn half_top_bottom_stretches_each_column() {
		let luma = [[10, 10], [20, 20], [30, 30], [40, 40], [7, 7], [7, 7], [7, 7], [7, 7]].concat();
		let chroma = [[50, 90], [50, 90], [70, 110], [70, 110]].concat();
		let [top, bottom] =
			splitter(2, 8, Packing::TopBottom, Fullness::Half).split(&[luma, chroma].concat());
		let columns: Vec<u8> = top[..16].iter().step_by(2).copied().collect();
		assert_eq!(columns, [9, 12, 17, 23, 28, 33, 38, 41]);
		assert_eq!(bottom[..16], [7; 16]);
		assert_eq!(top[16..], [50, 90, 50, 90, 50, 90, 50, 90]);
		assert_eq!(bottom[16..], [70, 110, 70, 110, 70, 110, 70, 110]);
	}

	#[test]
	fn p010_overshoot_stays_inside_10_bits() {
		let codes = |values: &[u16]| -> Vec<u8> {
			values.iter().flat_map(|value| (value << 6).to_le_bytes()).collect()
		};
		let luma = [0, 0, 1023, 1023, 0, 0, 1023, 1023];
		let frame = codes(&[&luma[..], &luma, &[512; 8]].concat());
		let halves =
			EyeSplitter::new(YuvFormat::P010, 8, 2, Packing::SideBySide, Fullness::Half, EyeOrder::LeftFirst)
				.unwrap();
		let [left, _] = halves.split(&frame);
		assert_eq!(left[..16], codes(&[0, 0, 0, 208, 815, 1023, 1023, 1023]));
		assert_eq!(left[32..], codes(&[512; 8]));
	}

	#[test]
	fn frames_that_cannot_give_even_eyes_are_rejected() {
		for (width, height, packing) in [
			(642, 360, Packing::SideBySide),
			(640, 361, Packing::SideBySide),
			(640, 362, Packing::TopBottom),
			(641, 360, Packing::TopBottom),
			(0, 360, Packing::SideBySide),
		] {
			let result = EyeSplitter::new(
				YuvFormat::Nv12,
				width,
				height,
				packing,
				Fullness::Half,
				EyeOrder::LeftFirst,
			);
			assert!(result.is_err(), "{width}x{height}");
		}
	}
}
