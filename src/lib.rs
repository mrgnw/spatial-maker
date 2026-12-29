pub mod decode;
pub mod depth;
pub mod depth_filter;
pub mod depth_refine;
pub mod error;
#[cfg(all(target_os = "macos", feature = "coreml"))]
pub mod eyes;
pub mod image_loader;
#[cfg(all(target_os = "macos", feature = "coreml"))]
pub mod job;
pub mod model;
#[cfg(all(target_os = "macos", feature = "coreml"))]
mod mov_end;
pub mod output;
pub mod fov;
mod stall;
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod test_process;
pub mod stereo;
pub mod video;

#[cfg(feature = "cli")]
pub mod tui;

#[cfg(all(target_os = "macos", feature = "coreml"))]
pub mod depth_coreml;

#[cfg(all(target_os = "macos", feature = "coreml"))]
pub mod spatial_video;

#[cfg(all(target_os = "macos", feature = "coreml"))]
pub mod spatial_photo;

pub use depth_filter::DepthProcessor;
pub use error::{SpatialError, SpatialResult};
pub use image_loader::load_image;
pub use model::{find_model, get_checkpoint_dir, model_exists};
pub use output::{
	comfort_disparity_adjustment, create_sbs_image, save_stereo_image, spatial_photo_path,
	DepthFormat, ImageEncoding, SpatialPhotoConfig, DEFAULT_HEIC_QUALITY, OutputFormat, OutputOptions, OutputType,
	depth_formats, load_depth_map, needs_depth, needs_stereo, parse_output_types, save_depth_map, stereo_types,
};
pub use stereo::{generate_stereo_pair, generate_stereo_pair_with_progress};
pub use video::{get_video_metadata, process_video, ProgressCallback, VideoMetadata, VideoProgress};

#[cfg(all(target_os = "macos", feature = "coreml"))]
pub use depth_coreml::CoreMLDepthEstimator;

#[cfg(feature = "onnx")]
pub use depth::OnnxDepthEstimator;

use std::path::Path;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum NormalizeMode {
	PerFrame,
	RunningEMA,
	Global,
}

impl Default for NormalizeMode {
	fn default() -> Self {
		Self::RunningEMA
	}
}

impl std::fmt::Display for NormalizeMode {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::PerFrame => write!(f, "per-frame"),
			Self::RunningEMA => write!(f, "running"),
			Self::Global => write!(f, "global"),
		}
	}
}

impl std::str::FromStr for NormalizeMode {
	type Err = String;
	fn from_str(s: &str) -> Result<Self, Self::Err> {
		match s.to_lowercase().as_str() {
			"per-frame" | "perframe" | "frame" => Ok(Self::PerFrame),
			"running" | "ema" | "running-ema" => Ok(Self::RunningEMA),
			"global" | "two-pass" | "twopass" => Ok(Self::Global),
			_ => Err(format!("Unknown normalize mode: '{}'. Use: per-frame, running, global", s)),
		}
	}
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SpatialConfig {
	pub encoder_size: String,
	pub max_disparity: Option<u32>,
	pub target_depth_size: u32,
	pub temporal_alpha: f32,
	pub bilateral_sigma_space: f32,
	pub bilateral_sigma_color: f32,
	pub depth_blur_sigma: f32,
	pub normalize_mode: NormalizeMode,
}

pub const DEFAULT_DISPARITY_FRACTION: f32 = 0.012;

impl SpatialConfig {
	pub fn max_disparity_px(&self, width: u32) -> u32 {
		self.max_disparity.unwrap_or_else(|| (width as f32 * DEFAULT_DISPARITY_FRACTION).round() as u32)
	}
}

pub type StereoOutputFormat = OutputFormat;

impl Default for SpatialConfig {
	fn default() -> Self {
		Self {
			encoder_size: "s".to_string(),
			max_disparity: None,
			target_depth_size: 518,
			temporal_alpha: 0.7,
			bilateral_sigma_space: 5.0,
			bilateral_sigma_color: 0.1,
			depth_blur_sigma: 1.5,
			normalize_mode: NormalizeMode::RunningEMA,
		}
	}
}

pub struct ProcessPhotoOutput {
	pub depth_paths: Vec<std::path::PathBuf>,
	pub stereo_paths: Vec<std::path::PathBuf>,
}

pub async fn process_photo(
	input_path: &Path,
	output_base_path: &Path,
	config: SpatialConfig,
	output_types: &[OutputType],
	output_options: OutputOptions,
	force: bool,
) -> SpatialResult<ProcessPhotoOutput> {
	let do_depth = needs_depth(output_types);
	let do_stereo = needs_stereo(output_types);

	let parent = output_base_path.parent().unwrap_or_else(|| Path::new("."));
	let stem = output_base_path.file_stem().and_then(|s| s.to_str()).unwrap_or("output");

	let depth_paths: Vec<(std::path::PathBuf, DepthFormat)> = if do_depth {
		depth_formats(output_types)
			.into_iter()
			.map(|fmt| {
				let filename = format!("{}-depth{}.{}", stem, fmt.suffix(), fmt.extension());
				(parent.join(&filename), fmt)
			})
			.collect()
	} else {
		Vec::new()
	};

	let all_depth_exist = !depth_paths.is_empty() && depth_paths.iter().all(|(p, _)| p.exists());
	let skip_estimation = all_depth_exist && !force;

	let mut result = ProcessPhotoOutput {
		depth_paths: Vec::new(),
		stereo_paths: Vec::new(),
	};

	let depth_map = if skip_estimation {
		for (p, _) in &depth_paths {
			result.depth_paths.push(p.clone());
		}

		if do_stereo {
			let best = depth_paths.iter()
				.find(|(_, fmt)| matches!(fmt, DepthFormat::Png16))
				.or_else(|| depth_paths.iter().find(|(_, fmt)| matches!(fmt, DepthFormat::Png)))
				.or_else(|| depth_paths.first())
				.map(|(p, _)| p);
			match best {
				Some(p) => Some(output::load_depth_map(p)?),
				None => None,
			}
		} else {
			None
		}
	} else {
		let input_image = load_image(input_path).await?;

		model::ensure_model_exists::<fn(u64, u64)>(&config.encoder_size, None).await?;

		#[cfg(all(target_os = "macos", feature = "coreml"))]
		let dm = {
			let model_path = model::find_model(&config.encoder_size)?;
			let model_str = model_path.to_str().ok_or_else(|| {
				SpatialError::ModelError("Invalid model path encoding".to_string())
			})?;
			let meta = model::ModelMetadata::coreml(&config.encoder_size)?;
			let estimator = CoreMLDepthEstimator::new(model_str, meta.input_size, meta.inverted_depth)?;
			estimator.estimate(&input_image)?
		};

		#[cfg(not(all(target_os = "macos", feature = "coreml")))]
		let dm = {
			#[cfg(feature = "onnx")]
			{
				let model_path = model::find_model(&config.encoder_size)?;
				let estimator = OnnxDepthEstimator::new(model_path.to_str().unwrap())?;
				estimator.estimate(&input_image)?
			}
			#[cfg(not(feature = "onnx"))]
			{
				return Err(SpatialError::ConfigError(
					"No depth backend enabled. Enable 'coreml' (macOS) or 'onnx' feature.".to_string(),
				));
			}
		};

		if do_depth {
			for (depth_path, fmt) in &depth_paths {
				save_depth_map(&dm, depth_path, *fmt)?;
				result.depth_paths.push(depth_path.clone());
			}
		}

		Some(dm)
	};

	if do_stereo {
		let dm = depth_map.as_ref().ok_or_else(|| {
			SpatialError::ConfigError("Depth map required for stereo but not available".to_string())
		})?;
		let input_image = load_image(input_path).await?;
		let max_disparity = config.max_disparity_px(input_image.width());
		let (left, right) = generate_stereo_pair(&input_image, dm, max_disparity, stereo::EdgeRefinement::for_photo())?;
		let src_ext = input_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
		let stereo_ext = match src_ext.as_str() {
			"heic" | "heif" | "avif" | "jxl" => "jpg",
			"" => "jpg",
			other => other,
		};
		let stereo_path = parent.join(format!("{}-spatial.{}", stem, stereo_ext));
		let mut output_options = output_options;
		if let Some(photo) = output_options.spatial_photo.as_mut() {
			photo.horizontal_fov_degrees = fov::horizontal_fov_for_photo(input_path, input_image.width(), input_image.height());
			photo.disparity_adjustment = comfort_disparity_adjustment(max_disparity, input_image.width());
		}
		let spatial_photo = output_options.spatial_photo.clone();
		save_stereo_image(&left, &right, &stereo_path, output_options)?;
		if spatial_photo.as_ref().map_or(true, |c| c.keep_layout_image) {
			result.stereo_paths.push(stereo_path.clone());
		}
		if spatial_photo.is_some() {
			result.stereo_paths.push(spatial_photo_path(&stereo_path));
		}
	}

	Ok(result)
}

pub async fn process_video_sbs(
	input_path: &Path,
	output_path: &Path,
	config: SpatialConfig,
	progress_cb: Option<ProgressCallback>,
	force: bool,
) -> SpatialResult<()> {
	video::process_video(input_path, output_path, config, &[OutputType::Spatial], progress_cb, force).await
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn default_disparity_scales_with_width() {
		let config = SpatialConfig::default();
		assert_eq!(config.max_disparity_px(2500), 30);
		assert_eq!(config.max_disparity_px(1280), 15);
		assert_eq!(config.max_disparity_px(4032), 48);
	}

	#[test]
	fn explicit_disparity_overrides_width() {
		let config = SpatialConfig { max_disparity: Some(40), ..SpatialConfig::default() };
		assert_eq!(config.max_disparity_px(1280), 40);
		assert_eq!(config.max_disparity_px(4032), 40);
	}
}
