use crate::decode::{FrameTime, SourceTiming};
use crate::error::{SpatialError, SpatialResult};
use crate::mov_end;
use crate::fov::DEFAULT_HORIZONTAL_FOV_DEGREES;
use image::DynamicImage;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};

extern "C" {
    fn spatial_writer_create(
        output_path: *const c_char,
        audio_source_path: *const c_char,
        width: i32,
        height: i32,
        pixel_format: i32,
        projection: i32,
        color_primaries: i32,
        color_transfer: i32,
        color_matrix: i32,
        color_full_range: bool,
        bit_rate: i64,
        baseline_micrometers: u32,
        horizontal_fov_millidegrees: u32,
        disparity_adjustment: i32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> *mut c_void;
    fn spatial_writer_append(
        writer: *mut c_void,
        left: *const u8,
        right: *const u8,
        time_value: i64,
        time_scale: i32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn spatial_writer_start_no_later_than(writer: *mut c_void, ticks: i64);
    fn spatial_writer_cancel(writer: *mut c_void);
    fn spatial_writer_finish(
        writer: *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
}

const ERROR_CAPACITY: usize = 512;

fn writer_cause(cause: &[c_char]) -> String {
	let text = unsafe { CStr::from_ptr(cause.as_ptr()) }.to_string_lossy();
	if text.is_empty() {
		return "no cause reported".to_string();
	}
	text.into_owned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb8 = 0,
    Nv12 = 1,
    P010 = 2,
}

impl PixelFormat {
    pub fn frame_bytes(self, width: u32, height: u32) -> usize {
        let pixels = width as usize * height as usize;
        match self {
            Self::Rgb8 | Self::P010 => pixels * 3,
            Self::Nv12 => pixels * 3 / 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Rectilinear = 0,
    HalfEquirectangular = 1,
    Equirectangular = 2,
    Fisheye = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTags {
    primaries: u8,
    transfer: u8,
    matrix: u8,
    full_range: bool,
}

impl ColorTags {
    pub const BT709: Self = Self {
        primaries: 1,
        transfer: 1,
        matrix: 1,
        full_range: false,
    };

    pub fn from_ffprobe_stream(stream: &serde_json::Value) -> SpatialResult<Self> {
        let tag = |key: &str| stream[key].as_str().unwrap_or("unknown");
        let unsupported =
            |key: &str| SpatialError::Other(format!("MV-HEVC cannot store {key} {}", tag(key)));
        let primaries = match tag("color_primaries") {
            "bt709" | "unknown" => 1,
            "bt470bg" => 5,
            "smpte170m" => 6,
            "bt2020" => 9,
            "smpte431" => 11,
            "smpte432" => 12,
            _ => return Err(unsupported("color_primaries")),
        };
        let transfer = match tag("color_transfer") {
            "bt709" | "smpte170m" | "bt2020-10" | "bt2020-12" | "unknown" => 1,
            "smpte240m" => 7,
            "linear" => 8,
            "iec61966-2-1" => 13,
            "smpte2084" => 16,
            "smpte428" => 17,
            "arib-std-b67" => 18,
            _ => return Err(unsupported("color_transfer")),
        };
        let matrix = match tag("color_space") {
            "bt709" | "unknown" => 1,
            "bt470bg" | "smpte170m" => 6,
            "smpte240m" => 7,
            "bt2020nc" => 9,
            _ => return Err(unsupported("color_space")),
        };
        let full_range = match tag("color_range") {
            "pc" => true,
            "tv" | "unknown" => false,
            _ => return Err(unsupported("color_range")),
        };
        Ok(Self {
            primaries,
            transfer,
            matrix,
            full_range,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VideoFormat {
    pub width: u32,
    pub height: u32,
    pub pixel_format: PixelFormat,
    pub projection: Projection,
    pub color: ColorTags,
    pub bit_rate: Option<u64>,
}

pub struct SpatialMetadata {
    pub baseline_mm: f64,
    pub horizontal_fov_degrees: Option<f64>,
    pub disparity_adjustment: f64,
}

impl Default for SpatialMetadata {
    fn default() -> Self {
        Self {
            baseline_mm: 65.0,
            horizontal_fov_degrees: Some(DEFAULT_HORIZONTAL_FOV_DEGREES),
            disparity_adjustment: 0.0,
        }
    }
}

pub struct SpatialVideoWriter {
    writer: *mut c_void,
    format: VideoFormat,
    output: PathBuf,
    times: Option<(FrameTime, FrameTime)>,
}

impl SpatialVideoWriter {
    pub fn new(
        output_path: &Path,
        audio_source: Option<&Path>,
        format: &VideoFormat,
        metadata: &SpatialMetadata,
    ) -> SpatialResult<Self> {
        assert!(format.width > 0 && format.height > 0);
        let odd_size = format.width % 2 != 0 || format.height % 2 != 0;
        if format.pixel_format != PixelFormat::Rgb8 && odd_size {
            return Err(SpatialError::Other(format!(
                "4:2:0 video needs an even eye size, got {}x{}",
                format.width, format.height
            )));
        }
        if format.pixel_format == PixelFormat::Rgb8
            && (format.color.full_range || format.color.matrix != ColorTags::BT709.matrix)
        {
            return Err(SpatialError::Other(
                "RGB frames are always written as video range with the BT.709 matrix".to_string(),
            ));
        }
        match metadata.horizontal_fov_degrees {
            Some(degrees) if !(degrees > 0.0 && degrees <= 360.0) => {
                return Err(SpatialError::Other(format!(
                    "Horizontal field of view must be above 0 and at most 360 degrees, got {degrees}"
                )));
            }
            _ => {}
        }
        assert!((-1.0..=1.0).contains(&metadata.disparity_adjustment));
        let bit_rate = i64::try_from(format.bit_rate.unwrap_or(0))
            .map_err(|_| SpatialError::Other("the bit rate is too large".to_string()))?;
        let output = path_to_cstring(output_path)?;
        let audio = audio_source.map(path_to_cstring).transpose()?;
        let mut cause = [0 as c_char; ERROR_CAPACITY];
        let writer = unsafe {
            spatial_writer_create(
                output.as_ptr(),
                audio.as_ref().map_or(std::ptr::null(), |a| a.as_ptr()),
                format.width as i32,
                format.height as i32,
                format.pixel_format as i32,
                format.projection as i32,
                format.color.primaries as i32,
                format.color.transfer as i32,
                format.color.matrix as i32,
                format.color.full_range,
                bit_rate,
                (metadata.baseline_mm * 1000.0).round() as u32,
                metadata
                    .horizontal_fov_degrees
                    .map_or(0, |degrees| (degrees * 1000.0).round() as u32),
                (metadata.disparity_adjustment * 10000.0).round() as i32,
                cause.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if writer.is_null() {
            return Err(SpatialError::Other(format!(
                "Failed to start MV-HEVC writer for {}: {}",
                output_path.display(),
                writer_cause(&cause)
            )));
        }
        Ok(Self {
            writer,
            format: *format,
            output: output_path.to_path_buf(),
            times: None,
        })
    }

    pub fn append(
        &mut self,
        left: &DynamicImage,
        right: &DynamicImage,
        time: FrameTime,
    ) -> SpatialResult<()> {
        assert_eq!(self.format.pixel_format, PixelFormat::Rgb8);
        let left = left.to_rgb8();
        let right = right.to_rgb8();
        assert_eq!(left.dimensions(), (self.format.width, self.format.height));
        assert_eq!(right.dimensions(), (self.format.width, self.format.height));
        self.append_raw(&left, &right, time)
    }

    pub fn append_raw(&mut self, left: &[u8], right: &[u8], time: FrameTime) -> SpatialResult<()> {
        let VideoFormat {
            width,
            height,
            pixel_format,
            ..
        } = self.format;
        assert_eq!(left.len(), pixel_format.frame_bytes(width, height));
        assert_eq!(right.len(), pixel_format.frame_bytes(width, height));
        let (Some(time_value), Ok(time_scale @ 1..)) = (
            time.pts.checked_mul(i64::from(time.timebase_num)),
            i32::try_from(time.timebase_den),
        ) else {
            return Err(SpatialError::Other(format!("unusable frame time {time:?}")));
        };
        let mut cause = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            spatial_writer_append(
                self.writer,
                left.as_ptr(),
                right.as_ptr(),
                time_value,
                time_scale,
                cause.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if status != 0 {
            return Err(SpatialError::Other(format!(
                "MV-HEVC frame append failed: {}",
                writer_cause(&cause)
            )));
        }
        let first = self.times.map_or(time, |(first, _)| first);
        self.times = Some((first, time));
        Ok(())
    }

    pub fn start_no_later_than(&mut self, seconds: f64) {
        assert!(self.times.is_none(), "the video has started");
        let ticks = (seconds * f64::from(mov_end::TIMESCALE)).round() as i64;
        unsafe { spatial_writer_start_no_later_than(self.writer, ticks) }
    }

    pub fn finish_with(mut self, timing: &SourceTiming) -> SpatialResult<()> {
        let Some((first, last)) = self.times else {
            return self.finish();
        };
        let end = timing.end;
        if end.seconds() <= last.seconds() {
            return Err(SpatialError::Other(format!("end {end:?} is not after the last frame {last:?}")));
        }
        let seconds = end.seconds() - first.seconds();
        let length = (seconds * f64::from(mov_end::TIMESCALE)).round() as u64;
        let scale = i128::from(mov_end::TIMESCALE) * i128::from(end.timebase_num);
        let den = i128::from(end.timebase_den);
        let rescaled = |ticks: i128| (ticks * scale + den / 2) / den;
        let durations: Vec<i64> = timing
            .durations
            .iter()
            .scan(0, |total, &ticks| {
                let from = rescaled(*total);
                *total += i128::from(ticks);
                Some((rescaled(*total) - from) as i64)
            })
            .collect();
        let output = std::mem::take(&mut self.output);
        self.finish()?;
        mov_end::set_video_timing(&output, &durations, length)
            .map_err(|e| SpatialError::Other(format!("cannot set the video timing: {e}")))
    }

    pub fn finish(mut self) -> SpatialResult<()> {
        let writer = self.writer;
        drop(std::mem::take(&mut self.output));
        std::mem::forget(self);
        let mut cause = [0 as c_char; ERROR_CAPACITY];
        let status =
            unsafe { spatial_writer_finish(writer, cause.as_mut_ptr(), ERROR_CAPACITY) };
        if status != 0 {
            return Err(SpatialError::Other(format!(
                "MV-HEVC finish failed: {}",
                writer_cause(&cause)
            )));
        }
        Ok(())
    }
}

impl Drop for SpatialVideoWriter {
    fn drop(&mut self) {
        unsafe { spatial_writer_cancel(self.writer) };
    }
}

unsafe impl Send for SpatialVideoWriter {}

pub(crate) fn path_to_cstring(path: &Path) -> SpatialResult<CString> {
    let s = path
        .to_str()
        .ok_or_else(|| SpatialError::Other(format!("Invalid path encoding: {}", path.display())))?;
    CString::new(s).map_err(|e| SpatialError::Other(format!("Invalid path: {}", e)))
}
