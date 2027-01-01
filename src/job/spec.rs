use super::events::{Failure, Reason};
use super::CONTRACT;
use serde_json::{Map, Value};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

const JOB_LIMIT: u64 = 65536;

#[derive(Clone, Copy, clap::ValueEnum)]
#[value(rename_all = "snake_case")]
pub enum Packing {
	SideBySide,
	TopBottom,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum Fullness {
	Full,
	Half,
}

#[derive(Clone, Copy, clap::ValueEnum)]
#[value(rename_all = "snake_case")]
pub enum EyeOrder {
	LeftFirst,
	RightFirst,
}

#[derive(Clone, Copy)]
pub enum Projection {
	Rectilinear,
	HalfEquirect,
	Equirect,
	Fisheye,
}

impl Projection {
	const ALL: [Self; 4] = [Self::Rectilinear, Self::HalfEquirect, Self::Equirect, Self::Fisheye];

	pub fn name(self) -> &'static str {
		match self {
			Self::Rectilinear => "rectilinear",
			Self::HalfEquirect => "half_equirect",
			Self::Equirect => "equirect",
			Self::Fisheye => "fisheye",
		}
	}
}

#[derive(Clone)]
pub struct Job {
	pub source: PathBuf,
	pub source_check: bool,
	pub output: PathBuf,
	pub work_dir: PathBuf,
	pub packing: Packing,
	pub fullness: Fullness,
	pub eye_order: EyeOrder,
	pub projection: Projection,
	pub hfov: Option<f64>,
	pub bit_rate: Option<u64>,
	pub max_bit_rate: Option<u64>,
	pub stall_seconds: u64,
	pub max_output_bytes: u64,
}

fn bad_job(detail: impl Into<String>) -> Failure {
	Failure::new(Reason::BadJob, detail)
}

impl Job {
	pub fn load(path: &Path) -> Result<Self, Failure> {
		Self::parse(&read(path)?)
	}

	fn parse(bytes: &[u8]) -> Result<Self, Failure> {
		let value: Value =
			serde_json::from_slice(bytes).map_err(|error| bad_job(format!("job file: {error}")))?;
		let Value::Object(map) = &value else {
			return Err(bad_job("job file: not a JSON object"));
		};
		check_contract(map.get("contract"))?;
		match map.get("mode").and_then(Value::as_str) {
			Some("existing_stereo") => {}
			Some("from_mono") => {
				return Err(Failure::new(Reason::UnsupportedMode, "from_mono is reserved"));
			}
			_ => return Err(bad_job("mode: expected existing_stereo or from_mono")),
		}

		let keys = [
			"contract",
			"mode",
			"source",
			"output",
			"work_dir",
			"stereo",
			"projection",
			"tracks",
			"video",
			"limits",
		];
		let job = Object::with_optional("", value, &keys, &["source_check"])?;
		let stereo = job.object("stereo", &["packing", "fullness", "eye_order"])?;
		let projection = job.object("projection", &["kind", "hfov"])?;
		let tracks = job.object("tracks", &["audio", "subtitles"])?;
		let video = job.object("video", &["bit_rate", "max_bit_rate"])?;
		let limits = job.object("limits", &["stall_seconds", "max_output_bytes"])?;
		tracks.choice("audio", &[("copy", ())])?;
		tracks.choice("subtitles", &[("copy", ())])?;

		let bit_rate = video.optional_integer("bit_rate")?;
		let max_bit_rate = video.optional_integer("max_bit_rate")?;
		if matches!((bit_rate, max_bit_rate), (Some(target), Some(max)) if max < target) {
			return Err(bad_job("video.max_bit_rate: below video.bit_rate"));
		}

		let packings = [
			("side_by_side", Packing::SideBySide),
			("top_bottom", Packing::TopBottom),
		];
		let fullnesses = [("full", Fullness::Full), ("half", Fullness::Half)];
		let eye_orders = [
			("left_first", EyeOrder::LeftFirst),
			("right_first", EyeOrder::RightFirst),
		];
		let projections = Projection::ALL.map(|kind| (kind.name(), kind));
		Ok(Self {
			source: job.path("source")?,
			source_check: job.boolean_or_false("source_check")?,
			output: job.path("output")?,
			work_dir: job.path("work_dir")?,
			packing: stereo.choice("packing", &packings)?,
			fullness: stereo.choice("fullness", &fullnesses)?,
			eye_order: stereo.choice("eye_order", &eye_orders)?,
			projection: projection.choice("kind", &projections)?,
			hfov: projection.hfov()?,
			bit_rate,
			max_bit_rate,
			stall_seconds: limits.integer("stall_seconds", 86400)?,
			max_output_bytes: limits.integer("max_output_bytes", u64::MAX)?,
		})
	}
}

fn read(path: &Path) -> Result<Vec<u8>, Failure> {
	let unreadable = |error: std::io::Error| bad_job(format!("job file: {error}"));
	if !fs::metadata(path).map_err(unreadable)?.is_file() {
		return Err(bad_job("job file: not a regular file"));
	}
	let mut bytes = Vec::new();
	fs::File::open(path)
		.map_err(unreadable)?
		.take(JOB_LIMIT + 1)
		.read_to_end(&mut bytes)
		.map_err(unreadable)?;
	if bytes.len() as u64 > JOB_LIMIT {
		return Err(bad_job(format!("job file: larger than {JOB_LIMIT} bytes")));
	}
	Ok(bytes)
}

fn check_contract(value: Option<&Value>) -> Result<(), Failure> {
	match value {
		Some(Value::Number(number)) if number.is_i64() || number.is_u64() => {
			if number.as_u64() == Some(u64::from(CONTRACT)) {
				Ok(())
			} else {
				Err(Failure::new(
					Reason::UnsupportedContract,
					format!("contract {number}"),
				))
			}
		}
		_ => Err(bad_job("contract: expected an integer")),
	}
}

struct Object {
	prefix: String,
	map: Map<String, Value>,
}

impl Object {
	fn new(name: &str, value: Value, keys: &[&str]) -> Result<Self, Failure> {
		Self::with_optional(name, value, keys, &[])
	}

	fn with_optional(name: &str, value: Value, keys: &[&str], optional: &[&str]) -> Result<Self, Failure> {
		let Value::Object(map) = value else {
			return Err(bad_job(format!("{name}: expected an object")));
		};
		let prefix = if name.is_empty() {
			String::new()
		} else {
			format!("{name}.")
		};
		if let Some(key) = map.keys().find(|key| !keys.contains(&key.as_str()) && !optional.contains(&key.as_str())) {
			return Err(bad_job(format!("{prefix}{key}: unknown field")));
		}
		if let Some(key) = keys.iter().find(|key| !map.contains_key(**key)) {
			return Err(bad_job(format!("{prefix}{key}: missing")));
		}
		Ok(Self { prefix, map })
	}

	fn boolean_or_false(&self, key: &str) -> Result<bool, Failure> {
		match self.map.get(key) {
			None => Ok(false),
			Some(Value::Bool(value)) => Ok(*value),
			Some(_) => Err(self.invalid(key, "a boolean")),
		}
	}

	fn get(&self, key: &str) -> &Value {
		&self.map[key]
	}

	fn invalid(&self, key: &str, expected: &str) -> Failure {
		bad_job(format!("{}{key}: expected {expected}", self.prefix))
	}

	fn object(&self, key: &str, keys: &[&str]) -> Result<Object, Failure> {
		Object::new(key, self.get(key).clone(), keys)
	}

	fn choice<T: Copy>(&self, key: &str, choices: &[(&str, T)]) -> Result<T, Failure> {
		let found = self
			.get(key)
			.as_str()
			.and_then(|text| choices.iter().find(|(name, _)| *name == text));
		found.map(|(_, choice)| *choice).ok_or_else(|| {
			let names: Vec<&str> = choices.iter().map(|(name, _)| *name).collect();
			self.invalid(key, &names.join(" or "))
		})
	}

	fn integer(&self, key: &str, max: u64) -> Result<u64, Failure> {
		self.get(key)
			.as_u64()
			.filter(|number| (1..=max).contains(number))
			.ok_or_else(|| self.invalid(key, &format!("an integer from 1 to {max}")))
	}

	fn optional_integer(&self, key: &str) -> Result<Option<u64>, Failure> {
		if self.get(key).is_null() {
			return Ok(None);
		}
		self.integer(key, u64::MAX).map(Some)
	}

	fn hfov(&self) -> Result<Option<f64>, Failure> {
		if self.get("hfov").is_null() {
			return Ok(None);
		}
		self.get("hfov")
			.as_f64()
			.filter(|degrees| *degrees > 0.0 && *degrees <= 360.0)
			.map(Some)
			.ok_or_else(|| self.invalid("hfov", "null or degrees above 0 and at most 360"))
	}

	fn path(&self, key: &str) -> Result<PathBuf, Failure> {
		self.get(key)
			.as_str()
			.filter(|path| {
				path.starts_with('/')
					&& !path.contains('\0')
					&& !path.split('/').any(|part| part == "." || part == "..")
			})
			.map(PathBuf::from)
			.ok_or_else(|| self.invalid(key, "an absolute path without . or .."))
	}
}
