use super::encode::{check_size, DISK_FULL};
use super::events::{Failure, Phase, Progress, Reason};
use super::process::Watch;
use super::scratch::Scratch;
use super::spec::Job;
use super::verify::{start_seconds, text};
use crate::mov_end::{add_tracks, AudioEdit};
use serde_json::Value;
use std::cell::Cell;
use std::io;
use std::path::Path;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{ChildStdout, Command};

const COPIED_CODECS: [&str; 4] = ["aac", "ac3", "eac3", "alac"];

pub struct AudioSource {
	stream: u64,
	codec: String,
	language: String,
	name: Option<String>,
	start: Option<f64>,
}

pub struct ExtraTracks {
	pub subtitles: Vec<(u64, Option<f64>)>,
	chapter_start: Option<f64>,
	metadata: bool,
}

pub fn is_text_subtitle(stream: &Value) -> bool {
	stream["codec_type"] == "subtitle"
		&& matches!(stream["codec_name"].as_str(), Some("mov_text" | "subrip" | "text"))
}

impl ExtraTracks {
	pub fn from_probe(probe: &Value) -> Self {
		let subtitles = probe["streams"].as_array().into_iter().flatten()
			.filter(|stream| is_text_subtitle(stream))
			.filter_map(|stream| Some((stream["index"].as_u64()?, start_seconds(stream))))
			.collect();
		let chapter_start = probe["chapters"].as_array().into_iter().flatten()
			.filter_map(|chapter| chapter["start_time"].as_str()?.parse::<f64>().ok())
			.reduce(f64::min);
		let metadata = probe["format"]["tags"].as_object().is_some_and(|tags| tags.keys().any(|key| {
			!matches!(key.to_ascii_lowercase().as_str(), "major_brand" | "minor_version" | "compatible_brands" | "encoder")
		}));
		Self { subtitles, chapter_start, metadata }
	}

	pub fn is_empty(&self) -> bool {
		self.subtitles.is_empty() && self.chapter_start.is_none() && !self.metadata
	}

	pub fn start(&self) -> Option<f64> {
		self.subtitles.iter().filter_map(|(_, start)| *start).chain(self.chapter_start).reduce(f64::min)
	}
}

pub struct AudioTrack {
	pub codec: String,
	pub packets: Option<u64>,
	pub language: String,
	pub name: Option<String>,
	pub offset_ms: f64,
}

pub fn sources(probe: &Value) -> Vec<AudioSource> {
	probe["streams"]
		.as_array()
		.into_iter()
		.flatten()
		.filter(|stream| stream["codec_type"] == "audio")
		.map(|stream| AudioSource {
			stream: stream["index"].as_u64().unwrap_or_default(),
			codec: text(&stream["codec_name"]).unwrap_or_default(),
			language: text(&stream["tags"]["language"]).unwrap_or_else(|| "und".into()),
			name: text(&stream["tags"]["name"]).or_else(|| text(&stream["tags"]["title"])),
			start: start_seconds(stream),
		})
		.collect()
}

pub fn earliest_start(sources: &[AudioSource]) -> Option<f64> {
	sources.iter().filter_map(|source| source.start).reduce(f64::min)
}

fn copied(source: &AudioSource) -> bool {
	COPIED_CODECS.contains(&source.codec.as_str())
}

fn mux_failed(detail: String) -> Failure {
	let disk_full = DISK_FULL.iter().any(|code| detail.contains(code));
	let reason = if disk_full {
		Reason::FilesystemError
	} else {
		Reason::MuxFailed
	};
	Failure::new(reason, detail)
}

pub fn mux(
	job: &Job,
	sources: &[AudioSource],
	extra: &ExtraTracks,
	origin: f64,
	scratch: &Scratch,
	watch: &Watch,
) -> Result<(), Failure> {
	let mut progress = Progress::start(Phase::Mux);
	let starts = sources
		.iter()
		.map(|source| {
			source
				.start
				.ok_or_else(|| mux_failed(format!("audio stream {} has no start time", source.stream)))
		})
		.collect::<Result<Vec<_>, _>>()?;
	let carrier = sources.is_empty() && extra.subtitles.is_empty();
	let output = scratch.audio();
	let mut command = extract_command(job, &starts);
	let input = sources.len();
	if !extra.is_empty() {
		command.args(["-itsoffset", &format!("{:.6}", -origin), "-i"]).arg(&job.source);
		if carrier {
			command.args(["-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono:d=0.001"]);
		}
	}
	map_audio(&mut command, sources);
	if !extra.is_empty() {
		if carrier {
			command.args(["-map", &format!("{}:a", input + 1), "-c:a", "pcm_s16le"]);
		}
		for (stream, _) in &extra.subtitles {
			command.args(["-map", &format!("{input}:{stream}")]);
		}
		command.args(["-c:s", "mov_text", "-map_metadata", &input.to_string()]);
		command.args(["-map_chapters", &input.to_string()]);
		command.args(["-movflags", "use_metadata_tags+disable_chpl"]);
	} else {
		command.args(["-map_chapters", "-1"]);
	}
	let output = watch.output(command.args(["-movie_timescale", "90000", "-use_editlist", "1", "-f", "mov"]).arg(output), &mut progress, written)?;
	if !output.status.success() {
		return Err(mux_failed("ffmpeg cannot write the ancillary tracks, see stderr".into()));
	}
	progress.advance(70.0);
	let edits: Vec<_> = sources
		.iter()
		.zip(&starts)
		.map(|(source, start)| AudioEdit {
			delay: start - origin,
			language: &source.language,
			name: source.name.as_deref(),
		})
		.collect();
	let chapter_delay = extra.chapter_start.map(|start| (start - origin).max(0.0));
	add_tracks(scratch.video(), &scratch.audio(), &edits, extra.subtitles.len(), carrier, chapter_delay, extra.metadata)
		.map_err(|error| mux_failed(error.to_string()))?;
	check_size(job, scratch)?;
	progress.finish();
	Ok(())
}

pub fn expected_tracks(
	file: &Path,
	sources: &[AudioSource],
	video_start: f64,
	watch: &Watch,
	progress: &mut Progress,
) -> Result<Vec<AudioTrack>, Failure> {
	let packets = if sources.iter().any(copied) {
		count_packets(file, watch, progress)?
	} else {
		Vec::new()
	};
	sources
		.iter()
		.map(|source| {
			let start = source.start.ok_or_else(|| Failure::new(Reason::UnexpectedAudioTimeline,
				format!("source audio stream {} has no start time", source.stream)))?;
			let packets = if copied(source) {
				let found = packets
					.get(source.stream as usize)
					.copied()
					.filter(|found| *found > 0);
				Some(found.ok_or_else(|| Failure::new(Reason::AudioChanged, format!("source audio stream {} is empty", source.stream)))?)
			} else {
				None
			};
			Ok(AudioTrack {
				codec: source.codec.clone(),
				packets,
				language: source.language.clone(),
				name: source.name.clone(),
				offset_ms: (start - video_start) * 1000.0,
			})
		})
		.collect()
}

fn count_packets(source: &Path, watch: &Watch, progress: &mut Progress) -> Result<Vec<u64>, Failure> {
	let output = watch.output(
		Command::new("ffprobe")
			.args(["-v", "error", "-select_streams", "a"])
			.args(["-show_entries", "packet=stream_index", "-of", "csv=p=0"])
			.arg(source),
		progress,
		packets_per_stream,
	)?;
	if !output.status.success() {
		return Err(mux_failed("cannot read the audio packets".into()));
	}
	Ok(output.stdout)
}

async fn packets_per_stream(pipe: ChildStdout, advanced: &Cell<u64>) -> io::Result<Vec<u64>> {
	let mut counts = Vec::new();
	let mut lines = BufReader::new(pipe).lines();
	while let Some(line) = lines.next_line().await? {
		advanced.set(advanced.get() + 1);
		if let Some(Ok(stream)) = line.split(',').next().map(str::parse::<u16>) {
			let stream = usize::from(stream);
			counts.resize(counts.len().max(stream + 1), 0);
			counts[stream] += 1;
		}
	}
	Ok(counts)
}

fn extract_command(job: &Job, starts: &[f64]) -> Command {
	let mut command = Command::new("ffmpeg");
	command
		.args(["-nostdin", "-v", "error", "-nostats", "-progress", "pipe:1"])
		.arg("-copyts");
	for start in starts {
		command
			.args(["-itsoffset", &format!("{:.6}", -start), "-i"])
			.arg(&job.source);
	}
	command
}

fn map_audio(command: &mut Command, sources: &[AudioSource]) {
	for (input, source) in sources.iter().enumerate() {
		command.args(["-map", &format!("{input}:{}", source.stream)]);
	}
	command.args(["-c", "copy"]);
	for (index, source) in sources.iter().enumerate() {
		if !copied(source) {
			command.args([
				format!("-c:a:{index}"),
				"aac".into(),
				format!("-b:a:{index}"),
				"256k".into(),
			]);
			command.args([format!("-filter:a:{index}"), "aresample=async=1".into()]);
		}
	}
}

async fn written(pipe: ChildStdout, advanced: &Cell<u64>) -> io::Result<()> {
	let mut last = String::new();
	let mut lines = BufReader::new(pipe).lines();
	while let Some(line) = lines.next_line().await? {
		if line.starts_with("out_time_us=") && line != last {
			advanced.set(advanced.get() + 1);
			last = line;
		}
	}
	Ok(())
}
