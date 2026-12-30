use super::encode::{check_size, DISK_FULL};
use super::events::{Failure, Phase, Progress, Reason};
use super::process::Watch;
use super::scratch::Scratch;
use super::spec::Job;
use super::verify::{start_seconds, text};
use crate::mov_end::{add_audio_tracks, AudioEdit};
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
	video_start: f64,
	scratch: &Scratch,
	watch: &Watch,
) -> Result<Vec<AudioTrack>, Failure> {
	let mut progress = Progress::start(Phase::Mux);
	let starts = sources
		.iter()
		.map(|source| {
			source
				.start
				.ok_or_else(|| mux_failed(format!("audio stream {} has no start time", source.stream)))
		})
		.collect::<Result<Vec<_>, _>>()?;
	let delay = starts
		.iter()
		.fold(0.0, |delay: f64, start| delay.max(video_start - start));

	let packets = count_packets(&job.source, watch, &mut progress)?;
	progress.advance(30.0);
	extract(job, sources, &starts, &scratch.audio(), watch, &mut progress)?;
	progress.advance(70.0);
	let edits: Vec<_> = sources
		.iter()
		.zip(&starts)
		.map(|(source, start)| AudioEdit {
			delay: start - video_start + delay,
			language: &source.language,
			name: source.name.as_deref(),
		})
		.collect();
	add_audio_tracks(scratch.video(), &scratch.audio(), &edits)
		.map_err(|error| mux_failed(error.to_string()))?;
	check_size(job, scratch)?;
	progress.finish();

	sources
		.iter()
		.zip(&starts)
		.map(|(source, start)| {
			let packets = if copied(source) {
				let found = packets
					.get(source.stream as usize)
					.copied()
					.filter(|found| *found > 0);
				Some(found.ok_or_else(|| mux_failed(format!("audio stream {} is empty", source.stream)))?)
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

fn extract(
	job: &Job,
	sources: &[AudioSource],
	starts: &[f64],
	audio: &Path,
	watch: &Watch,
	progress: &mut Progress,
) -> Result<(), Failure> {
	let mut command = Command::new("ffmpeg");
	command
		.args(["-nostdin", "-v", "error", "-nostats", "-progress", "pipe:1"])
		.arg("-copyts");
	for start in starts {
		command
			.args(["-itsoffset", &format!("{:.6}", -start), "-i"])
			.arg(&job.source);
	}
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
	command
		.args([
			"-map_chapters",
			"-1",
			"-movie_timescale",
			"90000",
			"-use_editlist",
			"1",
			"-f",
			"mov",
		])
		.arg(audio);
	let output = watch.output(&mut command, progress, written)?;
	if !output.status.success() {
		return Err(mux_failed(
			"ffmpeg cannot write the audio tracks, see stderr".into(),
		));
	}
	Ok(())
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
