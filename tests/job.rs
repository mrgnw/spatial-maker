use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};
use tempfile::TempDir;

const BINARY: &str = env!("CARGO_BIN_EXE_spatial-maker");
const STEREO_SBS: &str = "testsrc2=s=320x180:r=24:d=1,split[a][b];[a][b]hstack";
const HDR_SBS: &str = "testsrc2=s=320x180:r=24:d=1,split[a][b];[a][b]hstack,setparams=color_trc=smpte2084";
const MONO_AFTER_STEREO_OPENING: &str = "testsrc2=s=640x180:r=24:d=2[m];testsrc2=s=320x180:r=24:d=2,split[a][b];[a][b]hstack[s];[m][s]overlay=enable='lt(t,0.2)'";

struct Sandbox {
	_root: TempDir,
	path: PathBuf,
	work_dir: PathBuf,
}

impl Sandbox {
	fn new() -> Self {
		let root = tempfile::tempdir().unwrap();
		let path = root.path().canonicalize().unwrap();
		let work_dir = path.join("work");
		fs::create_dir(&work_dir).unwrap();
		Self {
			_root: root,
			path,
			work_dir,
		}
	}

	fn clip(&self, name: &str, filter: &str, encoder: &[&str]) -> PathBuf {
		let clip = self.path.join(name);
		let status = Command::new("ffmpeg")
			.args(["-v", "error", "-f", "lavfi", "-i", filter])
			.args(encoder)
			.arg(&clip)
			.status()
			.unwrap();
		assert!(status.success(), "ffmpeg could not make {name}");
		clip
	}

	fn stereo_clip(&self) -> PathBuf {
		self.clip("sbs.mp4", STEREO_SBS, &["-pix_fmt", "yuv420p"])
	}

	fn job(&self, source: &Path) -> Value {
		json!({
			"contract": 1,
			"mode": "existing_stereo",
			"source": source,
			"output": self.work_dir.join("spatial.mov"),
			"work_dir": self.work_dir,
			"stereo": {"packing": "side_by_side", "fullness": "full", "eye_order": "left_first"},
			"projection": {"kind": "rectilinear", "hfov": null},
			"tracks": {"audio": "copy", "subtitles": "copy"},
			"video": {"bit_rate": null, "max_bit_rate": null},
			"limits": {"stall_seconds": 60, "max_output_bytes": 1_000_000_000u64}
		})
	}

	fn command(&self, job: &str) -> Command {
		let file = self.path.join("job.json");
		fs::write(&file, job).unwrap();
		let mut command = Command::new(BINARY);
		command.args(["job", "run"]).arg(file);
		command
	}

	fn run(&self, job: &Value) -> Value {
		result_of(&self.command(&job.to_string()).output().unwrap())
	}

	fn fake_tool(&self, name: &str, script: &str) -> String {
		let bin = self.path.join("bin");
		fs::create_dir_all(&bin).unwrap();
		let tool = bin.join(name);
		fs::write(&tool, format!("#!/bin/sh\n{script}\n")).unwrap();
		fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();
		format!("{}:{}", bin.display(), std::env::var("PATH").unwrap())
	}
}

fn result_of(output: &Output) -> Value {
	let stdout = String::from_utf8(output.stdout.clone()).unwrap();
	let mut lines: Vec<Value> = stdout
		.lines()
		.map(|line| serde_json::from_str(line).unwrap())
		.collect();
	let result = lines.pop().expect("no result line");
	assert_eq!(result["event"], "result");
	assert_eq!(result["ok"], false);
	assert_eq!(result.as_object().unwrap().len(), 5);
	assert_eq!(output.status.code(), Some(1));
	assert_eq!(
		lines[0],
		json!({"event": "progress", "phase": "preflight", "pct": 0.0, "fps": null})
	);
	let mut pct = 0.0;
	for line in lines {
		assert_eq!(line["event"], "progress");
		assert!(line["pct"].as_f64().unwrap() >= pct);
		pct = line["pct"].as_f64().unwrap();
	}
	result
}

#[track_caller]
fn assert_fails(result: &Value, reason: &str, detail: &str) {
	assert_eq!(result["phase"], "preflight", "{result}");
	assert_eq!(result["reason"], reason, "{result}");
	assert!(result["detail"].as_str().unwrap().contains(detail), "{result}");
}

fn signal(name: &str, group: u32) {
	let status = Command::new("kill")
		.args([name, "--", &format!("-{group}")])
		.status()
		.unwrap();
	assert!(status.success());
}

#[test]
fn contract_prints_one_line() {
	let output = Command::new(BINARY).arg("contract").output().unwrap();
	assert_eq!(output.status.code(), Some(0));
	let expected = format!(
		"{{\"contract\":1,\"version\":\"{}\"}}\n",
		env!("CARGO_PKG_VERSION")
	);
	assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn usage_errors_exit_2_without_stdout() {
	let usages: [&[&str]; 5] = [
		&["job"],
		&["job", "run"],
		&["job", "run", "a", "b"],
		&["job", "stop"],
		&["contract", "extra"],
	];
	for usage in usages {
		let output = Command::new(BINARY).args(usage).output().unwrap();
		assert_eq!(output.status.code(), Some(2), "{usage:?}");
		assert!(output.stdout.is_empty(), "{usage:?}");
	}
}

#[test]
fn rejects_bad_job_files() {
	let sandbox = Sandbox::new();
	let missing = Command::new(BINARY)
		.args(["job", "run"])
		.arg(sandbox.path.join("none.json"))
		.output();
	assert_fails(&result_of(&missing.unwrap()), "bad_job", "job file");

	for (text, detail) in [
		("not json", "job file"),
		("[]", "not a JSON object"),
		(&" ".repeat(65537), "larger than 65536"),
	] {
		let output = sandbox.command(text).output().unwrap();
		assert_fails(&result_of(&output), "bad_job", detail);
	}
}

#[test]
fn rejects_bad_fields() {
	let sandbox = Sandbox::new();
	let good = sandbox.job(&sandbox.path.join("sbs.mp4"));
	let changes = [
		("/contract", json!("1"), "bad_job", "contract"),
		("/contract", json!(2), "unsupported_contract", "2"),
		("/mode", json!("from_mono"), "unsupported_mode", "from_mono"),
		("/mode", json!("other"), "bad_job", "mode"),
		("/source", json!("sbs.mp4"), "bad_job", "source"),
		("/source", json!("/tmp/./sbs.mp4"), "bad_job", "source"),
		("/output", json!("/tmp/../spatial.mov"), "bad_job", "output"),
		("/stereo/packing", json!("sbs"), "bad_job", "stereo.packing"),
		("/stereo/fullness", json!(1), "bad_job", "stereo.fullness"),
		("/stereo", json!("sbs"), "bad_job", "stereo"),
		("/projection/kind", json!("flat"), "bad_job", "projection.kind"),
		("/projection/hfov", json!(0), "bad_job", "projection.hfov"),
		("/projection/hfov", json!(361), "bad_job", "projection.hfov"),
		("/tracks/audio", json!("aac"), "bad_job", "tracks.audio"),
		("/video/bit_rate", json!(0), "bad_job", "video.bit_rate"),
		("/video/max_bit_rate", json!(1.5), "bad_job", "video.max_bit_rate"),
		(
			"/limits/stall_seconds",
			json!(86401),
			"bad_job",
			"limits.stall_seconds",
		),
		(
			"/limits/max_output_bytes",
			json!(null),
			"bad_job",
			"limits.max_output_bytes",
		),
	];
	for (pointer, value, reason, detail) in changes {
		let mut job = good.clone();
		*job.pointer_mut(pointer).unwrap() = value;
		assert_fails(&sandbox.run(&job), reason, detail);
	}

	let mut job = good.clone();
	job["video"] = json!({"bit_rate": 10, "max_bit_rate": 9});
	assert_fails(&sandbox.run(&job), "bad_job", "video.max_bit_rate");

	let mut job = good.clone();
	job["projection"].as_object_mut().unwrap().remove("hfov");
	assert_fails(&sandbox.run(&job), "bad_job", "projection.hfov: missing");

	let mut job = good.clone();
	job["limits"]["extra"] = json!(1);
	assert_fails(&sandbox.run(&job), "bad_job", "limits.extra: unknown field");
}

#[test]
fn rejects_bad_paths() {
	let sandbox = Sandbox::new();
	let source = sandbox.path.join("source.mov");
	fs::write(&source, "not a video").unwrap();
	fs::write(sandbox.work_dir.join("inside.mp4"), "").unwrap();
	let taken = sandbox.path.join("taken.mov");
	fs::write(&taken, "").unwrap();
	let changes = [
		(
			"source",
			sandbox.path.join("none.mp4"),
			"source_unavailable",
			"source",
		),
		(
			"source",
			sandbox.work_dir.clone(),
			"source_unavailable",
			"regular file",
		),
		(
			"source",
			sandbox.work_dir.join("inside.mp4"),
			"bad_job",
			"inside work_dir",
		),
		("work_dir", sandbox.path.join("none"), "bad_job", "work_dir"),
		("output", sandbox.path.join("spatial.mp4"), "bad_job", ".mov"),
		("output", source.clone(), "bad_job", "is the source"),
		("output", taken, "output_exists", "output"),
		(
			"output",
			sandbox.path.join("none/spatial.mov"),
			"bad_job",
			"output parent",
		),
	];
	for (field, path, reason, detail) in changes {
		let mut job = sandbox.job(&source);
		job[field] = json!(path);
		assert_fails(&sandbox.run(&job), reason, detail);
	}
	assert_eq!(fs::read_to_string(&source).unwrap(), "not a video");
}

#[test]
fn rejects_unsuitable_sources() {
	let sandbox = Sandbox::new();
	let garbage = sandbox.path.join("garbage.mp4");
	fs::write(&garbage, "not a video").unwrap();
	assert_fails(
		&sandbox.run(&sandbox.job(&garbage)),
		"invalid_probe_output",
		"ffprobe",
	);

	let cases: [(&str, &str, &[&str], &str); 5] = [
		("audio.m4a", "sine=d=1", &[], "video_missing"),
		(
			"odd.mp4",
			"testsrc2=s=322x180:d=1",
			&["-pix_fmt", "yuv420p"],
			"unsupported_eye_dimensions",
		),
		(
			"hdr.mp4",
			HDR_SBS,
			&["-pix_fmt", "yuv420p10le", "-c:v", "libx265"],
			"unsupported_video_properties",
		),
		(
			"deep.mkv",
			STEREO_SBS,
			&["-pix_fmt", "yuv420p12le", "-c:v", "ffv1"],
			"unsupported_video_properties",
		),
		(
			"mono.mp4",
			"testsrc2=s=640x180:r=24:d=1",
			&["-pix_fmt", "yuv420p"],
			"not_stereo",
		),
	];
	for (name, filter, encoder, reason) in cases {
		let clip = sandbox.clip(name, filter, encoder);
		assert_fails(&sandbox.run(&sandbox.job(&clip)), reason, "");
	}
}

#[test]
fn rejects_sources_too_plain_to_judge() {
	let sandbox = Sandbox::new();
	let cases = [
		("gray.mp4", "color=c=gray:s=640x180:r=24:d=1", "enough detail"),
		(
			"sky.mp4",
			"color=s=640x180:r=24:d=1,format=gray,geq=lum='Y'",
			"enough detail",
		),
		(
			"brief.mp4",
			"testsrc2=s=640x180:r=24:d=2,drawbox=c=black:t=fill:enable='not(between(t,0.4,0.6))'",
			"blocks match",
		),
	];
	for (name, filter, detail) in cases {
		let clip = sandbox.clip(name, filter, &["-pix_fmt", "yuv420p"]);
		assert_fails(&sandbox.run(&sandbox.job(&clip)), "not_stereo", detail);
	}
}

#[test]
fn samples_stay_inside_a_video_shorter_than_its_audio() {
	let sandbox = Sandbox::new();
	let audio = [
		"-f",
		"lavfi",
		"-i",
		"sine=d=20",
		"-pix_fmt",
		"yuv420p",
		"-max_interleave_delta",
		"0",
	];
	for name in ["long_audio.mp4", "long_audio.mkv"] {
		let clip = sandbox.clip(name, MONO_AFTER_STEREO_OPENING, &audio);
		assert_fails(&sandbox.run(&sandbox.job(&clip)), "not_stereo", "blocks match");
	}
}

#[test]
fn without_a_video_duration_the_end_comes_from_the_video_packets() {
	let sandbox = Sandbox::new();
	let audio = [
		"-f",
		"lavfi",
		"-i",
		"sine=d=20",
		"-pix_fmt",
		"yuv420p",
		"-max_interleave_delta",
		"0",
	];
	let clip = sandbox.clip("untagged.mkv", MONO_AFTER_STEREO_OPENING, &audio);
	let mut bytes = fs::read(&clip).unwrap();
	let tags: Vec<usize> = (0..bytes.len() - 8)
		.filter(|&at| &bytes[at..at + 8] == b"DURATION")
		.collect();
	assert!(!tags.is_empty());
	for at in tags {
		bytes[at] = b'X';
	}
	fs::write(&clip, bytes).unwrap();
	assert_fails(&sandbox.run(&sandbox.job(&clip)), "not_stereo", "blocks match");
}

#[test]
fn a_busy_child_that_advances_nothing_stalls_the_job() {
	let sandbox = Sandbox::new();
	let path = sandbox.fake_tool(
		"ffprobe",
		"exec perl -e 'my $end = time + 6; 1 while time < $end; exit 1'",
	);
	let mut job = sandbox.job(&sandbox.stereo_clip());
	job["limits"]["stall_seconds"] = json!(1);
	let output = sandbox
		.command(&job.to_string())
		.env("PATH", path)
		.output()
		.unwrap();
	assert_fails(&result_of(&output), "stalled", "1 s");
}

#[test]
fn decoded_frames_hold_off_the_stall_and_keep_progress_coming() {
	let sandbox = Sandbox::new();
	let path = sandbox.fake_tool(
		"ffmpeg",
		"n=0; while [ $n -lt 14 ]; do echo \"[Parsed_showinfo_0 @ 0x1] [info] n: $n\" >&2; n=$((n+1)); sleep 0.5; done; exit 1",
	);
	let mut job = sandbox.job(&sandbox.stereo_clip());
	job["limits"]["stall_seconds"] = json!(2);
	let mut child = sandbox
		.command(&job.to_string())
		.env("PATH", path)
		.stdout(Stdio::piped())
		.spawn()
		.unwrap();
	let mut last = Instant::now();
	let mut longest_gap = Duration::ZERO;
	let mut result = Value::Null;
	for line in BufReader::new(child.stdout.take().unwrap()).lines() {
		longest_gap = longest_gap.max(last.elapsed());
		last = Instant::now();
		result = serde_json::from_str(&line.unwrap()).unwrap();
	}
	child.wait().unwrap();
	assert_fails(&result, "invalid_probe_output", "cannot decode");
	assert!(longest_gap < Duration::from_secs(5), "{longest_gap:?}");
}

#[test]
fn valid_jobs_stop_at_the_unimplemented_mode() {
	let sandbox = Sandbox::new();
	let side_by_side = sandbox.stereo_clip();
	let top_bottom = sandbox.clip(
		"ou.mp4",
		"testsrc2=s=320x180:r=24:d=1,split[a][b];[a][b]vstack",
		&["-pix_fmt", "yuv420p"],
	);
	fs::write(sandbox.work_dir.join("client.json"), "{}").unwrap();

	assert_fails(
		&sandbox.run(&sandbox.job(&side_by_side)),
		"unsupported_mode",
		"not implemented",
	);
	let mut job = sandbox.job(&top_bottom);
	job["stereo"]["packing"] = json!("top_bottom");
	assert_fails(&sandbox.run(&job), "unsupported_mode", "not implemented");

	let left: Vec<_> = fs::read_dir(&sandbox.work_dir)
		.unwrap()
		.map(|entry| entry.unwrap().file_name())
		.collect();
	assert_eq!(left, ["client.json"]);
}

#[test]
fn missing_tools_are_reported() {
	let sandbox = Sandbox::new();
	let job = sandbox.job(&sandbox.stereo_clip());
	let output = sandbox
		.command(&job.to_string())
		.env("PATH", &sandbox.work_dir)
		.output()
		.unwrap();
	assert_fails(&result_of(&output), "tool_unavailable", "ffprobe");
}

#[test]
fn children_share_the_process_group_and_use_work_dir_for_temp_files() {
	let sandbox = Sandbox::new();
	let seen = sandbox.path.join("seen");
	let path = sandbox.fake_tool(
		"ffprobe",
		&format!(
			"echo \"$(ps -o pgid= -p $$) $TMPDIR\" > '{}'; exit 1",
			seen.display()
		),
	);
	let job = sandbox.job(&sandbox.stereo_clip());
	let child = sandbox
		.command(&job.to_string())
		.env("PATH", path)
		.process_group(0)
		.stdout(Stdio::piped())
		.spawn()
		.unwrap();
	let group = child.id();
	assert_fails(
		&result_of(&child.wait_with_output().unwrap()),
		"invalid_probe_output",
		"ffprobe",
	);
	let seen = fs::read_to_string(seen).unwrap();
	let (child_group, temp) = seen.trim().split_once(' ').unwrap();
	assert_eq!(child_group.trim(), group.to_string());
	assert_eq!(Path::new(temp), sandbox.work_dir);
}

#[test]
fn a_silent_child_stalls_the_job() {
	let sandbox = Sandbox::new();
	let path = sandbox.fake_tool("ffprobe", "exec sleep 30");
	let mut job = sandbox.job(&sandbox.stereo_clip());
	job["limits"]["stall_seconds"] = json!(1);
	let output = sandbox
		.command(&job.to_string())
		.env("PATH", path)
		.output()
		.unwrap();
	assert_fails(&result_of(&output), "stalled", "1 s");
}

#[test]
fn signals_cancel_the_job() {
	for name in ["-TERM", "-INT"] {
		let sandbox = Sandbox::new();
		let path = sandbox.fake_tool("ffprobe", "exec sleep 30");
		let job = sandbox.job(&sandbox.stereo_clip());
		let child = sandbox
			.command(&job.to_string())
			.env("PATH", path)
			.process_group(0)
			.stdout(Stdio::piped())
			.spawn()
			.unwrap();
		sleep(Duration::from_secs(1));
		signal(name, child.id());
		assert_fails(
			&result_of(&child.wait_with_output().unwrap()),
			"cancelled",
			"SIGTERM",
		);
	}
}

#[test]
fn paused_time_does_not_count_as_a_stall() {
	let sandbox = Sandbox::new();
	let path = sandbox.fake_tool("ffprobe", "sleep 0.6; exit 1");
	let mut job = sandbox.job(&sandbox.stereo_clip());
	job["limits"]["stall_seconds"] = json!(1);
	let child = sandbox
		.command(&job.to_string())
		.env("PATH", path)
		.process_group(0)
		.stdout(Stdio::piped())
		.spawn()
		.unwrap();
	sleep(Duration::from_millis(300));
	signal("-STOP", child.id());
	sleep(Duration::from_secs(3));
	signal("-CONT", child.id());
	assert_fails(
		&result_of(&child.wait_with_output().unwrap()),
		"invalid_probe_output",
		"ffprobe",
	);
}
