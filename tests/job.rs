mod common;

use common::{TestChild, TestCommand};
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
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
			.test_output()
			.unwrap().status;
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
		result_of(&self.command(&job.to_string()).test_output().unwrap())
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

fn events_of(output: &Output) -> Vec<Value> {
	let stdout = String::from_utf8(output.stdout.clone()).unwrap();
	stdout.lines().map(|line| serde_json::from_str(line).unwrap()).collect()
}

fn result_of(output: &Output) -> Value {
	let mut lines = events_of(output);
	let result = lines.pop().expect("no result line");
	assert_eq!(result["event"], "result");
	let ok = result["ok"] == true;
	assert_eq!(result.as_object().unwrap().len(), if ok { 7 } else { 5 });
	assert_eq!(output.status.code(), Some(i32::from(!ok)));
	assert_eq!(
		lines[0],
		json!({"event": "progress", "phase": "preflight", "pct": 0.0, "fps": null})
	);
	for phase in lines.chunk_by(|one, next| one["phase"] == next["phase"]) {
		let pcts: Vec<f64> = phase.iter().map(|line| line["pct"].as_f64().unwrap()).collect();
		assert_eq!(pcts[0], 0.0, "{phase:?}");
		assert!(pcts.is_sorted(), "{phase:?}");
		let failed = !ok && phase[0]["phase"] == lines.last().unwrap()["phase"];
		assert!(failed || pcts.last() == Some(&100.0), "{phase:?}");
	}
	if ok {
		let mut phases: Vec<&str> = lines.iter().map(|line| line["phase"].as_str().unwrap()).collect();
		phases.dedup();
		assert_eq!(phases, ["preflight", "encode", "verify"]);
	}
	result
}

#[track_caller]
fn assert_fails(result: &Value, reason: &str, detail: &str) {
	assert_fails_in("preflight", result, reason, detail);
}

#[track_caller]
fn assert_fails_in(phase: &str, result: &Value, reason: &str, detail: &str) {
	assert_eq!(result["phase"], phase, "{result}");
	assert_eq!(result["reason"], reason, "{result}");
	assert!(result["detail"].as_str().unwrap().contains(detail), "{result}");
}

fn signal(name: &str, group: u32) {
	let status = Command::new("kill")
		.args([name, "--", &format!("-{group}")])
		.test_output()
		.unwrap().status;
	assert!(status.success());
}

#[test]
fn contract_prints_one_line() {
	let output = Command::new(BINARY).arg("contract").test_output().unwrap();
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
		let output = Command::new(BINARY).args(usage).test_output().unwrap();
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
		.test_output();
	assert_fails(&result_of(&missing.unwrap()), "bad_job", "job file");

	for (text, detail) in [
		("not json", "job file"),
		("[]", "not a JSON object"),
		(&" ".repeat(65537), "larger than 65536"),
	] {
		let output = sandbox.command(text).test_output().unwrap();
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
	let output = sandbox.command(&sandbox.job(&clip).to_string()).test_output().unwrap();
	assert_fails(&result_of(&output), "not_stereo", "blocks match");
	let log = String::from_utf8(output.stderr).unwrap();
	assert!(!log.contains("reading them all"), "{log}");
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
		.test_output()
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
	let mut child = TestChild::spawn(sandbox.command(&job.to_string()).env("PATH", path)).unwrap();
	let mut last = Instant::now();
	let mut longest_gap = Duration::ZERO;
	let mut result = Value::Null;
	child.read_stdout_lines(|line| {
		longest_gap = longest_gap.max(last.elapsed());
		last = Instant::now();
		result = serde_json::from_str(line).unwrap();
	}).unwrap();
	assert_fails(&result, "invalid_probe_output", "cannot decode");
	assert!(longest_gap < Duration::from_secs(5), "{longest_gap:?}");
}

fn names_in(dir: &Path) -> Vec<String> {
	let mut names: Vec<String> =
		fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
	names.sort();
	names
}

#[test]
fn a_stereo_clip_becomes_a_verified_spatial_video() {
	let sandbox = Sandbox::new();
	fs::write(sandbox.work_dir.join("client.json"), "{}").unwrap();
	let mut job = sandbox.job(&sandbox.clip(
		"ou.mp4",
		"testsrc2=s=320x180:r=24:d=1,split[a][b];[a][b]vstack",
		&["-pix_fmt", "yuv420p"],
	));
	job["stereo"]["packing"] = json!("top_bottom");
	job["projection"] = json!({"kind": "half_equirect", "hfov": 180});
	job["video"] = json!({"bit_rate": 1_000_000, "max_bit_rate": 100_000_000});

	let output = sandbox.work_dir.join("spatial.mov");
	assert_eq!(
		sandbox.run(&job),
		json!({
			"event": "result", "ok": true, "output": output,
			"eye_width": 320, "eye_height": 180, "frames": 24, "duration": "1/1"
		})
	);
	assert_eq!(names_in(&sandbox.work_dir), ["client.json", "spatial.mov"]);

	let verified = Command::new(BINARY)
		.arg("verify")
		.arg(&output)
		.args(["--json", "--projection", "half_equirect", "--hfov", "180"])
		.test_output()
		.unwrap();
	let report: Value = serde_json::from_slice(&verified.stdout).unwrap();
	assert_eq!(report["ok"], true, "{report}");
	assert_eq!(report["video"]["baseline_mm"], Value::Null, "{report}");

	assert_fails(&sandbox.run(&job), "output_exists", "output");
}

#[test]
fn rounded_matroska_durations_do_not_add_up_to_a_shorter_video() {
    let sandbox = Sandbox::new();
    let clip = sandbox.clip(
        "rounded.mkv",
        "testsrc2=s=320x180:r=60:d=5,split[a][b];[a][b]hstack",
        &["-pix_fmt", "yuv420p"],
    );
    let result = sandbox.run(&sandbox.job(&clip));
    assert_eq!(result["frames"], 300, "{result}");
    let (ticks, scale) = result["duration"]
        .as_str()
        .unwrap()
        .split_once('/')
        .unwrap();
    let seconds = ticks.parse::<f64>().unwrap() / scale.parse::<f64>().unwrap();
    assert!((seconds - 5.0).abs() < 0.002, "{result}");
}

#[test]
fn avi_packets_without_presentation_times_still_give_a_duration() {
	let sandbox = Sandbox::new();
	let clip = sandbox.clip("clip.avi", STEREO_SBS, &["-pix_fmt", "yuv420p", "-c:v", "libx264"]);
	let result = sandbox.run(&sandbox.job(&clip));
	assert_eq!(result["frames"], 24, "{result}");
	assert_eq!(result["duration"], "1/1", "{result}");
}

#[test]
fn sources_with_tracks_that_would_be_lost_are_refused() {
	let sandbox = Sandbox::new();
	let subtitles = sandbox.path.join("lines.srt");
	fs::write(&subtitles, "1\n00:00:00,000 --> 00:00:00,500\nline\n").unwrap();
	let chapters = sandbox.path.join("chapters.txt");
	fs::write(&chapters, ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1\nSTART=0\nEND=1\ntitle=one\n").unwrap();
	let (subtitles, chapters) = (subtitles.to_str().unwrap(), chapters.to_str().unwrap());
	let cases: [(&str, &[&str], &str); 3] = [
		("audio.mp4", &["-f", "lavfi", "-i", "sine=d=1"], "1 audio track "),
		("subtitles.mkv", &["-i", subtitles, "-c:s", "srt"], "1 text subtitle track "),
		("chapters.mp4", &["-i", chapters, "-map_chapters", "1"], "1 chapter "),
	];
	for (name, input, detail) in cases {
		let clip = sandbox.clip(name, STEREO_SBS, &[input, &["-pix_fmt", "yuv420p"]].concat());
		assert_fails(&sandbox.run(&sandbox.job(&clip)), "unsupported_mode", detail);
		assert!(names_in(&sandbox.work_dir).is_empty());
	}
}

#[test]
fn outputs_over_a_limit_are_not_published() {
	let sandbox = Sandbox::new();
	let clip = sandbox.stereo_clip();
	for (pointer, limit, reason) in [
		("/limits/max_output_bytes", 1000, "output_limit"),
		("/video/max_bit_rate", 1000, "output_size_exceeded"),
	] {
		let mut job = sandbox.job(&clip);
		*job.pointer_mut(pointer).unwrap() = json!(limit);
		assert_fails_in("encode", &sandbox.run(&job), reason, "limit 1000");
		assert!(names_in(&sandbox.work_dir).is_empty(), "{reason}");
	}
}

impl Sandbox {
	fn fake_decoder(&self, script: &str) -> String {
		let real = Command::new("which").arg("ffmpeg").test_output().unwrap().stdout;
		let real = String::from_utf8(real).unwrap();
		self.fake_tool(
			"ffmpeg",
			&format!("case \"$*\" in *stats_enc_pre*) {script} ;; esac\nexec '{}' \"$@\"", real.trim()),
		)
	}

	fn long_job(&self) -> Value {
		self.job(&self.clip(
			"long.mp4",
			"testsrc2=s=320x180:r=24:d=60,split[a][b];[a][b]hstack",
			&["-pix_fmt", "yuv420p", "-preset", "ultrafast"],
		))
	}

	fn run_until_encoding(&self, job: &Value, act: impl FnOnce(u32)) -> Output {
		let mut child = TestChild::spawn(&mut self.command(&job.to_string())).unwrap();
		let group = child.id();
		let mut stdout = String::new();
		let mut act = Some(act);
		let status = child.read_stdout_lines(|line| {
			if line.contains("\"encode\"") && !line.contains("\"pct\":0.0") {
				if let Some(act) = act.take() {
					act(group);
				}
			}
			stdout.push_str(line);
		}).unwrap();
		assert!(act.is_none(), "the encode was over too soon: {stdout}");
		Output { status, stdout: stdout.into_bytes(), stderr: Vec::new() }
	}
}

#[test]
fn decoder_failures_are_reported_in_the_decode_phase() {
	let sandbox = Sandbox::new();
	let mut job = sandbox.job(&sandbox.stereo_clip());
	job["limits"]["stall_seconds"] = json!(2);
	for (script, phase, reason, detail) in [
		("echo broken >&2; exit 1", "decode", "media_decode_error", "broken"),
		("exec sleep 30", "encode", "stalled", "2 s"),
	] {
		let path = sandbox.fake_decoder(script);
		let output = sandbox.command(&job.to_string()).env("PATH", path).test_output().unwrap();
		assert_fails_in(phase, &result_of(&output), reason, detail);
		assert!(names_in(&sandbox.work_dir).is_empty(), "{reason}");
	}
}

#[test]
fn a_cancelled_encode_leaves_nothing_behind() {
	let sandbox = Sandbox::new();
	let output = sandbox.run_until_encoding(&sandbox.long_job(), |group| signal("-TERM", group));
	assert_fails_in("encode", &result_of(&output), "cancelled", "SIGTERM");
	assert!(names_in(&sandbox.work_dir).is_empty());
}

#[test]
fn a_paused_encode_finishes() {
	let sandbox = Sandbox::new();
	let mut job = sandbox.long_job();
	job["limits"]["stall_seconds"] = json!(2);
	let output = sandbox.run_until_encoding(&job, |group| {
		signal("-STOP", group);
		sleep(Duration::from_secs(4));
		signal("-CONT", group);
	});
	let result = result_of(&output);
	assert_eq!(result["ok"], true, "{result}");
	assert_eq!(result["frames"], 1440);
}

#[test]
fn an_output_that_appears_during_the_encode_is_kept() {
	let sandbox = Sandbox::new();
	let job = sandbox.long_job();
	let taken = sandbox.work_dir.join("spatial.mov");
	let output = sandbox.run_until_encoding(&job, |_| fs::write(&taken, "mine").unwrap());
	assert_fails_in("verify", &result_of(&output), "output_exists", "output");
	assert_eq!(fs::read_to_string(&taken).unwrap(), "mine");
	assert_eq!(names_in(&sandbox.work_dir), ["spatial.mov"]);
}

#[test]
fn missing_tools_are_reported() {
	let sandbox = Sandbox::new();
	let job = sandbox.job(&sandbox.stereo_clip());
	let output = sandbox
		.command(&job.to_string())
		.env("PATH", &sandbox.work_dir)
		.test_output()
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
	let child = TestChild::spawn(sandbox.command(&job.to_string()).env("PATH", path)).unwrap();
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
fn either_pipe_left_open_after_the_tool_exits_stalls_the_job() {
	let sandbox = Sandbox::new();
	let mut job = sandbox.job(&sandbox.stereo_clip());
	job["limits"]["stall_seconds"] = json!(1);
	for script in ["sleep 6 2>/dev/null & exit 0", "sleep 6 >&2 & exit 0"] {
		let path = sandbox.fake_tool("ffprobe", script);
		let output = sandbox.command(&job.to_string()).env("PATH", path).test_output().unwrap();
		assert_fails(&result_of(&output), "stalled", "1 s");
	}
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
		.test_output()
		.unwrap();
	assert_fails(&result_of(&output), "stalled", "1 s");
}

#[test]
fn signals_cancel_the_job() {
	for name in ["-TERM", "-INT"] {
		let sandbox = Sandbox::new();
		let path = sandbox.fake_tool("ffprobe", "exec sleep 30");
		let job = sandbox.job(&sandbox.stereo_clip());
		let child = TestChild::spawn(sandbox.command(&job.to_string()).env("PATH", path)).unwrap();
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
	let child = TestChild::spawn(sandbox.command(&job.to_string()).env("PATH", path)).unwrap();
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
