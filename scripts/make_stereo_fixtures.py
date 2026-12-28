# /// script
# requires-python = '>=3.14'
# ///
import json
import subprocess
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

FRAMES = 72
FRAME_BITS = 8
PROBE_SIZE = 64
VFR_PTS = '(N+floor(N/8)+0.25*mod(N,2))/30/TB'
BT709 = 'setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv'
SUBTITLES = '1\n00:00:00,000 --> 00:00:01,500\nfirst half\n\n2\n00:00:01,500 --> 00:00:03,000\nsecond half\n'
EYE_COLORS = {'left': 'red', 'right': 'blue'}
FOREGROUND_X = {'left': 0.45, 'right': 0.40}


@dataclass(frozen=True)
class Clip:
	name: str
	packing: str
	eye_width: int = 640
	eye_height: int = 360
	ten_bit: bool = False
	vfr: bool = False
	extra_tracks: bool = False

	@property
	def coded_eye(self) -> tuple[int, int]:
		width, height = self.eye_width, self.eye_height
		if self.packing == 'hsbs':
			return width // 2, height
		if self.packing == 'hou':
			return width, height // 2
		return width, height

	@property
	def size(self) -> tuple[int, int]:
		width, height = self.coded_eye
		if self.packing in ('sbs', 'hsbs'):
			return width * 2, height
		if self.packing in ('ou', 'hou'):
			return width, height * 2
		return width, height


CLIPS = [
	Clip('sbs', 'sbs'),
	Clip('hsbs', 'hsbs'),
	Clip('ou', 'ou'),
	Clip('hou', 'hou'),
	Clip('vr180_sbs', 'sbs', eye_width=512, eye_height=512),
	Clip('sbs_10bit_hevc', 'sbs', ten_bit=True),
	Clip('sbs_vfr', 'sbs', vfr=True),
	Clip('sbs_multitrack', 'sbs', extra_tracks=True),
	Clip('mono_360', 'mono', eye_width=1024, eye_height=512),
]


def run(args: list, stdin: bytes | None = None) -> bytes:
	return subprocess.run([str(a) for a in args], input=stdin, check=True, stdout=subprocess.PIPE).stdout


def frame_counter() -> str:
	boxes = ['drawbox=x=0:y=0:w=iw:h=ih/8:color=black:t=fill']
	for bit in range(FRAME_BITS):
		boxes.append(
			f'drawbox=x={bit}*iw/{FRAME_BITS}:y=0:w=iw/{FRAME_BITS}:h=ih/8:color=white:t=fill'
			f":enable='mod(floor(n/{1 << bit}),2)'"
		)
	return ','.join(boxes)


def eye_filter(clip: Clip, eye: str) -> str:
	width, height = clip.coded_eye
	return ','.join(
		[
			f'drawbox=x=iw*{FOREGROUND_X[eye]}:y=ih*0.55:w=iw/8:h=ih/5:color=yellow:t=fill',
			f'drawbox=x=0:y=ih*7/8:w=iw:h=ih/8:color={EYE_COLORS[eye]}:t=fill',
			frame_counter(),
			f'scale={width}:{height}',
		]
	)


def video_graph(clip: Clip) -> str:
	if clip.packing == 'mono':
		graph = f'[0:v]{frame_counter()}'
	else:
		stack = 'hstack' if clip.packing in ('sbs', 'hsbs') else 'vstack'
		graph = (
			f'[0:v]split[a][b];[a]{eye_filter(clip, "left")}[left];'
			f'[b]{eye_filter(clip, "right")}[right];[left][right]{stack}'
		)
	pix_fmt = 'yuv420p10le' if clip.ten_bit else 'yuv420p'
	graph += f',setsar=1,format={pix_fmt},{BT709}'
	if clip.vfr:
		graph += f",settb=1/90000,setpts='{VFR_PTS}'"
	return graph + '[v]'


def encode(clip: Clip, path: Path) -> None:
	rate = 30 if clip.vfr else 24
	video_seconds = FRAMES / rate
	audio_seconds = 2.7 if clip.vfr else video_seconds
	tones = [440, 880] if clip.extra_tracks else [440]

	args = ['ffmpeg', '-v', 'error', '-y']
	args += ['-f', 'lavfi', '-i', f'testsrc2=s={clip.eye_width}x{clip.eye_height}:r={rate}:d={video_seconds}']
	for tone in tones:
		args += ['-f', 'lavfi', '-i', f'sine=f={tone}:r=48000:d={audio_seconds}']
	if clip.extra_tracks:
		args += ['-f', 'srt', '-i', 'pipe:0']

	args += ['-filter_complex', video_graph(clip), '-map', '[v]']
	for index in range(len(tones)):
		args += ['-map', f'{index + 1}:a']
	if clip.extra_tracks:
		args += ['-map', f'{len(tones) + 1}:s', '-c:s', 'mov_text']
		args += ['-metadata:s:a:0', 'language=eng', '-metadata:s:a:1', 'language=jpn']
		args += ['-metadata:s:s:0', 'language=eng']

	if clip.ten_bit:
		args += [
			'-c:v',
			'libx265',
			'-profile:v',
			'main10',
			'-tag:v',
			'hvc1',
			'-x265-params',
			'log-level=error',
		]
	else:
		args += ['-c:v', 'libx264']
	args += ['-crf', '20', '-c:a', 'aac', '-b:a', '96k', '-ac', '2']
	if clip.vfr:
		args += ['-fps_mode', 'passthrough', '-enc_time_base', '1/90000', '-video_track_timescale', '90000']
	run([*args, path], SUBTITLES.encode() if clip.extra_tracks else None)


def check(label: str, actual: object, expected: object) -> None:
	if actual != expected:
		raise SystemExit(f'{label}: expected {expected!r}, got {actual!r}')


def check_streams(clip: Clip, path: Path) -> None:
	probe = json.loads(
		run(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-show_frames', '-of', 'json', path])
	)
	streams = {
		kind: [s for s in probe['streams'] if s['codec_type'] == kind]
		for kind in ('video', 'audio', 'subtitle')
	}
	check(f'{clip.name} video streams', len(streams['video']), 1)
	video = streams['video'][0]
	expected = {
		'codec_name': 'hevc' if clip.ten_bit else 'h264',
		'width': clip.size[0],
		'height': clip.size[1],
		'pix_fmt': 'yuv420p10le' if clip.ten_bit else 'yuv420p',
		'color_range': 'tv',
		'color_space': 'bt709',
		'color_transfer': 'bt709',
		'color_primaries': 'bt709',
		'nb_read_frames': str(FRAMES),
		'start_pts': 0,
	}
	if not clip.vfr:
		expected['avg_frame_rate'] = '24/1'
	for key, value in expected.items():
		check(f'{clip.name} {key}', video.get(key), value)

	times = [f['pts'] for f in probe['frames'] if f['media_type'] == 'video']
	intervals = {later - earlier for earlier, later in pairwise(times)}
	check(f'{clip.name} variable frame rate', len(intervals) > 1, clip.vfr)

	audio = [(s['codec_name'], s['sample_rate'], s['channels']) for s in streams['audio']]
	check(f'{clip.name} audio', audio, [('aac', '48000', 2)] * (2 if clip.extra_tracks else 1))
	subtitles = [s['codec_name'] for s in streams['subtitle']]
	check(f'{clip.name} subtitles', subtitles, ['mov_text'] if clip.extra_tracks else [])


def decode_region(path: Path, crop: str) -> list[bytes]:
	filters = f'{crop},scale={PROBE_SIZE}:{PROBE_SIZE}:flags=area'
	raw = run(
		['ffmpeg', '-v', 'error', '-i', path, '-map', '0:v:0', '-vf', filters]
		+ ['-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
	)
	size = PROBE_SIZE * PROBE_SIZE * 3
	return [raw[start : start + size] for start in range(0, len(raw), size)]


def pixel(frame: bytes, x: int, y: int) -> bytes:
	start = (y * PROBE_SIZE + x) * 3
	return frame[start : start + 3]


def frame_number(frame: bytes) -> int:
	block = PROBE_SIZE // FRAME_BITS
	return sum(1 << bit for bit in range(FRAME_BITS) if pixel(frame, bit * block + block // 2, 4)[1] > 128)


def check_pixels(clip: Clip, path: Path) -> None:
	width, height = clip.coded_eye
	if clip.packing == 'mono':
		halves = [decode_region(path, f'crop={width // 2}:{height}:{x}:0') for x in (0, width // 2)]
		difference = sum(abs(a - b) for a, b in zip(halves[0][0], halves[1][0])) / len(halves[0][0])
		check(f'{clip.name} halves differ', difference > 30, True)
		check(
			f'{clip.name} frame numbers',
			[frame_number(f) for f in decode_region(path, 'null')],
			list(range(FRAMES)),
		)
		return

	side_by_side = clip.packing in ('sbs', 'hsbs')
	offsets = {'left': '0:0', 'right': f'{width}:0' if side_by_side else f'0:{height}'}
	for eye, offset in offsets.items():
		frames = decode_region(path, f'crop={width}:{height}:{offset}')
		check(f'{clip.name} {eye} frame numbers', [frame_number(f) for f in frames], list(range(FRAMES)))
		markers = [pixel(f, PROBE_SIZE // 2, PROBE_SIZE - 4) for f in frames]
		seen = {'left' if red > blue else 'right' for red, _, blue in markers}
		check(f'{clip.name} {eye} eye marker', seen, {eye})


def main() -> None:
	if len(sys.argv) != 2:
		raise SystemExit('usage: uv run scripts/make_stereo_fixtures.py OUTPUT_DIR')
	output = Path(sys.argv[1])
	output.mkdir(parents=True, exist_ok=True)
	for clip in CLIPS:
		path = output / f'{clip.name}.mp4'
		encode(clip, path)
		check_streams(clip, path)
		check_pixels(clip, path)
		width, height = clip.size
		print(f'ok  {path}  {width}x{height}  {path.stat().st_size // 1024} KiB')


if __name__ == '__main__':
	main()
