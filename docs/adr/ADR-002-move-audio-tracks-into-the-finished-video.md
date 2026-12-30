# ADR-002: Move audio tracks into the finished video

**Date:** 2026-12-30

## Context

An `existing_stereo` output keeps every audio track with its packets, language, name and start time. The video is written first by `AVAssetWriter`, with a spatial sample description that other tools rewrite.

- An `ffmpeg` remux of the whole file drops the `cmfy` box and the sample groups.
- `AVMutableMovie.insertTimeRange` drops audio priming packets that an edit list trims, does not write track names, and renames languages (`ger` to `deu`).
- The writer's own audio input converts to AAC and takes one track.
- `ffmpeg -f mov` writes the sample entries Apple's readers expect, but only languages that have a Macintosh code. An MP4 sample entry for E-AC-3 in a QuickTime file is not read.

## Decision

`ffmpeg` writes the audio alone to a MOV, each track starting at zero. `src/mov_end.rs` then appends that media to the video file and moves the tracks into its `moov`, adding the start delay, language and name. The video's sample description is not touched. When audio starts before the video, the writer starts its session at the audio start, so the video begins late.

## Consequences

- The box editing relies on the layout `ffmpeg` and `AVAssetWriter` write: one `mdat` in the audio file and a `moov` at the end of the video file. Another layout is an error.
- The audio is on disk twice until the job ends.
- Audio is not interleaved with the video; it follows it.
- `ffprobe` adds the reorder delay to the duration of a video that starts late. The job result uses the source timing instead; `verify` still reports the longer value.
- Revisit if an API can copy tracks without changing packets or the video sample description.
