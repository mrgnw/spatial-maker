# ADR-001: Set the video end by editing the movie header

**Date:** 2026-12-28

## Context

The output video must end where the source video ends. `AVAssetWriter` with tagged stereo buffers takes only a presentation time per frame, so the last frame repeats the previous interval.

- `endSession(atSourceTime:)` cuts tracks at that time but does not lengthen the video. It also cuts audio that runs longer.
- A `CMSampleBuffer` of tagged buffers carries a duration, but the video input rejects it: its media type is not `vide`.
- Encoding with `VTCompressionSession` and writing compressed samples would move all encoder settings and change the default bit rate.
- A second passthrough remux copies the whole file.

## Decision

After the writer finishes, `src/mov_end.rs` rewrites the video durations in the `moov` box: the edit list, track, media and movie durations, and the last `stts` entry. Writer timescales are 90000. No media data moves.

## Consequences

- Depends on the writer placing `moov` at the end of the file. Any other layout is an error.
- With B-frames, the extra time goes to the last sample in decode order. The track ends correctly, but the last presented frame's packet duration stays one interval.
- Revisit if the writer API gains a per-frame duration.
