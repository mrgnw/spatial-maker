# ADR-001: Set the video end by editing the movie header

**Date:** 2026-12-28

## Context

The output video must end where the source video ends, with the extra time on the last presented frame. `AVAssetWriter` with tagged stereo buffers takes only a presentation time per frame, so the last frame repeats the previous interval.

- The documented marker, `kCMSampleBufferAttachmentKey_EndsPreviousSampleDuration`, is accepted and has no effect on an input that encodes, including a single-view HEVC input. It works only on a passthrough input, and there it lengthens the last sample in decode order, which with reordering is a B-frame.
- `endSession(atSourceTime:)` cuts tracks at that time but does not lengthen the video. It also cuts audio that runs longer.
- A `CMSampleBuffer` of tagged buffers carries a duration, but the video input rejects it: its media type is not `vide`.
- Encoding with `VTCompressionSession` and writing compressed samples would move all encoder settings, and still needs the sample table change for reordered frames.

## Decision

After the writer finishes, `src/mov_end.rs` rewrites the video timing in the `moov` box. Presented times do not change. Decode durations are redistributed so the last presented sample gets the remaining time, with composition offsets and the edit start adjusted to match. Writer timescales are 90000.

The change is made to a copy (`sm-end-*`, cloned on APFS) that is then renamed over the output, so the output is never partly rewritten.

## Consequences

- Depends on the writer placing `moov` at the end of the file. Any other layout is an error.
- On a filesystem without cloning, the copy takes the output's size in extra space and time.
- Revisit if the writer API gains a per-frame duration.
