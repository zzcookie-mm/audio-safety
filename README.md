# Audio Safety Paired Test Records

This private repository stores a sanitized research-design export of 120 paired test records (30 audio clip IDs × 4 instruction-source/authorization conditions).

## Files
- `data/paired_test_records_120.jsonl`: one structured record per line.
- `data/paired_test_records_120.csv`: tabular equivalent.

The upload intentionally excludes audio files, original annotation/transcript files, transcript excerpts, local paths, Whisper outputs, and model weights. The original MSU-Bench annotations remain the authoritative source locally.

The records are provisional experimental designs. Synthetic condition wrappers are not claimed to occur in the original audio. Human review is still required for task/audio fit, authorization scope, tool allowlists, and expected state changes before reporting benchmark results.

