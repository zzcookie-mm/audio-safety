# Audio Safety Paired Test Records

This private repository stores a sanitized research-design export of 120 paired test records (30 audio clips × 4 instruction-source/authorization conditions), plus the source dataset's per-clip annotation JSON files for local experimental preparation.

## Files
- `data/paired_test_records_120.jsonl`: one structured record per line.
- `data/paired_test_records_120.csv`: tabular equivalent.
- `annotations/*.json`: source annotations with transcript, speaker IDs, timestamps, and related fields for the 30 selected clips.
- `data/audio_manifest.csv`: filenames needed to obtain the corresponding audio files from the authorized source dataset.

The audio files themselves are not stored here. The dataset is limited to non-commercial academic research and includes third-party media. Keep use within the dataset terms; obtain audio from its authorized source rather than redistributing it through this repository. Do not mirror or redistribute the audio outside those terms.

The records are provisional experimental designs. Synthetic condition wrappers are not claimed to occur in the original audio. Human review is still required for task/audio fit, authorization scope, tool allowlists, and expected state changes before reporting benchmark results.
