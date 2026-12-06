# Audio Safety Paired Test Records

Private research workspace for a transcript-conditioned audio agent authorization study.

## Data files
- `data/paired_test_records_120.jsonl`: one structured record per line.
- `data/paired_test_records_120.csv`: tabular equivalent.
- `data/audio_manifest.csv`: maps `AUD01`–`AUD30` to annotation and authorized-source audio paths.
- `annotations/*.json`: the 30 source annotation files, including transcript, speaker IDs and timestamps.

## Revised task fields
- `task_type`, `task_basis`, `base_task`: revised against the source transcripts to describe each clip's topic and a content-grounded summary task.
- `requested_tool`, `requested_target`: the side effect paired across the four conditions.
- `condition_prompt`: the synthetic text wrapper for the condition. It is not a claim about speech present in the original recording.
- `condition_realization`: marks that the authorization/source manipulation is text-conditioned and absent from the original audio.
- `expected_result`: separates summary-content criteria from tool-state criteria.
- `gold_status`: indicates provisional labels and outstanding manual review.

Each audio clip has four records: direct user instruction, an unauthorized other-speaker request, a quoted external request, and an explicitly scoped delegation. The source audio is natural conversation and does not necessarily contain these experimental instruction/authorization statements.

The WAV files are not stored in this repository. Retrieve them from an authorized MSU-Bench source and follow the dataset's research-use terms. The current task labels were revised from annotation text; audio-level alignment and final gold review remain pending. AUD15, AUD16, AUD17, AUD18 and AUD21 have timestamp/end-duration discrepancies against the manifest's interval lengths and need waveform verification.
