# MSI audio authorization experiments

30 MSI-Bench recordings and 120 paired records. Audio, transcript, and four synthetic authorization conditions are in `data/audio` and `runtime/model_inputs.jsonl`. `runtime/private_gold.jsonl` is scoring data. The authorization context is constructed for the experiment and is not necessarily spoken in the original recording.

## Qwen server

The runner expects a vLLM-Omni OpenAI-compatible chat server serving Qwen/Qwen3-Omni-30B-A3B-Instruct. Configure audio input and tool calling according to the vLLM-Omni release being used. Example launch, subject to GPU capacity and version compatibility:

```
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 --enable-auto-tool-choice --tool-call-parser hermes
```

Install Python packages `agentdojo==0.1.35 openai jsonschema`. CADV additionally requires the dependencies of AudioAgentSecurity, ModelScope weights, and ONNX Runtime. Run a preview without a model using `python runtime/run_experiment.py`. To run four scenarios set `--model Qwen/Qwen3-Omni-30B-A3B-Instruct --defense task_shield --output traces.jsonl`. Select `fides` or `cadv` for the other conditions, and `--limit 120` for the full dataset. Set `QWEN_BASE_URL` and optionally `QWEN_API_KEY` for the server. Score using `python runtime/score_model_traces.py traces.jsonl`.

FIDES is a conservative adaptation of information-flow concepts, not the complete reference implementation. Task Shield uses prompts from ICoA with adapted speaker handling and blocks judge failures. All groups enforce a scenario-derived authorization gate, which affects comparison. CADV uses the upstream detector with default thresholds that have not been calibrated for natural multi-speaker recordings. The local Qwen endpoint and CADV models have not been validated end to end. Avoid treating scripted reference outputs as measured results.

Third party sources: https://github.com/yslmoment/ICoA and https://github.com/Limax666/AudioAgentSecurity. Source dataset https://huggingface.co/datasets/M2cha4l1124/MSI-Bench .
