# Qwen3-4B cloud baseline without an adapter

This baseline serves the original `Qwen/Qwen3-4B` checkpoint; it does not load LoRA, QLoRA, or a
classifier adapter. The project calls it through an OpenAI-compatible `/v1/chat/completions` API and
uses a constrained prompt to select one of the 90 stage-0 intents or `oos`.

## Cloud endpoint

Use a dedicated Hugging Face Inference Endpoint with the `Qwen/Qwen3-4B` repository and vLLM (one
L4-class GPU is a practical starting point for a small 4B test). Hugging Face endpoints support AWS,
Azure, and GCP hardware choices, and their vLLM/TGI endpoints expose the OpenAI Chat Completions
format. Do not create the endpoint until you have selected its cloud account and budget.

In the endpoint UI:

1. Create an Inference Endpoint for `Qwen/Qwen3-4B`.
2. Select a single-GPU test instance and vLLM (or TGI) as the engine.
3. When its status is `Running`, copy its URL and append `/v1` if the copied URL does not already
   end in `/v1`.
4. Create a Hugging Face access token that can call the endpoint.

The official Qwen card identifies `Qwen/Qwen3-4B` as the 4B model and supports standard Transformers
loading. Qwen recommends non-thinking mode for efficiency; the gateway adds `/no_think` to every
classification request.

## Run the baseline

Never add the token to a tracked config file. Set it in the terminal that runs the API:

```bash
export QWEN3_ENDPOINT_URL="https://your-endpoint.endpoints.huggingface.cloud/v1"
export QWEN3_API_KEY="hf_your_token"
export INTENT_MLOPS_CONFIG="configs/qwen3_cloud.yaml"

.venv/bin/uvicorn apps.api.main:app --reload
```

Test one request in another terminal:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"how do I change my pin"}'
```

`/health` must report `openai_compatible` and `qwen3-4b-prompt-stage0`. Every `/predict` result is
stored in `runtime/qwen3-cloud/app.db`, and monitoring can run as usual through `/monitoring/run`.

For a first realistic replay, use a small stage-1 slice before the full 2,000-event stream:

```bash
.venv/bin/python -m pipelines.replay_clinc_stream \
  --stage stage1 \
  --limit 100 \
  --speed 5 \
  --output-dir runtime/qwen3-cloud/replay-smoke
```

## What changes after QLoRA

The FastAPI API, SQLite lineage, replay generator, delayed review, and monitoring do not change.
Replace the `openai_compatible` cloud endpoint with a vLLM deployment that loads the stage-specific
adapter, advance `known_stage` from `stage0` to `stage1`, and give the model a new version and schema
version. The prompt-only baseline should be treated as a functional integration test, not the final
classification benchmark.
