# Contact readout

Run a single-image contact reader and score the saved predictions on a separate reference manifest. This entry uses the exact Round 2 narrative prompt, deterministic text parser, and edge matching rules. It uses the Python standard library and has no solver dependency.

## Run offline

With the worktree's `research/` directory on `PYTHONPATH`, use the two-stage CLI. Use a fresh directory for each command's output.

```powershell
$entry = 'interaction_generation.contact_readout'
python -B -m $entry infer --images images.json --backend mock --transcripts transcripts.json --out replay
python -B -m $entry score --predictions replay/predictions.json --references references.json --out scores
python -B -m $entry infer --images images.json --backend gemini --model '<vision-model-id>' --out gemini-dry-run
```

`images.json` is a list of `{id, image, image_sha256}` rows. Paths can be absolute or relative to the manifest. Optional `image_size` and `cohort` fields stay local. Every original PNG is hashed before use. `transcripts.json` maps those same IDs to verbatim strings. `references.json` contains `cases` in the same order, each with `id`, `image_sha256`, `regions`, `evaluation_edges`, and `h_edges`. Each edge has `part`, `surface`, `state`, and `load`, with an optional `threshold_mm`. The optional `expected_edges` mapping locks denominators by `physical` and `visual`. Archived references may include additional edge metadata. The scoring command retains every reference edge in its denominator, including when the parser abstains.

Provider dry-runs compute real request-body hashes and discard image-bearing bodies. They perform zero network calls. `receipt.json` records the prompt and image manifest hashes, selected backend, requested generation fields, and per-case status. Completed mock or live runs also save verbatim transcripts and parsed and final observations. A live response body is retained with an explicit flag if a credential value had to be redacted. `score` writes aggregate `summary.json` and `per_case.jsonl` with a reference hash and every scored edge.

## Backends

| Backend | Interface | Live credential environment variable |
| --- | --- | --- |
| `openai` | Chat Completions with an inline PNG | `OPENAI_API_KEY` |
| `openrouter` | OpenAI-compatible Chat Completions | `OPENROUTER_API_KEY` |
| `local` | Loopback-only Chat Completions, configurable with `--base-url` | `CONTACT_READOUT_LOCAL_API_KEY` (optional) |
| `gemini` | Native `generateContent` with PNG `inlineData` | `GEMINI_API_KEY` |

Select a compatible image-to-text model explicitly with `--model`. Provider commands are dry-runs unless `--live` is supplied. Request construction uses temperature 0, seed 1103 and an 800-token limit in the provider's fields. The APIs and individual models can apply these controls differently. A failed or incomplete response is recorded and scored through abstention. [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · [OpenRouter Chat Completions](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion) · [Gemini generateContent](https://aistudio.google.com/api-reference/generate-content/generate-content)

Run the isolated tests with `python -B -m unittest discover -s research/interaction_generation/contact_readout/tests -v` from the worktree root.
