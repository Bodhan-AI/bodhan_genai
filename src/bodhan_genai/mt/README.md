# IndicTranslate — `bodhan_genai.mt`

Translation between English and 22 Eighth-Schedule Indian languages (26 language-script
combinations, 44 directions). A decoder-only multimodal LLM
(`Gemma4ForConditionalGeneration`, base `google/gemma-4-E4B-it`, 7.94 B params bf16),
instruction-tuned for translation.

Published at [`bodhan-ai/indic-translate-IT`](https://huggingface.co/bodhan-ai/indic-translate-IT),
the default here, which also follows plain-English instructions, and
[`bodhan-ai/indic-translate`](https://huggingface.co/bodhan-ai/indic-translate), the same base model
without them. The model cards have the capability details, supported languages and quality numbers.

| capability | how you ask for it |
|---|---|
| Sentence translation, 44 directions | `translate(text, tgt_lang="hin_Deva")` |
| Document translation, structure preserved, to 32,768 tokens | `translate_document(text, tgt_lang="hin_Deva", max_new_tokens=8192)` |
| Romanized translation — the target in Latin letters | `translate(text, tgt_lang="hin_Deva", script="roman")` |
| Transliteration — script changes, language does not | `transliterate(text, lang="hin_Deva", script="roman")` |
| Code-mixed translation | `translate(text, tgt_lang="hin_Deva", script="code_mixed")` |

> Repo-level overview: [../../../README.md](../../../README.md)
> **New to MT? [docs/mt/end-to-end.md](../../../docs/mt/end-to-end.md) walks the whole pipeline in
> order, once.**

There are **no language tokens and no `forced_bos_token_id`**: the target language is an English
name interpolated into an instruction, and the source language is never named — the model infers
it. That is the whole API, and getting it wrong is the one failure mode that does not announce
itself.

```mermaid
flowchart LR
    A["bitext JSONL<br/>eng ⇄ hin"] --> B["render to<br/>messages"] --> C["LoRA SFT"]
    C --> D["merge<br/>+ vllm_ready"] --> E["servable<br/>checkpoint"]
    E --> F["vllm serve<br/>/v1 OpenAI"]
    E --> G["batch infer"] --> H["IN22<br/>BLEU / chrF++"]
```

## Contents

[Features](#features) · [Install](#install) · [The prompt contract](#the-prompt-contract) ·
[Hosted API](#the-hosted-api--no-gpu-no-checkpoint) ·
[Python API](#python-api) · [Quickstart](#quickstart) · [Docker](#serve-with-docker) ·
[Configs](#configuration) · [Troubleshooting](#troubleshooting)

---

## Features

- **Three backends, one API** — the **hosted Bodhan API** (the default when `BODHAN_API_KEY` is
  set: no GPU, no checkpoint, no extras), `vllm` for throughput, and `hf` for a dependency-light
  reference run or an unmerged PEFT adapter. Greedy by default: the recommended setting for
  translation and the only reproducible one. See
  [docs/mt/api.md](../../../docs/mt/api.md).
- **Romanized output, transliteration and code-mix** — selected by `script=` and `task=` on the
  same calls, with the name tables and the traps in
  [docs/mt/prompt_contract.md](../../../docs/mt/prompt_contract.md).
- **One prompt contract, enforced in code** — every path builds requests through
  `bodhan_genai.mt.templates.prompt`, so the target language is always named, the source never is,
  and there is always exactly one user turn.
- **Bitext → training data in one stage** — seeded instruction-phrasing variety, optional reverse
  direction, global dedup, train/dev split (`scripts/mt/render.sh`).
- **LoRA finetuning at 8k context** — TRL `SFTTrainer` + PEFT with an assistant-only loss mask, DDP
  via `accelerate` (`scripts/mt/train_lora.sh`), auto-resume, early stopping on `eval_loss`.
  See [docs/mt/training.md](../../../docs/mt/training.md).
- **Serving is stock `vllm serve`** — no custom server to maintain (`scripts/mt/serve.sh` is a
  wrapper), plus `MTClient`, a typed client that owns the prompt contract.
- **Checkpoint surgery for serving** — `tools.vllm_ready` adds the KV-shared `k_norm` tensors stock
  vLLM demands, so a checkpoint you trained loads unpatched.
- **IN22 score replication** — BLEU + chrF++ over 44 directions, with pooled and macro aggregates
  reported separately ([docs/mt/eval.md](../../../docs/mt/eval.md)).
- **Romanized / transliteration eval** — `eval.roman` scores four directions, with CER and WER
  from jiwer reported as a pair alongside chrF++.

## Evaluation

> **No system-level benchmark has been published for this checkpoint yet.**

IN22 BLEU/chrF++ over 22 languages in both directions is what the harness measures; the
procedure, the aggregation rules and the noise floor are in
[docs/mt/eval.md](../../../docs/mt/eval.md). Run it with `scripts/mt/eval.sh`.

Two things to settle **before** quoting any number from it:

- **chrF++ is `corpus_chrf(..., word_order=2)`.** Dropping `word_order` silently reports plain
  chrF, which looks close enough to pass a casual review.
- **Pooled and macro aggregates differ by about a point.** `metrics.json` reports both, named.
  Comparing one against the other is the most common way these numbers get misread.

What *has* been measured is the cost of getting the prompt wrong, and it dwarfs any plausible
model difference: prompting `"Sindhi"` instead of `"Sindhi (Devanagari script)"` scored
**6.67 vs 36.57 chrF++** — a 29.9-point drop, from output that still reads as fluent text. See
[the prompt contract](#the-prompt-contract).

## Install

```bash
./install.sh --extras all-mt      # or plain ./install.sh for every modality
source .venv/bin/activate
```

No flash-attn — IndicTranslate runs on `sdpa`. Extras: `[mt-data]`, `[mt-train]`, `[mt-infer]`,
`[mt-serve]`, aggregated as `[all-mt]`. `[mt-hf-infer]` is the separate Transformers runtime for
local CPU reference inference and unmerged PEFT adapters.

For local CPU inference on supported Linux systems:

```bash
./install.sh --cpu --extras mt-hf-infer
source .venv/bin/activate
```

This is a reference path, not a throughput configuration: the 7.94B-parameter model needs
substantial fp32 memory and is slow on CPU. Linux is the supported installer target; macOS and
native Windows wheel resolution are not verified.

The installer gates on two checks that catch real failures: that `transformers` actually registers
the Gemma 4 architecture, and that `torch.cuda.is_available()` — a vLLM wheel built for a newer
CUDA than the driver imports cleanly and *then* silently reports no GPU.

The install order is load-bearing (**vLLM first** — it pulls its own matched torch). That, the
flags and the offline paths live in one place: **[the repository README](../../../README.md#install)**.
If an install went wrong: [docs/troubleshooting.md](../../../docs/troubleshooting.md).

## The prompt contract

Full detail: [docs/mt/prompt_contract.md](../../../docs/mt/prompt_contract.md). The short version —
two rules, both of which fail **silently** (a wrong prompt still yields fluent output, just
measurably worse):

1. **The prompt names only the TARGET language.** The source is never stated. Do not write "from
   English to Hindi".
2. **Exactly one `user` turn, and no `system` turn.** An empty or extra system turn changes the
   rendered prefix.

Rendered with `add_generation_prompt=True` the result is byte-exactly:

```
<bos><|turn>user\nTranslate the following text into Hindi:\n\nHello world.<turn|>\n<|turn>model\n
```

`tgt_lang` takes a FLORES code (`hin_Deva`), a bare name (`hindi`), or a qualified name
(`Manipuri (Bengali script)`). For the three multi-script languages the qualifier is
**functional, not decoration** — prompting bare `"Sindhi"` instead of `"Sindhi (Devanagari script)"`
measured **29.9 chrF++ worse**.

| language | scripts | a bare name resolves to |
|---|---|---|
| Kashmiri | `kas_Arab` | `kas_Arab` |
| Manipuri | `mni_Mtei`, `mni_Beng` | `mni_Mtei` |
| Sindhi | `snd_Deva`, `snd_Arab` | `snd_Deva` |

## Python API

### The hosted API — no GPU, no checkpoint

Export a key and the hosted service becomes the **default** backend:

```bash
export BODHAN_API_KEY=sk-...        # or BODHAN_API_TOKEN
```

```python
from bodhan_genai.mt import IndicMTEngine

with IndicMTEngine() as engine:  # note: no model path
    print(engine.translate("The meeting has been postponed.", tgt_lang="kn").text)
    print(engine.translate_batch(segments, tgt_lang="Tamil"))
```

Resolution order: an explicit `backend=` always wins; else a key selects `"api"`; else `"vllm"`.
So nothing that names a backend changes behaviour, and an exported-but-**empty** key counts as
absent rather than selecting a path that would fail on every request.

```python
IndicMTEngine(ckpt, backend="vllm")  # force local, key or no key
IndicMTEngine(api_key="sk-...", api_base_url="https://console.bodhan.ai/v1")  # explicit
```

The hosted service is OpenAI-compatible and takes the rendered prompt, so it has **full capability
parity** with the local backends — Roman output, transliteration, code-mix and script-qualified
names all work, `truncated` is reported from `finish_reason`, and decoding is greedy:

```python
engine.translate(text, tgt_lang="hin_Deva", script="roman")
engine.transliterate(text, lang="hin_Deva", script="roman")
engine.translate(text, tgt_lang="kas_Deva")  # the script qualifier survives
```

Retry, rate limits and the error taxonomy: [docs/mt/api.md](../../../docs/mt/api.md).

### Local inference

```python
from bodhan_genai.mt import IndicMTEngine

with IndicMTEngine("bodhan-ai/indic-translate-IT") as engine:
    print(engine.translate("The committee approved the proposal.", tgt_lang="hin_Deva").text)
    print(engine.translate("समिति ने प्रस्ताव को मंजूरी दे दी।", tgt_lang="English").text)
```

Note what is never passed: a source language. The same call handles both directions.

### Local CPU inference

The no-token default stays `backend="vllm"`; choose HF explicitly on CPU:

```python
from bodhan_genai.mt import IndicMTEngine

with IndicMTEngine(
    "bodhan-ai/indic-translate-IT", backend="hf", device="cpu", dtype="float32"
) as engine:
    print(engine.translate("The committee approved the proposal.", tgt_lang="hin_Deva").text)
```

```bash
python -m bodhan_genai.mt.inference.cli hf --device cpu --dtype float32 \
    --tgt-lang Hindi --text "The committee approved the proposal."
```

Batch and document modes:

```python
results = engine.translate_batch(segments, tgt_lang="Tamil")  # one continuous vLLM batch
doc = engine.translate_document(article, tgt_lang="Kannada", max_new_tokens=8192)
```

Roman output, transliteration and code-mix — on every backend, the hosted API included:

```python
engine.translate(text, tgt_lang="hin_Deva", script="roman")  # Hindi in Latin letters
engine.translate(text, tgt_lang="hin_Deva", script="code_mixed")  # English mixed in
engine.transliterate(text, lang="hin_Deva", script="roman")  # script changes, language does not
engine.transliterate(text, lang="hin_Deva", script="native")  # and back
```

`script="roman"` asks for the target language written in Latin letters — not a translation into
English, which is `tgt_lang="eng_Latn"`.

Instructions, with [`bodhan-ai/indic-translate-IT`](https://huggingface.co/bodhan-ai/indic-translate-IT)
— the same base model, trained to also follow plain-English instructions. Everything on this page
works with either model; pass the one you want as `model`:

```python
with IndicMTEngine("bodhan-ai/indic-translate-IT") as engine:
    engine.translate(
        "Please submit the form to Dr. Mehta at Infosys before Friday.",
        tgt_lang="mar_Deva",
        instructions=[
            "Keep these names in English, exactly as in the source: 'Infosys' and 'Dr. Mehta'."
        ],
    )
```

The CLIs take `--instruction "..."` (repeat it for more), and `MTClient.translate(...,
instructions=[...])` sends them to a server started with `scripts/mt/serve.sh --model
bodhan-ai/indic-translate-IT`. The format and the rules are in
[docs/mt/prompt_contract.md](../../../docs/mt/prompt_contract.md#instructions).

Per-row failures land in `result.error` rather than raising, so one bad segment never loses a run.
Check `result.truncated` too: a translation that hit the token budget comes back fluent and simply
stops, and nothing else signals it.

Against a running server:

```python
from bodhan_genai.mt.serving import MTClient

client = MTClient("http://localhost:8000/v1")
client.translate("Hello world", tgt_lang="hin_Deva")
```

**Also exported:** `MTSamplingConfig` (temperature 0.0, top_p 1.0, max_new_tokens 512 — 512 suits
sentences, ~2048 a paragraph, ~8192 a document; Indic targets need 1.5–2× the English token count),
`MTResult` (`.text`, `.ok`, `.as_record()`), `resolve_language`, `build_conversation`,
`LANGUAGE_NAMES`.

Runnable walkthroughs: [notebooks/mt/inference.ipynb](../../../notebooks/mt/inference.ipynb) ·
[notebooks/mt/training.ipynb](../../../notebooks/mt/training.ipynb)

## Quickstart

### 1. Translate

```bash
python examples/mt/basic_translate.py --tgt-lang Hindi \
    --text "The committee approved the proposal after a long debate."

python -m bodhan_genai.mt.inference.cli hf --list-languages     # the 26 supported targets
```

### 2. Translate over the hosted API

```bash
export BODHAN_API_KEY=sk-...
python -m bodhan_genai.mt.inference.api_translate --tgt-lang kn \
    --text "The meeting has been postponed."
```

No GPU and no checkpoint download. See [docs/mt/api.md](../../../docs/mt/api.md).

### 3. Batch inference

```bash
scripts/mt/infer.sh --tgt-lang mar_Deva --input-file segments.txt --output-file out.jsonl
scripts/mt/infer.sh --tgt-lang Tamil --document --input-file article.txt --max-new-tokens 8192
```

### 4. Serve

```bash
scripts/mt/serve.sh                                     # or --model /path/to/ckpt
python examples/mt/serve_client.py --tgt-lang hin_Deva --text "Hello world"
```

One server, the standard OpenAI chat API — plain curl works too, as long as the request follows the
prompt contract ([docs/mt/serving.md](../../../docs/mt/serving.md)).

### 5. Render training data

```bash
scripts/mt/render.sh configs/mt/data/render.yaml --dry-run   # check the mix first
scripts/mt/render.sh
```

### 6. Finetune, merge, serve

```bash
scripts/mt/train_lora.sh configs/mt/train/lora.yaml
scripts/mt/merge.sh training_output/mt-lora-8k/checkpoint-4400 merged-ckpt-4400
scripts/mt/serve.sh --model merged-ckpt-4400
```

`merge.sh` also runs `tools.vllm_ready`; without it a freshly merged checkpoint does not load on
stock vLLM.

### 7. Evaluate

```bash
scripts/mt/eval.sh --langs hin_Deva --directions en-xx --max-samples 32   # smoke
scripts/mt/eval.sh                                                       # full IN22
```

Writes `metrics.json` plus the per-direction predictions and references. Both pooled and macro
aggregates are reported, named explicitly — they are different numbers and mixing them up invents a
regression that is not there.

## Serve with Docker

[docker/mt/Dockerfile.serve](../../../docker/mt/Dockerfile.serve) packages stock `vllm serve` with
the validated flags (CUDA 12.9 base, uv-managed Python 3.12.13, cu129 torch → vLLM → package
install order). Model weights are **not** baked in; mount them or pull from the Hub at run time.
Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
CHECKPOINT_DIR=/path/to/merged-ckpt GPUS=0 scripts/mt/serve_docker.sh
```

The default checkpoint is a public HF repo. To pull a gated or private one instead:

```bash
HF_TOKEN=hf_... scripts/mt/serve_docker.sh
```

Knobs (env): `PORT`, `GPUS`, `MAX_MODEL_LEN`, `GPU_MEMORY_UTILIZATION`, `TENSOR_PARALLEL_SIZE`,
`SERVED_NAME`, `SHM_SIZE`, `IMAGE`; `--build` as the first argument forces a rebuild. Extra flags
pass through to `vllm serve`.

## Configuration

Field-by-field docs in [docs/mt/configs.md](../../../docs/mt/configs.md).

| file | purpose |
|---|---|
| `configs/mt/data/render.yaml` | Bitext → instruction chat rows: sources, variants, dev split |
| `configs/mt/train/lora.yaml` | The 8k LoRA finetune |
| `configs/mt/infer/offline_vllm.yaml` | Offline batch translation defaults |
| `configs/mt/accelerate/single_node.yaml` | Single-node accelerate + DDP launcher config |
| `configs/mt/accelerate/multinode.yaml` | Multi-node DDP launcher (c10d rendezvous) |

## Troubleshooting

Environment problems — CUDA mismatch, the pip resolver, 401s on private
repos — are shared across every modality and live in
**[docs/troubleshooting.md](../../../docs/troubleshooting.md)**. What follows is specific to
IndicTranslate.

- **A checkpoint you trained will not load in vLLM** — `ValueError: Following weights were not
  initialized from checkpoint: {…self_attn.k_norm.weight}`. Gemma 4 E4B shares K/V across its last
  18 layers and stores no `k_norm` for them; vLLM wants the tensors anyway. Run
  `python -m bodhan_genai.mt.tools.vllm_ready <checkpoint>` (or use `scripts/mt/merge.sh`, which
  does it for you). If you previously *patched* vLLM for this, undo it — a patched vLLM now fails
  on a converted checkpoint.
- **Merged checkpoint missing `processor_config.json`** — a text-only `save_pretrained` writes none,
  but vLLM loads the Gemma 4 processor. `scripts/mt/merge.sh` stages it from the base model.
- **Fluent but noticeably poor translations** — check the prompt before the model. Naming the source
  language, adding a system turn, or using a bare multi-script language name all degrade quality
  silently. See [the prompt contract](#the-prompt-contract).
- **Scores off by about a point from what you expected** — you may be comparing a macro average
  against a pooled corpus score. `metrics.json` reports both, named.
- **Every training row filtered out** — the length filter measures the *rendered chat*, not raw
  text. A document corpus against a small `max_seq_length` legitimately empties.
- **OOM at 8192 tokens** — `per_device_train_batch_size` is already 1; raise
  `gradient_accumulation_steps`, confirm `gradient_checkpointing: true`, and drop `max_seq_length`
  if your corpus is sentence-level.

## Reference docs

**Start here: [end-to-end](../../../docs/mt/end-to-end.md)** — every MT workflow on one page, with
the failure modes that do not announce themselves.

Then: [prompt_contract](../../../docs/mt/prompt_contract.md) ·
[data_pipeline](../../../docs/mt/data_pipeline.md) ·
[training](../../../docs/mt/training.md) ·
[serving](../../../docs/mt/serving.md) ·
[eval](../../../docs/mt/eval.md) ·
[configs](../../../docs/mt/configs.md)
