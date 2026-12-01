# MT

**IndicTranslate** — translation between English and 22 Eighth-Schedule Indian languages (26
language-script combinations, 44 directions). A decoder-only multimodal LLM
(`Gemma4ForConditionalGeneration`, base `google/gemma-4-E4B-it`, 7.94 B params bf16),
instruction-tuned for translation.

Published at
[`bodhan-ai/indic-translate-IT`](https://huggingface.co/bodhan-ai/indic-translate-IT), the default
here, which also follows plain-English instructions, and
[`bodhan-ai/indic-translate`](https://huggingface.co/bodhan-ai/indic-translate), the same base model
without them. See the model cards for capability details, supported languages and quality numbers.

## What it does

| capability | how you ask for it |
|---|---|
| **Sentence translation**, 44 directions | `translate(text, tgt_lang="hin_Deva")` |
| **Document translation** — one request, structure preserved, up to 32,768 tokens | `translate_document(text, tgt_lang="hin_Deva", max_new_tokens=8192)` |
| **Romanized translation** — the target language in Latin letters | `translate(text, tgt_lang="hin_Deva", script="roman")` |
| **Transliteration** — script changes, language does not | `transliterate(text, lang="hin_Deva", script="roman")` |
| **Code-mixed translation** — English mixed into the target | `translate(text, tgt_lang="hin_Deva", script="code_mixed")` |

All three are reachable on every backend, [the hosted API](api.md) included.

There are **no language tokens and no `forced_bos_token_id`**: the target language is an English
name interpolated into an instruction, and the source language is never named — the model infers
it. That is the whole API, and getting it wrong is the one failure mode that does not announce
itself.

```mermaid
flowchart LR
    A["bitext<br/>eng ⇄ hin"] --> B["render"] --> C["messages JSONL"]
    C --> D["train_lora.sh"] --> E["adapter"] --> F["merge"] --> G["vllm_ready"]
    G --> H["merged checkpoint"]
    C --> I["eval.sh (IN22)<br/>BLEU / chrF++"]
    H --> J["infer.sh<br/>out.jsonl"]
    H --> K["serve.sh<br/>/v1 OpenAI"]
    B -.- B1["python -m bodhan_genai.mt.data.render"]
```

## Quick example

```python
from bodhan_genai.mt import IndicMTEngine

with IndicMTEngine("bodhan-ai/indic-translate-IT") as engine:
    print(engine.translate("The committee approved the proposal.", tgt_lang="hin_Deva").text)
```

Note what is never passed: a source language. The same call handles both directions.

With a `BODHAN_API_KEY` exported, the [hosted API](api.md) is the default and you need no
checkpoint and no GPU at all — `IndicMTEngine()` with no arguments.

!!! warning "The multi-script qualifier is functional, not decoration"

    For Kashmiri, Manipuri and Sindhi the parenthetical selects the output script. Prompting bare
    `"Sindhi"` instead of `"Sindhi (Devanagari script)"` measured **29.9 chrF++ worse** — and the
    output stays fluent either way.

## In this section

- [End to end](end-to-end.md) — **start here**: every workflow on one page
- [Prompt contract](prompt_contract.md) — the request format, and what breaks it
- [Hosted API](api.md) — translating with a token instead of a GPU
- [Data pipeline](data_pipeline.md) — bitext to instruction chat rows
- [Training](training.md) — LoRA finetuning, 1 GPU to multi-node
- [Serving](serving.md) — stock `vllm serve` plus the typed client
- [Eval](eval.md) — IN22 replication, BLEU and chrF++
- [Configs](configs.md) — field-by-field config reference
- [API reference](../reference/mt.md) — classes and functions

Full package documentation, including quickstart and troubleshooting, lives in
[`src/bodhan_genai/mt/README.md`](https://github.com/Bodhan-AI/bodhan_genai/blob/main/src/bodhan_genai/mt/README.md).
