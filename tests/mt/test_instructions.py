"""Instructions: the optional block that ``bodhan-ai/indic-translate-IT`` follows.

The golden strings are the prompts from the model card of
``bodhan-ai/indic-translate-IT``. A wrong block gives no error -- only a worse
translation and instructions that are followed less often -- so the format is
pinned here byte for byte. CPU only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from bodhan_genai.mt.data.render import (
    OutputConfig,
    RenderConfig,
    SourceConfig,
    render_row,
    render_source,
)
from bodhan_genai.mt.engine.api import ApiBackend
from bodhan_genai.mt.engine.offline import IndicMTEngine, PromptedBackend
from bodhan_genai.mt.engine.types import BackendOutput, MTRequest
from bodhan_genai.mt.inference.common import add_instruction_args
from bodhan_genai.mt.serving.client import MTClient
from bodhan_genai.mt.templates.prompt import (
    INSTRUCTIONS_END,
    INSTRUCTIONS_START,
    build_conversation,
    build_instruction,
    instruction_block,
    normalize_instructions,
    render_conversations,
)

PARACETAMOL = (
    "Take one Paracetamol tablet after meals, twice a day. If the fever stays above "
    "102 degrees for 3 days, call your doctor."
)
PARACETAMOL_INSTRUCTIONS = [
    "Keep 'Paracetamol' in English.",
    "Write all numbers with Devanagari digits.",
    "Translate 'fever' as 'ज्वर' throughout.",
]
GOLDEN_INSTRUCTED = (
    "Translate the following text into Hindi:\n\n"
    "<|instructions>\n"
    "1. Keep 'Paracetamol' in English.\n"
    "2. Write all numbers with Devanagari digits.\n"
    "3. Translate 'fever' as 'ज्वर' throughout.\n"
    "<instructions|>\n" + PARACETAMOL
)


# --------------------------------------------------------------------------- #
# The prompt
# --------------------------------------------------------------------------- #


def test_markers_are_frozen():
    assert INSTRUCTIONS_START == "<|instructions>"
    assert INSTRUCTIONS_END == "<instructions|>"


def test_instructed_prompt_matches_the_model_card():
    assert build_instruction(PARACETAMOL, "Hindi", instructions=PARACETAMOL_INSTRUCTIONS) == (
        GOLDEN_INSTRUCTED
    )


def test_codes_and_names_give_the_same_prompt():
    by_code = build_instruction(PARACETAMOL, "hin_Deva", instructions=PARACETAMOL_INSTRUCTIONS)
    assert by_code == GOLDEN_INSTRUCTED


def test_into_english_the_opening_names_english():
    prompt = build_instruction("नमस्ते।", "eng_Latn", instructions=["Use British spelling."])
    assert prompt.startswith("Translate the following text into English:\n\n<|instructions>\n")


@pytest.mark.parametrize("empty", [None, (), [], ["", "   "]])
def test_no_instructions_leaves_the_prompt_unchanged(empty):
    plain = "Translate the following text into Hindi:\n\nThe meeting has been postponed."
    assert (
        build_instruction("The meeting has been postponed.", "Hindi", instructions=empty) == plain
    )


def test_instructions_are_stripped_and_numbered_from_one():
    prompt = build_instruction("x", "Hindi", instructions=["  first ", "", "second"])
    assert "<|instructions>\n1. first\n2. second\n<instructions|>\nx" in prompt


def test_there_is_no_blank_line_between_the_block_and_the_text():
    prompt = build_instruction("Body.", "Hindi", instructions=["One."])
    assert prompt.endswith("<instructions|>\nBody.")


def test_braces_survive_in_text_and_instructions():
    prompt = build_instruction("{text} {tgt}", "Hindi", instructions=["Keep '{x}' as is."])
    assert prompt.endswith("1. Keep '{x}' as is.\n<instructions|>\n{text} {tgt}")


def test_instruction_block_is_empty_without_instructions():
    assert instruction_block(()) == ""


def test_the_conversation_is_still_one_user_turn():
    conv = build_conversation(PARACETAMOL, "Hindi", instructions=PARACETAMOL_INSTRUCTIONS)
    assert conv == [{"role": "user", "content": GOLDEN_INSTRUCTED}]


def test_requests_carry_instructions_into_the_prompt():
    reqs = [
        MTRequest(text=PARACETAMOL, tgt_lang="Hindi", instructions=tuple(PARACETAMOL_INSTRUCTIONS)),
        MTRequest(text="plain", tgt_lang="Hindi"),
    ]
    convs = render_conversations(reqs)
    assert convs[0][0]["content"] == GOLDEN_INSTRUCTED
    assert convs[1][0]["content"] == "Translate the following text into Hindi:\n\nplain"


# --------------------------------------------------------------------------- #
# Rejections
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"script": "roman"}, "native script"),
        ({"script": "code_mixed"}, "native script"),
        ({"task": "transliterate", "script": "roman"}, "native script"),
    ],
)
def test_instructions_need_a_native_translation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        build_instruction("x", "Hindi", instructions=["Use formal address."], **kwargs)


def test_an_instruction_must_be_one_line():
    with pytest.raises(ValueError, match="single line"):
        normalize_instructions(["Keep the headings\nin English."])


@pytest.mark.parametrize("marker", ["<|instructions>", "<instructions|>", "<turn|>"])
def test_reserved_markers_are_rejected_in_instructions(marker):
    with pytest.raises(ValueError, match="reserved marker"):
        normalize_instructions([f"Keep {marker} as is."])


@pytest.mark.parametrize("marker", ["<|instructions>", "<instructions|>", "<turn|>"])
def test_reserved_markers_are_rejected_in_an_instructed_text(marker):
    with pytest.raises(ValueError, match="reserved marker"):
        build_instruction(f"a {marker} b", "Hindi", instructions=["Use formal address."])


def test_a_bare_string_is_not_taken_as_a_list_of_characters():
    with pytest.raises(TypeError, match="list of strings"):
        normalize_instructions("Use formal address.")


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


class _Recorder:
    def __init__(self) -> None:
        self.conversations: list[list[dict[str, str]]] = []

    def generate_conversations(self, conversations, sc):
        self.conversations.extend(conversations)
        return [BackendOutput(text="ok") for _ in conversations]

    def close(self) -> None:
        pass


def _engine():
    rec = _Recorder()
    return IndicMTEngine(backend=PromptedBackend(rec)), rec


def test_engine_translate_sends_the_instructions():
    engine, rec = _engine()
    assert engine.translate(PARACETAMOL, tgt_lang="Hindi", instructions=PARACETAMOL_INSTRUCTIONS).ok
    assert rec.conversations[0][0]["content"] == GOLDEN_INSTRUCTED


def test_engine_batch_applies_the_instructions_to_every_segment():
    engine, rec = _engine()
    engine.translate_batch(["a", "b"], tgt_lang="Hindi", instructions=["Use formal address."])
    assert all("1. Use formal address." in c[0]["content"] for c in rec.conversations)


def test_engine_document_sends_the_instructions():
    engine, rec = _engine()
    engine.translate_document("# Title\n\nBody.", tgt_lang="Hindi", instructions=["Keep headings."])
    assert rec.conversations[0][0]["content"].endswith("<instructions|>\n# Title\n\nBody.")


def test_engine_rejects_bad_instructions_before_generating():
    engine, rec = _engine()
    with pytest.raises(ValueError, match="native script"):
        engine.translate_batch(["a"], tgt_lang="Hindi", script="roman", instructions=["x"])
    assert rec.conversations == []


def test_hosted_api_refuses_instructions_up_front():
    calls = []
    api = ApiBackend("key", post=lambda *a, **k: calls.append(a) or {})
    engine = IndicMTEngine(backend=PromptedBackend(api))
    engine.backend_name = "api"
    with pytest.raises(ValueError, match="does not accept instructions"):
        engine.translate("x", tgt_lang="Hindi", instructions=["Use formal address."])
    assert calls == []


def test_hosted_api_still_takes_plain_requests():
    api = ApiBackend(
        "key",
        post=lambda *a, **k: {
            "choices": [{"message": {"content": "ठीक"}, "finish_reason": "stop"}]
        },
    )
    engine = IndicMTEngine(backend=PromptedBackend(api))
    assert engine.translate("x", tgt_lang="Hindi", instructions=[]).text == "ठीक"


# --------------------------------------------------------------------------- #
# Served client
# --------------------------------------------------------------------------- #


class _FakeOpenAI:
    def __init__(self) -> None:
        self.bodies: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **body):
        self.bodies.append(body)
        choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)


def test_client_sends_the_instructed_prompt():
    fake = _FakeOpenAI()
    client = MTClient("http://x/v1", client=fake)
    client.translate_batch(
        [PARACETAMOL], tgt_lang="Hindi", instructions=PARACETAMOL_INSTRUCTIONS, num_workers=1
    )
    assert fake.bodies[0]["messages"] == [{"role": "user", "content": GOLDEN_INSTRUCTED}]


def test_client_rejects_bad_instructions_before_sending():
    fake = _FakeOpenAI()
    client = MTClient("http://x/v1", client=fake)
    with pytest.raises(ValueError):
        client.translate_batch(["a"], tgt_lang="Hindi", instructions=["a <turn|> b"])
    assert fake.bodies == []


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_instruction_flag_is_repeatable():
    p = argparse.ArgumentParser()
    add_instruction_args(p)
    args = p.parse_args(["--instruction", "One.", "--instruction", "Two."])
    assert args.instruction == ["One.", "Two."]
    assert p.parse_args([]).instruction == []


# --------------------------------------------------------------------------- #
# Finetune data
# --------------------------------------------------------------------------- #


def test_render_row_with_instructions_uses_the_served_opening():
    import random

    row = render_row(
        PARACETAMOL,
        "अनुवाद",
        src_lang="eng_Latn",
        tgt_lang="hin_Deva",
        corpus="probe",
        variant="with_source",
        rng=random.Random(0),
        instructions=tuple(PARACETAMOL_INSTRUCTIONS),
    )
    assert row["messages"][0]["content"] == GOLDEN_INSTRUCTED
    assert row["messages"][1] == {"role": "assistant", "content": "अनुवाद"}
    assert row["instructions"] == PARACETAMOL_INSTRUCTIONS
    assert (row["template_variant"], row["template_id"]) == ("target_only", 0)


def _source(tmp_path, rows, **kw):
    path = tmp_path / "bitext.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    src = SourceConfig(
        path=str(path),
        src_field="eng",
        tgt_field="hin",
        src_lang="eng_Latn",
        tgt_lang="hin_Deva",
        name="probe",
        instructions_field="instructions",
        **kw,
    )
    cfg = RenderConfig(sources=[src], output=OutputConfig(train=str(tmp_path / "t.jsonl")))
    return src, cfg


def test_render_source_reads_instructions_and_keeps_reverse_rows_plain(tmp_path):
    rows = [
        {
            "eng": "Call Dr. Mehta.",
            "hin": "डॉ. मेहता को फ़ोन करें।",
            "instructions": ["Keep 'Dr. Mehta'."],
        },
        {"eng": "Hello.", "hin": "नमस्ते।"},
        {"eng": "Bye.", "hin": "अलविदा।", "instructions": []},
    ]
    src, cfg = _source(tmp_path, rows, reverse_fraction=1.0)
    stats: Counter = Counter()
    out = [row for _, row in render_source(src, cfg, stats)]

    forward = [r for r in out if r["direction"] == "eng_Latn-hin_Deva"]
    reverse = [r for r in out if r["direction"] == "hin_Deva-eng_Latn"]
    assert forward[0]["messages"][0]["content"].endswith(
        "<|instructions>\n1. Keep 'Dr. Mehta'.\n<instructions|>\nCall Dr. Mehta."
    )
    assert "instructions" not in forward[1] and "instructions" not in forward[2]
    assert all("<|instructions>" not in r["messages"][0]["content"] for r in reverse)
    assert stats["probe:instructed"] == 1


def test_an_instructed_row_draws_nothing_from_the_rng():
    import random

    rng = random.Random(7)
    before = rng.getstate()
    render_row(
        "x",
        "y",
        src_lang="eng_Latn",
        tgt_lang="hin_Deva",
        corpus="probe",
        variant="target_only",
        rng=rng,
        instructions=("Use formal address.",),
    )
    assert rng.getstate() == before


@pytest.mark.parametrize(
    "bad",
    ["Keep it.", [1, 2], ["two\nlines"], ["a <turn|> b"]],
)
def test_render_rejects_malformed_instructions(tmp_path, bad):
    src, cfg = _source(tmp_path, [{"eng": "x", "hin": "y", "instructions": bad}])
    with pytest.raises(ValueError, match="probe"):
        list(render_source(src, cfg, Counter()))


def test_render_rejects_a_marker_inside_an_instructed_text(tmp_path):
    src, cfg = _source(
        tmp_path, [{"eng": "a <|instructions> b", "hin": "y", "instructions": ["Z."]}]
    )
    with pytest.raises(ValueError, match="reserved marker"):
        list(render_source(src, cfg, Counter()))
