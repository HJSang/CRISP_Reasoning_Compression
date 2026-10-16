"""Study prefixes, stop tokens and grading with the Olmo-3-7B-Instruct chat template.

The template (a verbatim fixture of the published one) inserts a default system turn and has no
thinking switch. The study renders it unchanged on the non-thinking path. Olmo-3 ends a turn with
either <|im_end|> (100265) or <|endoftext|> (100257); both must stop rollouts and be anchored.
"""

import json
import os
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from miles.backends.megatron_utils.opsd_alpha import stop_token_ids  # noqa: E402
from miles.utils.opsd_alpha import grade_math_response  # noqa: E402
from miles.utils.opsd_prompts import make_study_prefixes  # noqa: E402

TEMPLATE = (Path(__file__).resolve().parents[1] / "fixtures" / "olmo3_instruct_chat_template.jinja").read_text()
SYSTEM = (
    "<|im_start|>system\nYou are a helpful function-calling AI assistant. "
    "You do not currently have access to any functions. <functions></functions><|im_end|>\n"
)


class _RecordingTokenizer(transformers.PreTrainedTokenizerFast):
    """Renders with the real HF chat-template code; encodes by recording the text."""

    rendered: list[str]

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        self.rendered.append(text)
        return [len(self.rendered)] * 3


def _tokenizer():
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<|endoftext|>": 0}, unk_token="<|endoftext|>"))
    tokenizer = _RecordingTokenizer(tokenizer_object=backend, eos_token="<|endoftext|>", chat_template=TEMPLATE)
    tokenizer.rendered = []
    return tokenizer


def test_student_prefix_is_the_unchanged_template_with_its_default_system_turn():
    tokenizer = _tokenizer()
    make_study_prefixes(tokenizer, problem="What is 17 times 23?", context=None)
    assert tokenizer.rendered == [
        SYSTEM + "<|im_start|>user\nProblem: What is 17 times 23?\n\n"
        "Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n"
    ]


def test_teacher_and_student_share_the_system_turn_and_generation_prompt():
    tokenizer = _tokenizer()
    prefixes = make_study_prefixes(tokenizer, problem="2+2?", context="The answer is 4.")
    student, teacher = tokenizer.rendered
    assert prefixes.student_ids != prefixes.teacher_ids
    for text in (student, teacher):
        assert text.startswith(SYSTEM) and text.endswith("<|im_end|>\n<|im_start|>assistant\n")
        assert text.count("<|im_start|>") == 3 and "<think>" not in text
    assert "=== Context Begin ===\nThe answer is 4.\n=== Context End ===" in teacher


def test_the_template_has_no_thinking_switch():
    """enable_thinking is accepted and ignored, so the launcher must refuse --thinking for Olmo-3."""
    renders = [
        _tokenizer().apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=flag)
        for flag in (False, True)
    ]
    assert renders[0] == renders[1] and "enable_thinking" not in TEMPLATE


def test_both_end_of_turn_ids_stop_and_anchor(tmp_path):
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [100265, 100257]}))
    stop_token_ids.cache_clear()
    assert stop_token_ids(str(tmp_path), 100257) == (100257, 100265)
    assert stop_token_ids(str(tmp_path), None) == (100257, 100265)


@pytest.mark.parametrize("terminator", ["", "<|im_end|>", "<|endoftext|>"])
def test_grading_ignores_either_terminator(terminator):
    assert grade_math_response("17 * 23 = 391, so the answer is \\boxed{391}." + terminator, "391")


@pytest.mark.skipif("OLMO3_CHECKPOINT" not in os.environ, reason="set OLMO3_CHECKPOINT to a local Olmo-3 checkout")
def test_published_tokenizer_matches_the_fixture_and_keeps_pad_out_of_prefixes():
    tokenizer = transformers.AutoTokenizer.from_pretrained(os.environ["OLMO3_CHECKPOINT"])
    assert tokenizer.chat_template == TEMPLATE
    prefixes = make_study_prefixes(tokenizer, problem="2+2?", context="The answer is 4.")
    assert tokenizer.pad_token_id not in prefixes.student_ids + prefixes.teacher_ids
    assert tokenizer.decode(prefixes.student_ids[-4:]).endswith("<|im_start|>assistant\n")
