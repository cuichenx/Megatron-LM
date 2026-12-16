# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/6fcffa933af54c7593dbe28dff9da06642e8549b/tests/unit_tests/models/deepseek/test_deepseek_v4_chat.py
# Source license: Apache-2.0.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

from __future__ import annotations

import pickle
from typing import Any

import pytest

from megatron.bridge.data.conversation_processing import (
    get_processor_tokenizer,
    tokenize_chat_example,
)
from megatron.bridge.models.deepseek.deepseek_v4.encoding_v4 import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    THINKING_END_TOKEN,
    THINKING_START_TOKEN,
    USER_TOKEN,
)
from megatron.bridge.models.deepseek.deepseek_v4.tokenizer import DeepSeekV4Tokenizer


class _DeepSeekV4CharacterTokenizer:
    name_or_path = "deepseek-ai/DeepSeek-V4-Flash"
    pad_token_id = 0
    pad_token = "<pad>"
    eos_token_id = 1
    truncation_side = "right"
    added_tokens_decoder: dict[int, Any] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) for character in text]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}


def _decode_character_ids(input_ids: list[int]) -> str:
    return "".join(chr(token_id) for token_id in input_ids if token_id != 0)


def test_wrapper_native_boundaries_preserve_reasoning_and_quoted_role_tokens():
    tokenizer = DeepSeekV4Tokenizer(_DeepSeekV4CharacterTokenizer(), thinking_mode="thinking")
    row = {
        "conversation": [
            {"role": "user", "content": f"Quote {ASSISTANT_TOKEN} here."},
            {"role": "assistant", "content": "Answer.", "thinking": "Reason."},
        ]
    }
    expected_prompt = f"{BOS_TOKEN}{USER_TOKEN}Quote {ASSISTANT_TOKEN} here.{ASSISTANT_TOKEN}{THINKING_START_TOKEN}"
    expected_answer = f"Reason.{THINKING_END_TOKEN}Answer.{EOS_TOKEN}"
    tokenized = tokenize_chat_example(row, tokenizer, return_final_assistant_start=True)
    assert _decode_character_ids(tokenized.input_ids.tolist()) == expected_prompt + expected_answer
    assert (
        _decode_character_ids(tokenized.input_ids[tokenized.assistant_mask].tolist())
        == THINKING_START_TOKEN + expected_answer
    )
    assert tokenized.final_assistant_start == len(expected_prompt)
    turns = list(row["conversation"])
    turns.insert(1, {"role": "latest_reminder", "content": "Secret reminder."})
    turn = tokenize_chat_example(
        turns, tokenizer, return_final_assistant_start=True, final_assistant_span="turn"
    )
    assert (
        _decode_character_ids(turn.input_ids[turn.final_assistant_start :].tolist())
        == expected_answer
    )
    assert "reasoning_content" not in row["conversation"][-1]

    messages = [{"role": "user", "content": f"Quote {ASSISTANT_TOKEN} here."}]
    assert (
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        == expected_prompt
    )
    with pytest.raises(ValueError, match="conflicts"):
        tokenize_chat_example(dict(row, chat_template_kwargs={"enable_thinking": False}), tokenizer)


@pytest.mark.parametrize("side", ["left", "right"])
def test_wrapper_fast_batch_padding_truncation_and_tensor_results(side):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    from megatron.bridge.data.builders.direct_hf_sft import normalize_direct_hf_sft_processor

    vocab = {piece: i for i, piece in enumerate(["<pad>", "<unk>", *sorted(set("Shortlonger."))])}
    backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.add_special_tokens(
        [BOS_TOKEN, EOS_TOKEN, ASSISTANT_TOKEN, USER_TOKEN, THINKING_END_TOKEN]
    )
    hf = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS_TOKEN, unk_token="<unk>")
    wrapper = DeepSeekV4Tokenizer(hf, thinking_mode="chat")
    assert hf.pad_token_id is None
    normalize_direct_hf_sft_processor(wrapper)
    assert wrapper.pad_token_id == hf.pad_token_id == hf.eos_token_id
    wrapper.pad_token_id = hf.convert_tokens_to_ids("<pad>")
    assert hf.pad_token == "<pad>"
    wrapper.pad_token = EOS_TOKEN
    wrapper.padding_side = wrapper.truncation_side = side
    restored = pickle.loads(pickle.dumps(wrapper))
    assert get_processor_tokenizer(restored) is restored
    assert restored.padding_side == restored.truncation_side == side

    examples = [
        [{"role": "user", "content": "Short"}, {"role": "assistant", "content": reply}]
        for reply in ("S", "longer.")
    ]
    aligned = dict(return_assistant_tokens_mask=True, return_assistant_boundaries=True)
    full = [wrapper.apply_chat_template(messages, **aligned) for messages in examples]
    limit = len(full[1]["input_ids"]) - 1
    batch = restored.apply_chat_template(
        examples, padding=True, truncation=True, max_length=limit, return_tensors="pt", **aligned
    )
    assert batch["input_ids"].shape == batch["assistant_masks"].shape == (2, limit)
    for i, row in enumerate(full):
        visible = batch["attention_mask"][i].bool()
        ids = wrapper.apply_chat_template(examples[i], return_dict=False)
        assert (
            ids
            == row["input_ids"]
            == hf.encode(
                wrapper.apply_chat_template(examples[i], tokenize=False), add_special_tokens=False
            )
        )
        keep = slice(-limit, None) if side == "left" else slice(0, limit)
        assert batch["input_ids"][i, visible].tolist() == ids[keep]
        assert batch["assistant_masks"][i, visible].tolist() == row["assistant_masks"][keep]
        assert not batch["assistant_masks"][i, ~visible].any()
        assert (batch["input_ids"][i, ~visible] == hf.eos_token_id).all()
        shift = limit - len(ids) if side == "left" else 0
        for key in ("final_assistant_start", "last_assistant_start"):
            assert batch[key][i].item() == max(0, min(limit, row[key] + shift))


def test_configured_formats_get_distinct_managed_packs(monkeypatch):
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig, _packing_fingerprint
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.training import vocab_utils
    from megatron.training.config.training_config import TokenizerConfig

    class Vocabulary(_DeepSeekV4CharacterTokenizer):
        def __len__(self):
            return 129280

        def convert_tokens_to_ids(self, token):
            assert token == ASSISTANT_TOKEN
            return 128804

    hf = Vocabulary()
    monkeypatch.setattr(vocab_utils, "build_tokenizer", lambda config: hf)
    config = TokenizerConfig(tokenizer_type="HuggingFaceTokenizer", pad_vocab_size=False)
    dataset = GPTSFTDatasetConfig(seq_length=1024, preprocessing=ChatSFTPreprocessingConfig())
    plain = vocab_utils.build_tokenizer_and_pad_vocab_size(config)
    assert plain is hf
    fingerprints = {_packing_fingerprint(dataset, {}, plain)}
    for mode in ("chat", "thinking"):
        config.sft_tokenizer_prompt_format = f"deepseek-v4-{mode}"
        wrapped = vocab_utils.build_tokenizer_and_pad_vocab_size(config)
        assert isinstance(wrapped, DeepSeekV4Tokenizer) and wrapped.thinking_mode == mode
        fingerprints.add(_packing_fingerprint(dataset, {}, wrapped))
    assert len(fingerprints) == 3


def test_shared_chat_accepts_assistant_tool_calls_without_content():
    wrapper = DeepSeekV4Tokenizer(_DeepSeekV4CharacterTokenizer(), thinking_mode="chat")
    turns = [
        {"role": "user", "content": "Get the weather."},
        {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": {}}}],
        },
    ]
    actual = tokenize_chat_example(turns, wrapper)
    expected = tokenize_chat_example([turns[0], {**turns[1], "content": ""}], wrapper)
    assert actual.input_ids.tolist() == expected.input_ids.tolist()
    assert actual.assistant_mask.tolist() == expected.assistant_mask.tolist()
    assert "weather" in _decode_character_ids(actual.input_ids[actual.assistant_mask].tolist())
