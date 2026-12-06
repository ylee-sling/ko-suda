# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# The idea of dry-run stand-ins follows ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4):
# chat_vpa/e2_qat_stage0.py's build_tiny. Rewritten for Gemma 3; Apache-2.0 for ko-suda by the copyright holder's
# authorisation (6 December 2026; docs/provenance.md).
"""The dry run's stand-ins: two tiny Gemma 3 checkpoints with a SentencePiece tokenizer, built here in under a
minute on a CPU, with no download. They check the code and the builds. **No number measured on them says anything
about Gemma 3 1B.**

- The tokenizer is a small SentencePiece BPE model with byte fallback, trained on the repository's own Korean
  probes, in Gemma's layout (``<pad>`` 0, ``<eos>`` 1, ``<bos>`` 2, ``<unk>`` 3, then the two turn markers as
  control symbols), so that llama.cpp's converter reads it the way it reads Gemma's ``tokenizer.model``.
- ``float`` is a 4-block ``Gemma3ForCausalLM`` (hidden size 64: a multiple of Q4_0's block of 32 and not of the
  k-quants' 256, like the real model's 1,152) trained for a few hundred steps on the probes as chat turns, so that
  it writes Korean-looking text and ends its turns: the stop, loop and drift paths of the pipeline all run.
- ``qat`` is the same checkpoint trained a little further: it stands in for Google's QAT checkpoint, a different
  set of weights with the same shapes.

Both are saved with every weight rounded to bfloat16, as the released checkpoints are, so a conversion at BF16
keeps them bit for bit.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ko_suda.common import DATA, read_jsonl
from ko_suda.prompting import STAND_IN_TEMPLATE

__all__ = ["build_tiny", "probe_lines"]

VOCAB = 1024
STEPS, MORE_STEPS = 300, 60
SPECIALS = {"pad": "<pad>", "eos": "<eos>", "bos": "<bos>", "unk": "<unk>"}
TURN = ("<start_of_turn>", "<end_of_turn>")


def probe_lines() -> tuple[list[str], list[str]]:
    """The repository's Korean probes: the casual corpus's lines, and the banter scripts' distinct user turns."""
    casual = [line.strip() for line in (DATA / "probes" / "casual_ko.txt").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    turns = dict.fromkeys(t["text"] for s in read_jsonl(DATA / "probes" / "banter_dev.jsonl") for t in s["turns"])
    return casual, list(turns)


def _tokenizer(out: Path, lines: Sequence[str]) -> Any:
    import sentencepiece as spm

    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "tokenizer-corpus.txt"
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(out / "tokenizer"), model_type="bpe", vocab_size=VOCAB,
        character_coverage=0.98, byte_fallback=True, hard_vocab_limit=False, add_dummy_prefix=False,
        normalization_rule_name="identity", pad_id=0, eos_id=1, bos_id=2, unk_id=3, pad_piece=SPECIALS["pad"],
        eos_piece=SPECIALS["eos"], bos_piece=SPECIALS["bos"], unk_piece=SPECIALS["unk"],
        control_symbols=list(TURN), minloglevel=2)
    corpus.unlink()
    (out / "tokenizer.vocab").unlink()
    processor = spm.SentencePieceProcessor()
    processor.LoadFromFile(str(out / "tokenizer.model"))
    return processor


def _save(model: Any, directory: Path, tokenizer_model: Path) -> None:
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(parameter.to(torch.bfloat16).to(parameter.dtype))
    model.save_pretrained(directory)
    (directory / "tokenizer.model").write_bytes(tokenizer_model.read_bytes())
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": SPECIALS["bos"], "eos_token": SPECIALS["eos"], "pad_token": SPECIALS["pad"],
        "unk_token": SPECIALS["unk"], "add_bos_token": True, "add_eos_token": False,
        "chat_template": STAND_IN_TEMPLATE, "tokenizer_class": "GemmaTokenizer"}, indent=2), encoding="utf-8")
    (directory / "generation_config.json").write_text(json.dumps({
        "bos_token_id": 2, "eos_token_id": [1, 5], "pad_token_id": 0, "do_sample": True, "top_k": 64,
        "top_p": 0.95}, indent=2), encoding="utf-8")


def build_tiny(out: Path, seed: int = 0, steps: int = STEPS, more_steps: int = MORE_STEPS) -> dict[str, str]:
    """The stand-ins under ``out`` (module docstring): ``{"float": dir, "qat": dir}``."""
    import torch
    import transformers

    out = Path(out)
    casual, turns = probe_lines()
    processor = _tokenizer(out / "tokenizer", casual + turns)
    vocab = processor.vocab_size()
    start, end = processor.PieceToId(TURN[0]), processor.PieceToId(TURN[1])
    newline = processor.EncodeAsIds("\n")

    def chat(user: str, reply: str) -> list[int]:
        # The model's turn is encoded in two parts, as the engine meets it: the prompt ends with "model\n" and
        # the reply's tokens follow.
        return ([2, start] + processor.EncodeAsIds("user\n" + user) + [end] + newline
                + [start] + processor.EncodeAsIds("model\n") + processor.EncodeAsIds(reply) + [end] + newline)

    rng = random.Random(seed)
    pairs = [chat(casual[i], casual[i + 1]) for i in range(len(casual) - 1)]
    pairs += [chat(turn, rng.choice(casual)) for turn in turns]
    torch.manual_seed(seed)
    config = transformers.Gemma3TextConfig(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=1, head_dim=16, max_position_embeddings=8192, sliding_window=512,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        query_pre_attn_scalar=16, bos_token_id=2, eos_token_id=1, pad_token_id=0)
    model = transformers.Gemma3ForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    def train(count: int) -> float:
        model.train()
        loss_value = 0.0
        for _ in range(count):
            batch = [pairs[rng.randrange(len(pairs))][:96] for _ in range(16)]
            width = max(len(row) for row in batch)
            ids = torch.tensor([row + [0] * (width - len(row)) for row in batch])
            labels = ids.masked_fill(ids == 0, -100)
            loss = model(input_ids=ids, attention_mask=(ids != 0).long(), labels=labels).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_value = loss.item()
        model.eval()
        return loss_value

    losses = {"float": train(steps)}
    _save(model, out / "float", out / "tokenizer" / "tokenizer.model")
    losses["qat"] = train(more_steps)
    _save(model, out / "qat", out / "tokenizer" / "tokenizer.model")
    (out / "tiny.json").write_text(json.dumps({"vocab": vocab, "pairs": len(pairs), "seed": seed, "steps": steps,
                                                "more_steps": more_steps, "last_loss": losses}, indent=2))
    return {"float": str(out / "float"), "qat": str(out / "qat")}
