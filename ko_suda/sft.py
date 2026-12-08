# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1's training examples (docs/stage1.md, Section 6): a kept dialogue as token ids in Gemma 3's chat format,
with the spans the loss is taken on.

**Tokens.** A prompt is built piece by piece as the engine meets it: ``<bos>``; for every turn
``<start_of_turn>``, the tokens of ``"user\\n" + text`` (the first user turn of the example starts with the system
message and a blank line), ``<end_of_turn>``, the tokens of ``"\\n"``, ``<start_of_turn>``, the tokens of
``"model\\n"``; then the reply's own tokens, ``<end_of_turn>`` and ``"\\n"``. The tokenizer is the checkpoint's
SentencePiece model (``tokenizer.model``), which Stage 0 compared with the engine's. A **span** is a reply's tokens
with the ``<end_of_turn>`` that ends it: what the model must produce after a prompt that ends with ``model\\n``.

**Windows** (``windows``), by policy. ``"windows"`` (Stage 1): the app keeps the last 6 to 10 turns of a
conversation. A dialogue of n turns draws a window size w from 6 to 10: if n is at most w it is one example, every
reply scored; otherwise it is two, its first w turns (all scored) and its last w turns (only the replies after turn
w scored, so every reply is scored once), the second starting in the middle of the conversation as the app's prompt
will. A reply of the second window that refers back to a turn before it is trained without that turn
(``docs/stage1_1.md``). ``"whole"`` (Stage 1.1): every dialogue is one example from its first turn, every reply
scored once with its whole history. The system message, the persona and the memory slot, heads every example.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ko_suda.common import write_json, write_jsonl
from ko_suda.dialogue import system_text

__all__ = ["HELDOUT_PER_MILLE", "MAX_TOKENS", "POLICIES", "WINDOW", "Pieces", "build", "example", "is_heldout",
           "prompt_ids", "windows"]

WINDOW = (6, 10)
POLICIES = ("windows", "whole")
MAX_TOKENS = 1_536                    # of an example: the app's 2,048 less a reply's budget and a margin
HELDOUT_PER_MILLE = 30
TURN = ("<start_of_turn>", "<end_of_turn>")


class Pieces:
    """The checkpoint's SentencePiece tokenizer and the ids of the chat format's special tokens."""

    def __init__(self, tokenizer_model: Path) -> None:
        import sentencepiece as spm

        self.processor = spm.SentencePieceProcessor()
        self.processor.LoadFromFile(str(tokenizer_model))
        self.bos = int(self.processor.bos_id())
        self.start, self.end = (int(self.processor.PieceToId(piece)) for piece in TURN)
        if self.processor.IdToPiece(self.start) != TURN[0] or self.processor.IdToPiece(self.end) != TURN[1]:
            raise ValueError(f"{tokenizer_model} has no {TURN[0]} and {TURN[1]}")
        self.newline = self.enc("\n")
        self.model_turn = self.enc("model\n")

    def enc(self, text: str) -> list[int]:
        return [int(t) for t in self.processor.EncodeAsIds(text)]


def _user(pieces: Pieces, text: str, system: str | None) -> list[int]:
    prefix = system + "\n\n" if system else ""
    return [pieces.start, *pieces.enc("user\n" + prefix + text.strip()), pieces.end, *pieces.newline,
            pieces.start, *pieces.model_turn]


def example(pairs: Sequence[Mapping[str, str]], system: str | None, pieces: Pieces, first: int = 0,
            last: int | None = None, score_from: int = 0) -> dict[str, Any]:
    """Turns ``first`` to ``last`` (exclusive) of a dialogue as ``{"ids", "spans"}`` (module docstring); the
    replies of the turns from ``score_from`` on are scored."""
    last = len(pairs) if last is None else last
    ids = [pieces.bos]
    spans: list[list[int]] = []
    for index in range(first, last):
        ids += _user(pieces, pairs[index]["user"], system if index == first else None)
        begin = len(ids)
        ids += [*pieces.enc(pairs[index]["buddy"].strip()), pieces.end]
        if index >= score_from:
            spans.append([begin, len(ids)])
        ids += pieces.newline
    return {"ids": ids, "spans": spans}


def prompt_ids(pairs: Sequence[Mapping[str, str]], system: str | None, pieces: Pieces, first: int, last: int
               ) -> list[int]:
    """The prompt of the reply of turn ``last - 1`` in the example of turns ``first`` to ``last``: what the
    engine's ``chat_ids`` must give for the same messages."""
    built = example(pairs, system, pieces, first, last, score_from=last - 1)
    return built["ids"][:built["spans"][0][0]]


def windows(turns: int, rng: random.Random, policy: str = "windows") -> list[tuple[int, int, int]]:
    """``(first, last, score_from)`` of a dialogue's examples under ``policy`` (module docstring)."""
    if policy == "whole":
        return [(0, turns, 0)]
    if policy != "windows":
        raise ValueError(f"unknown policy {policy!r}: one of {POLICIES}")
    size = rng.randint(*WINDOW)
    if turns <= size:
        return [(0, turns, 0)]
    return [(0, size, 0), (turns - size, turns, size)]


def is_heldout(number: int, per_mille: int = HELDOUT_PER_MILLE) -> bool:
    """Whether dialogue ``number`` is held out of training (``per_mille`` of them, by a hash of the number)."""
    return int(hashlib.sha256(f"heldout:{number}".encode()).hexdigest(), 16) % 1000 < per_mille


def build(kept: Sequence[Mapping[str, Any]], tokenizer_model: Path, persona: Mapping[str, str], out: Path,
          seed: int = 0, heldout_per_mille: int = HELDOUT_PER_MILLE, policy: str = "windows",
          empty_slot: bool = False) -> dict[str, Any]:
    """``out/train.jsonl`` and ``out/heldout.jsonl`` from the kept dialogues (``number``, ``spec``, ``pairs``), and
    ``out/sft.json`` with the counts. An example longer than MAX_TOKENS is left out and counted. ``policy`` cuts the
    windows; ``empty_slot`` writes an empty memory slot out (``dialogue.system_text``). The held-out dialogues are
    the same under every policy."""
    pieces = Pieces(tokenizer_model)
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "heldout": []}
    too_long = 0
    for dialogue in kept:
        spec = dialogue["spec"]
        system = system_text(persona[spec["register"]], spec["facts"], empty_slot=empty_slot)
        rng = random.Random(f"ko-suda-sft:{seed}:{dialogue['number']}")
        split = "heldout" if is_heldout(dialogue["number"], heldout_per_mille) else "train"
        for first, last, score_from in windows(len(dialogue["pairs"]), rng, policy):
            built = example(dialogue["pairs"], system, pieces, first, last, score_from)
            if len(built["ids"]) > MAX_TOKENS:
                too_long += 1
                continue
            rows[split].append({"number": dialogue["number"], "register": spec["register"], "first": first,
                                "last": last, "score_from": score_from, **built})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {"dialogues": len(kept), "too_long": too_long, "seed": seed, "max_tokens": MAX_TOKENS,
                            "window": list(WINDOW), "policy": policy, "empty_slot": empty_slot,
                            "tokenizer": str(tokenizer_model), "heldout_per_mille": heldout_per_mille}
    for split, examples in rows.items():
        write_jsonl(out / f"{split}.jsonl", examples)
        scored = sum(b - a for e in examples for a, b in e["spans"])
        info[split] = {"examples": len(examples), "dialogues": len({e["number"] for e in examples}),
                       "tokens": sum(len(e["ids"]) for e in examples), "scored_tokens": scored,
                       "longest": max((len(e["ids"]) for e in examples), default=0)}
    write_json(out / "sft.json", info)
    return info
