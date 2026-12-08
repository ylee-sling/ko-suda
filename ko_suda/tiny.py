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

__all__ = ["build_tiny", "fake_claims", "fake_dialogue", "fake_judgement", "fake_verdict", "probe_lines"]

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


# ---------------------------------------------------------------------------------------------
# Stage 1's dry run: a stand-in for what the teacher writes
# ---------------------------------------------------------------------------------------------

_OPEN_A = ("오", "와", "헐", "아니", "음", "에이", "아하", "어머", "이야", "크", "엥", "오호")
_OPEN_B = ("그건", "진짜", "설마", "역시", "벌써", "이건", "오늘", "방금")
_BODY = {
    "banmal": ("생각보다 큰일은 아닌 것 같아", "나였으면 벌써 포기했을 거야", "그 정도면 꽤 선방한 거지",
               "듣기만 해도 기운이 빠진다", "일단 맛있는 거부터 먹고 생각하자", "그럴 땐 그냥 웃어넘기는 게 최고야",
               "다음에는 내가 옆에서 말려 줄게", "생각만 해도 웃음이 나온다"),
    "jondaemal": ("생각보다 큰일은 아닌 것 같아요", "저였으면 벌써 포기했을 거예요", "그 정도면 꽤 선방한 거예요",
                  "듣기만 해도 기운이 빠져요", "일단 맛있는 거부터 먹고 생각해요", "그럴 땐 그냥 웃어넘기는 게 최고예요",
                  "다음에는 제가 옆에서 말려 줄게요", "생각만 해도 웃음이 나와요"),
}
_TAIL = {
    "banmal": ("그래서 그다음엔 어떻게 됐어?", "넌 지금 기분이 어때?", "오늘은 푹 쉬는 게 좋겠다 ㅋㅋ",
               "나한테 더 자세히 얘기해 봐", "이따가 또 알려 줘", "내일은 좀 낫겠지 ㅎㅎ"),
    "jondaemal": ("그래서 그다음엔 어떻게 됐어요?", "지금 기분은 어때요?", "오늘은 푹 쉬는 게 좋겠어요 ㅎㅎ",
                  "저한테 더 자세히 얘기해 줘요", "이따가 또 알려 줘요", "내일은 좀 낫겠죠 ㅎㅎ"),
}
_USER = ("있잖아 이번 수다 {i}탄 시작한다", "그래서 내가 {i}번이나 다시 해 봤거든", "ㅋㅋ", "근데 {i}번째로 든 생각인데 이게 맞나 싶어",
         "아 몰라 {i}번 더 고민해 볼래", "너는 이런 적 {i}번쯤 있지 않아?", "헐", "어쨌든 {i}탄은 여기까지야")


def fake_dialogue(spec: dict[str, Any]) -> str:
    """What the dry run puts in place of the stand-in teacher's answer: a dialogue of ``spec["turns"]`` turns in
    the asked form, unique to its number. One number in eight of each kind carries a defect that a filter must
    catch: 5 mod 8 a Latin word in a reply, 6 mod 8 the wrong register, 7 mod 8 a line of the development probes
    as a user's turn; 9 mod 16 is not in the asked form at all."""
    number, register, turns = int(spec["number"]), spec["register"], int(spec["turns"])
    ending = "네" if register == "banmal" else "네요"
    lines = ["대화 대본"] if number % 16 == 9 else []
    for i in range(turns):
        opener = (number * 7 + i * 13) % (len(_OPEN_A) * len(_OPEN_B))
        first = f"{_OPEN_A[opener % len(_OPEN_A)]} {_OPEN_B[opener // len(_OPEN_A)]} {number}번 수다의 {i + 1}번째 얘기{ending}."
        body = _BODY[register][(number + i) % len(_BODY[register])]
        tail = _TAIL[register][(number + 2 * i) % len(_TAIL[register])]
        user = _USER[(number + i) % len(_USER)].format(i=number * 12 + i)
        if number % 8 == 5 and i == 1:
            body = "그건 완전 OK 사인이지" if register == "banmal" else "그건 완전 OK 사인이죠"
        if number % 8 == 6 and i == 2:
            body = _BODY["jondaemal" if register == "banmal" else "banmal"][0]
            tail = _TAIL["jondaemal" if register == "banmal" else "banmal"][0]
        if number % 8 == 7 and i == 3:
            user = probe_lines()[0][number % 20]
        lines += [f"U: {user}", f"B: {first} {body}. {tail}"]
    return "\n".join(lines) + "\n"


def fake_judgement(number: int) -> str:
    """The dry run's stand-in for the judge's answer: marks that pass, except one number in eleven."""
    wit = 2 if number % 11 == 3 else 3 + number % 3
    return f"자연스러움={4 + number % 2} 재치={wit} 일관성=5"


# ---------------------------------------------------------------------------------------------
# Stage 2's dry run: a stand-in for what the judge answers
# ---------------------------------------------------------------------------------------------

def fake_verdict(number: int) -> str:
    """The dry run's stand-in for the judge's pairwise answer ``number`` of a set: A, B and a tie in turn; number
    7 of each set is not in the asked form."""
    if number == 7:
        return "둘 다 괜찮은 것 같아"
    return "판정=" + ("A", "B", "같음")[number % 3]


def fake_claims(number: int, turns: int) -> str:
    """The dry run's stand-in for the judge's claims answer ``number`` of a set: none, except that one conversation
    in five has one turn flagged."""
    return f"판정={1 + number % turns}" if number % 5 == 2 else "판정=없음"
