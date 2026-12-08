# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# The LoRA, loss, merge and safetensors tests are ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4):
# tests/test_e2_qat_stage2.py (test_lora_linear_adds_the_scaled_product, test_add_lora_starts_at_the_base_...,
# test_merged_checkpoint_is_the_adapted_model, test_write_safetensors_is_read_back, test_batch_loss_...,
# test_capped_cross_entropy_by_hand, test_micro_batches_..., test_learning_rate_schedule), on a tiny Gemma 3 instead
# of a tiny Gemma 4. Relicensed from GPL-3.0-only to Apache-2.0 by the copyright holder (docs/provenance.md). The
# record half of test_micro_batches_and_records is replaced by the span tests below (examples have spans now).
"""Stage 1's examples, trainer and export (ko_suda/sft.py, train.py, export.py, rollouts.py)."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sentencepiece")
transformers = pytest.importorskip("transformers")

from ko_suda import rollouts, sft  # noqa: E402
from ko_suda.dialogue import system_text  # noqa: E402
from ko_suda.export import merge_checkpoint, write_safetensors  # noqa: E402
from ko_suda.prompting import chat_messages, gemma_prompt  # noqa: E402
from ko_suda.train import (  # noqa: E402
    EpochStream,
    LoRALinear,
    SFTConfig,
    SFTTrainer,
    add_lora,
    batch_loss,
    capped_cross_entropy,
    deltas,
    lora_state,
    micro_batches,
    train_adapter,
)

PAIRS = [{"user": f"야 오늘 {i}번째 얘기야", "buddy": f"오 {i}번째라니 벌써? 재밌겠다 ㅋㅋ"} for i in range(11)]
ROOT = Path(__file__).resolve().parent.parent


def tiny_causal(seed: int = 0):
    torch.manual_seed(seed)
    config = transformers.Gemma3TextConfig(
        vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, max_position_embeddings=256, sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"], query_pre_attn_scalar=16,
        bos_token_id=2, eos_token_id=1, pad_token_id=0)
    model = transformers.Gemma3ForCausalLM(config)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 0.1)
    return model.eval()


def _randomize_lora(model, scale: float = 0.05, seed: int = 1) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.copy_(torch.randn(m.lora_b.shape, generator=generator) * scale)


# --- the examples ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pieces(tiny_models: dict[str, str]) -> sft.Pieces:
    return sft.Pieces(Path(tiny_models["qat"]) / "tokenizer.model")


def reference_ids(text: str, pieces: sft.Pieces) -> list[int]:
    """A prompt's ids as the engine tokenises it: the special tokens by name, each stretch between them alone."""
    special = {"<bos>": pieces.bos, "<start_of_turn>": pieces.start, "<end_of_turn>": pieces.end}
    ids: list[int] = []
    for part in re.split("(<bos>|<start_of_turn>|<end_of_turn>)", text):
        if part in special:
            ids.append(special[part])
        elif part:
            ids.extend(pieces.processor.EncodeAsIds(part))
    return ids


def test_an_example_is_the_prompt_the_engine_writes_and_the_replies(pieces: sft.Pieces) -> None:
    system = system_text("너는 친구야.", ["이름은 민지"])
    built = sft.example(PAIRS, system, pieces, first=2, last=7, score_from=4)
    assert built["ids"][0] == pieces.bos and len(built["spans"]) == 3
    for (begin, end), turn in zip(built["spans"], (4, 5, 6), strict=True):
        history = [(p["user"], p["buddy"]) for p in PAIRS[2:turn]] + [(PAIRS[turn]["user"], None)]
        prompt = gemma_prompt(chat_messages(system, history), bos="<bos>")
        assert built["ids"][:begin] == reference_ids(prompt, pieces)          # what precedes the reply
        assert built["ids"][end - 1] == pieces.end                             # the reply ends the turn
        assert pieces.processor.DecodeIds(built["ids"][begin:end - 1]) == PAIRS[turn]["buddy"]
        assert sft.prompt_ids(PAIRS, system, pieces, 2, turn + 1) == built["ids"][:begin]
    whole = gemma_prompt(chat_messages(system, [(p["user"], p["buddy"]) for p in PAIRS[2:7]]),
                         add_generation_prompt=False, bos="<bos>")
    assert pieces.processor.DecodeIds(built["ids"]) == whole.replace("<bos>", "").replace("<start_of_turn>", "") \
        .replace("<end_of_turn>", "")
    assert sft.example(PAIRS[:2], None, pieces)["spans"][0][0] == len(reference_ids(
        gemma_prompt(chat_messages(None, [(PAIRS[0]["user"], None)]), bos="<bos>"), pieces))


def test_an_example_with_an_empty_slot_is_the_prompt_the_engine_writes(pieces: sft.Pieces) -> None:
    system = system_text("너는 친구야.", [], empty_slot=True)
    built = sft.example(PAIRS, system, pieces)
    assert len(built["spans"]) == len(PAIRS)
    for (begin, _), turn in zip(built["spans"], range(len(PAIRS)), strict=True):
        history = [(p["user"], p["buddy"]) for p in PAIRS[:turn]] + [(PAIRS[turn]["user"], None)]
        assert built["ids"][:begin] == reference_ids(gemma_prompt(chat_messages(system, history), bos="<bos>"), pieces)


def test_whole_dialogues_are_one_example_from_the_first_turn() -> None:
    for turns in range(6, 13):
        assert sft.windows(turns, random.Random(0), "whole") == [(0, turns, 0)]
    with pytest.raises(ValueError, match="unknown policy"):
        sft.windows(8, random.Random(0), "sliding")


def test_windows_score_every_reply_once() -> None:
    for turns in range(6, 13):
        for seed in range(40):
            parts = sft.windows(turns, random.Random(seed))
            scored = [i for first, last, score_from in parts for i in range(max(first, score_from), last)]
            assert sorted(scored) == list(range(turns))
            assert all(6 <= last - first <= 10 or (first, last) == (0, turns) for first, last, _ in parts)
            assert parts[0][0] == 0 and (len(parts) == 1 or parts[1][1] == turns)
    assert {len(sft.windows(12, random.Random(seed))) for seed in range(40)} == {2}
    assert {len(sft.windows(6, random.Random(seed))) for seed in range(40)} == {1}
    share = sum(sft.is_heldout(n) for n in range(20_000)) / 20_000
    assert abs(share - 0.03) < 0.005 and sft.is_heldout(7) == sft.is_heldout(7)


def test_build_writes_the_examples(tmp_path: Path, tiny_models: dict[str, str]) -> None:
    persona = {"banmal": "너는 친구야.", "jondaemal": "당신은 말동무예요."}
    kept = [{"number": n, "spec": {"register": "banmal" if n % 3 else "jondaemal", "facts": ["이름은 민지"] * (n % 2)},
             "pairs": PAIRS[:6 + n % 6]} for n in range(60)]
    info = sft.build(kept, Path(tiny_models["qat"]) / "tokenizer.model", persona, tmp_path, heldout_per_mille=200)
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    held = [json.loads(line) for line in (tmp_path / "heldout.jsonl").read_text().splitlines()]
    assert info["train"]["examples"] == len(rows) and info["heldout"]["examples"] == len(held) > 0
    assert {r["number"] for r in held} == {n for n in range(60) if sft.is_heldout(n, 200)}
    assert not {r["number"] for r in rows} & {r["number"] for r in held}
    by_number: dict[int, int] = {}
    for row in [*rows, *held]:
        by_number[row["number"]] = by_number.get(row["number"], 0) + len(row["spans"])
        assert all(0 < a < b <= len(row["ids"]) for a, b in row["spans"])
    assert by_number == {d["number"]: len(d["pairs"]) for d in kept}            # every reply scored once
    assert info["train"]["scored_tokens"] == sum(b - a for r in rows for a, b in r["spans"])
    assert (info["policy"], info["empty_slot"]) == ("windows", False)


def test_the_whole_policy_scores_the_same_replies(tmp_path: Path, tiny_models: dict[str, str]) -> None:
    """Stage 1.1's builder: one example per dialogue, from its first turn, the empty slot written out; the same
    held-out dialogues and the same scored replies as Stage 1's windows, each once."""
    persona = {"banmal": "너는 친구야.", "jondaemal": "당신은 말동무예요."}
    kept = [{"number": n, "spec": {"register": "banmal" if n % 3 else "jondaemal", "facts": ["이름은 민지"] * (n % 2)},
             "pairs": PAIRS[:6 + n % 6]} for n in range(60)]
    tokenizer = Path(tiny_models["qat"]) / "tokenizer.model"
    sft.build(kept, tokenizer, persona, tmp_path / "v10", heldout_per_mille=200)
    info = sft.build(kept, tokenizer, persona, tmp_path / "v11", heldout_per_mille=200, policy="whole",
                     empty_slot=True)

    def replies(path: Path) -> dict[tuple[int, str], list[list[int]]]:
        found: dict[tuple[int, str], list[list[int]]] = {}
        for split in ("train", "heldout"):
            for row in (json.loads(line) for line in (path / f"{split}.jsonl").read_text().splitlines()):
                found.setdefault((row["number"], split), []).extend(row["ids"][a:b] for a, b in row["spans"])
        return found

    old, new = replies(tmp_path / "v10"), replies(tmp_path / "v11")
    assert set(old) == set(new) and all(sorted(old[key]) == sorted(new[key]) for key in old)
    rows = [json.loads(line) for line in (tmp_path / "v11" / "train.jsonl").read_text().splitlines()]
    assert all(row["first"] == 0 and row["score_from"] == 0 and row["last"] == len(kept[row["number"]]["pairs"])
               for row in rows)
    assert info["train"]["examples"] == info["train"]["dialogues"] and (info["policy"], info["empty_slot"]) == \
        ("whole", True)
    empty = system_text(persona["banmal"], [], empty_slot=True)
    plain = [r for r in rows if not kept[r["number"]]["spec"]["facts"] and kept[r["number"]]["spec"]["register"] ==
             "banmal"]
    assert plain and all(sft.Pieces(tokenizer).processor.DecodeIds(r["ids"]).count(empty) == 1 for r in plain)


# --- LoRA and the loss (ported) --------------------------------------------------------------------------------------

def test_lora_linear_adds_the_scaled_product() -> None:
    torch.manual_seed(0)
    base = torch.nn.Linear(5, 3)
    layer = LoRALinear(base, rank=2, alpha=6.0, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        layer.lora_b.copy_(torch.randn(3, 2))
    x = torch.randn(4, 5)
    w, b = base.weight.double(), base.bias.double()
    a, bb = layer.lora_a.double(), layer.lora_b.double()
    expected = x.double() @ w.t() + b + 3.0 * (x.double() @ a.t()) @ bb.t()
    torch.testing.assert_close(layer(x).double(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(layer.delta().double(), 3.0 * bb @ a, rtol=1e-5, atol=1e-6)


def test_add_lora_starts_at_the_base_and_trains_only_the_factors() -> None:
    model = tiny_causal()
    ids = torch.randint(3, 96, (2, 11))
    before = model(input_ids=ids).logits
    names = add_lora(model.model, rank=4, alpha=8.0, seed=0)
    torch.testing.assert_close(model(input_ids=ids).logits, before, rtol=0, atol=0)
    assert len(names) == 3 * 7 and {n.rsplit(".", 1)[-1] for n in names} == {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trained and all(n.endswith(("lora_a", "lora_b")) for n in trained)


def test_merged_checkpoint_is_the_adapted_model(tmp_path: Path) -> None:
    model = tiny_causal()
    model.save_pretrained(tmp_path / "base")
    adapted = copy.deepcopy(model)
    add_lora(adapted.model, rank=4, alpha=8.0, seed=0)
    _randomize_lora(adapted)
    state = lora_state(adapted.model)
    info = merge_checkpoint(tmp_path / "base", state, tmp_path / "merged")
    assert info["merged"] == len(state["layers"]) == 21 and (tmp_path / "merged" / "config.json").exists()
    merged = transformers.Gemma3ForCausalLM.from_pretrained(str(tmp_path / "merged"), dtype=torch.float32).eval()
    ids = torch.randint(3, 96, (2, 13))
    torch.testing.assert_close(merged(input_ids=ids).logits, adapted(input_ids=ids).logits, rtol=1e-5, atol=1e-5)
    base_state, merged_state = model.state_dict(), merged.state_dict()
    adapted_keys = {f"model.{n}.weight" for n in state["layers"]}
    for key, value in base_state.items():                      # every other tensor is the base's, bit for bit
        if key not in adapted_keys:
            assert torch.equal(value, merged_state[key]), key
    for name, delta in deltas(state).items():
        key = f"model.{name}.weight"
        torch.testing.assert_close(merged_state[key], base_state[key] + delta, rtol=1e-6, atol=1e-7)


def test_write_safetensors_is_read_back(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import load_file

    torch.manual_seed(0)
    tensors = {"a": torch.randn(3, 5, dtype=torch.bfloat16), "b": torch.randn(7), "c": torch.arange(6).reshape(2, 3),
               "d": torch.randn(2, 2, dtype=torch.float16)}
    dtypes = {"a": "BF16", "b": "F32", "c": "I64", "d": "F16"}
    header = {k: {"dtype": dtypes[k], "shape": list(v.shape)} for k, v in tensors.items()}
    write_safetensors(tmp_path / "x.safetensors", list(tensors), header, tensors.__getitem__, {"format": "pt"})
    back = load_file(str(tmp_path / "x.safetensors"))
    assert set(back) == set(tensors) and all(torch.equal(back[k], v) for k, v in tensors.items())
    with safe_open(str(tmp_path / "x.safetensors"), "pt") as handle:
        assert handle.metadata() == {"format": "pt"}


def test_batch_loss_is_the_models_cross_entropy_on_the_spans() -> None:
    model = tiny_causal()
    ids = torch.randint(3, 96, (2, 12))
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, 9:] = False
    ids[1, 9:] = 0
    scored = torch.zeros(2, 12, dtype=torch.bool)
    scored[0, 3:5] = True                                     # two spans in the first example
    scored[0, 8:12] = True
    scored[1, 4:9] = True
    total, n = batch_loss(model, ids, valid, scored, chunk=3)
    logits = model(input_ids=ids, attention_mask=valid.long()).logits.double()
    expected, count = 0.0, 0
    for b in range(2):
        for t in range(1, 12):
            if scored[b, t]:
                expected -= float(torch.log_softmax(logits[b, t - 1], -1)[ids[b, t]].detach())
                count += 1
    assert n == count == 11
    assert float(total.detach()) == pytest.approx(expected, rel=1e-5)


def test_capped_cross_entropy_by_hand() -> None:
    torch.manual_seed(0)
    hidden, weight = torch.randn(7, 5) * 3, torch.randn(11, 5) * 3
    targets = torch.randint(0, 11, (7,))
    logits = hidden.double() @ weight.double().t()
    capped = 4.0 * torch.tanh(logits / 4.0)
    for cap, reference in ((4.0, capped), (None, logits)):
        expected = float(torch.nn.functional.cross_entropy(reference, targets, reduction="sum"))
        assert float(capped_cross_entropy(hidden, weight, targets, cap, chunk=2)) == pytest.approx(expected, rel=1e-5)


def _rows() -> list[dict]:
    return [{"ids": list(range(3, 9 + 3 * i)), "spans": [[2, 4], [5 + i, 6 + 3 * i]], "register": "banmal"}
            for i in range(5)]


def test_micro_batches_give_the_batchs_gradient(tmp_path: Path) -> None:
    assert micro_batches([5, 5, 10, 3], 12) == [[0, 1], [2], [3]] and micro_batches([20], 12) == [[0]]
    model = tiny_causal()
    add_lora(model.model, rank=4, alpha=8.0, seed=0)
    _randomize_lora(model)
    model = model.double()
    rows = _rows()
    grads = []
    for micro in (4_096, 12):
        trainer = SFTTrainer(SFTConfig(steps=10, micro_tokens=micro), copy.deepcopy(model), rows, [], 0,
                             tmp_path / f"m{micro}", torch.device("cpu"))
        total = sum(b - a for r in rows for a, b in r["spans"])
        trainer.optimizer.zero_grad()
        trainer._forward(rows, total)
        grads.append([p.grad.clone() for p in trainer.parameters])
    scale = max(float(g.abs().max()) for g in grads[0])
    assert scale > 0
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6 * scale)


def test_learning_rate_schedule() -> None:
    cfg = SFTConfig(steps=100, lr=1e-3, warmup_fraction=0.1)
    assert cfg.learning_rate(0) == pytest.approx(1e-4) and cfg.learning_rate(9) == pytest.approx(1e-3)
    assert cfg.learning_rate(10) == pytest.approx(1e-3)
    assert cfg.learning_rate(55) == pytest.approx(1e-3 * 0.5 * (1 + math.cos(math.pi * 45 / 90)))
    assert cfg.learning_rate(100) == pytest.approx(0.0, abs=1e-12)


def test_epoch_stream_covers_every_example_and_resumes() -> None:
    stream = EpochStream(list(range(7)), seed=3)
    first = stream.take(7)
    assert sorted(first) == list(range(7)) and sorted(stream.take(7)) == list(range(7))
    other = EpochStream(list(range(7)), seed=3)
    other.take(5)
    resumed = EpochStream(list(range(7)), seed=3, state=other.state())
    assert resumed.take(9) == other.take(9)
    assert EpochStream(list(range(7)), seed=4).take(7) != first


def test_training_lowers_the_loss_and_resumes(tmp_path: Path, tiny_models: dict[str, str]) -> None:
    persona = {"banmal": "너는 친구야.", "jondaemal": "당신은 말동무예요."}
    kept = [{"number": n, "spec": {"register": "banmal", "facts": []}, "pairs": PAIRS[:6]} for n in range(48)]
    sft.build(kept, Path(tiny_models["qat"]) / "tokenizer.model", persona, tmp_path / "data", heldout_per_mille=200)
    settings = dict(device="cpu", dtype="float32", rank=4, alpha=8.0, batch=8, lr=5e-3, log_every=5, save_every=5)
    info = train_adapter(Path(tiny_models["qat"]), tmp_path / "data", tmp_path / "run", epochs=6.0, **settings)
    assert info["step"] == info["config"]["steps"] == math.ceil(6.0 * info["examples"] / 8)
    assert info["heldout_nll_last"] < info["heldout_nll_first"] - 0.05          # the same six turns, learnt
    state = torch.load(tmp_path / "run" / "adapter.pt", weights_only=False)
    assert state["rank"] == 4 and len(state["layers"]) == info["adapted"] == 28
    assert any(float(layer["b"].abs().max()) > 0 for layer in state["layers"].values())
    again = train_adapter(Path(tiny_models["qat"]), tmp_path / "data", tmp_path / "run", epochs=6.0, **settings)
    assert again["step"] == info["step"] and again["minutes"] < info["minutes"] + 1     # resumed at its last step
    with pytest.raises(SystemExit):
        train_adapter(Path(tiny_models["qat"]), tmp_path / "data", tmp_path / "run", epochs=6.0,
                      **{**settings, "rank": 8})


def test_a_restarted_run_logs_each_step_once(tmp_path: Path, tiny_models: dict[str, str]) -> None:
    """The pilot's first train stopped after logging its step-0 evaluation, before any save: the restart logs that
    evaluation again, so the earlier row goes. A resumed run drops the rows logged after its last save."""
    persona = {"banmal": "너는 친구야.", "jondaemal": "당신은 말동무예요."}
    kept = [{"number": n, "spec": {"register": "banmal", "facts": []}, "pairs": PAIRS[:4]} for n in range(16)]
    sft.build(kept, Path(tiny_models["qat"]) / "tokenizer.model", persona, tmp_path / "data", heldout_per_mille=200)
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text(json.dumps({"step": 0, "kind": "eval", "nll_all": 99.0}) + "\n")
    settings = dict(device="cpu", dtype="float32", rank=4, alpha=8.0, batch=4, lr=5e-3, log_every=2, save_every=2)
    info = train_adapter(Path(tiny_models["qat"]), tmp_path / "data", run, epochs=1.0, **settings)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    keys = [(row["step"], row["kind"]) for row in rows]
    assert len(keys) == len(set(keys)) and keys[0] == (0, "eval") and rows[0]["nll_all"] != 99.0
    assert keys[-1][0] == info["step"] == info["config"]["steps"] >= 2
    with open(run / "metrics.jsonl", "a", encoding="utf-8") as handle:          # logged after the last save
        handle.write(json.dumps({"step": info["step"] + 1, "kind": "train", "loss": 1.0}) + "\n")
    train_adapter(Path(tiny_models["qat"]), tmp_path / "data", run, epochs=1.0, **settings)
    assert [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()] == rows


# What the pilot's first train did (7 December 2026), on CPU: transformers 5.26 kernelizes every model it loads, and
# again when ``train()`` changes the mode, then for the device the model is on. On the L4 that fetched
# ``kernels-community/rotary`` v2 from the Hub, offline. Here the kernelization is pointed at ``xpu``, a device of
# the same mapping entry that needs no driver, so the same fetch is attempted without a GPU.
KERNEL_PROBE = """
import json, sys
import torch, transformers
import transformers.integrations.hub_kernels as hub
from ko_suda.train import load_student

calls = []
original = hub._kernels_kernelize
def counted(*args, **kwargs):
    calls.append(str(kwargs.get("device")))
    return original(*args, **kwargs)
hub._kernels_kernelize = counted

out = {}
stock = transformers.AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32)
out["stock_use_kernels"] = stock.use_kernels
stock._kernels_device = "xpu"
try:
    stock.train()
    out["stock_error"] = None
except ValueError as error:
    out["stock_error"] = str(error)
out["stock_calls"], calls[:] = list(calls), []
model = load_student(sys.argv[1], "float32", torch.device("cpu"))
model._kernels_device = "xpu"
for mode in (True, False, True):
    model.train(mode)
ids = torch.tensor([[2, 5, 6, 7]])
model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
out.update(calls=calls, use_kernels=model.use_kernels, attention=model.config._attn_implementation)
print(json.dumps(out))
"""


def test_the_student_loads_without_hub_kernels(tmp_path: Path, tiny_models: dict[str, str]) -> None:
    """``load_student`` never kernelizes, even with ``USE_HUB_KERNELS`` unset and the model switched between
    training and inference; loaded the stock way, the same checkpoint fails as the pilot did, offline."""
    env = {k: v for k, v in os.environ.items() if k not in ("USE_HUB_KERNELS", "PYTHONPATH")}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=str(tmp_path / "hf"),
               HF_HUB_CACHE=str(tmp_path / "hf" / "hub"))
    done = subprocess.run([sys.executable, "-c", KERNEL_PROBE, tiny_models["qat"]], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["stock_use_kernels"] is True and out["stock_calls"] == ["cpu", "xpu"]
    assert out["stock_error"] is not None and "Version 2 of 'kernels-community/rotary' is not available in the " \
        "local cache and Hugging Face Hub is in offline mode" in out["stock_error"]
    assert out["calls"] == [] and out["use_kernels"] is False and out["attention"] == "sdpa"


# --- the resumable writer --------------------------------------------------------------------------------------------

def test_write_numbers_resumes_and_records_failures(tmp_path: Path) -> None:
    calls: list[int] = []

    def work(number: int) -> dict:
        calls.append(number)
        if number == 5:
            raise RuntimeError("no answer")
        return {"number": number, "text": f"t{number}", "tokens": 10, "prompt_tokens": 3}

    counts = rollouts.write_numbers(tmp_path, range(8), work, workers=3, chunk=3)
    assert counts == {"asked": 8, "finished": 7, "failed": 1} and calls.count(5) == 2      # tried twice
    assert rollouts.done_numbers(tmp_path) == {0, 1, 2, 3, 4, 6, 7}
    assert [r["number"] for r in rollouts.read_records(tmp_path)] == [0, 1, 2, 3, 4, 6, 7]
    metas = sorted(tmp_path.glob("chunk-*.json"))
    assert len(metas) == 3 and sum(json.loads(m.read_text())["records"] for m in metas) == 7
    assert rollouts.spent_seconds(tmp_path) == pytest.approx(sum(json.loads(m.read_text())["seconds"] for m in metas))
    assert json.loads((tmp_path / "failed.jsonl").read_text())["number"] == 5
    (tmp_path / "chunk-00009.jsonl").write_text('{"number": 99}\n')                      # a chunk without its metadata
    calls.clear()
    counts = rollouts.write_numbers(tmp_path, range(10), lambda n: {"number": n, "tokens": 1}, workers=2, chunk=4)
    assert counts == {"asked": 3, "finished": 3, "failed": 0}
    assert rollouts.done_numbers(tmp_path) == set(range(10))
