# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_target.py (LoRALinear, add_lora,
# lora_state, load_lora_state, deltas, capped_cross_entropy, batch_loss, micro_batches, SFTConfig, SFTTrainer) and
# chat_vpa/train_e0.py (EpochStream). Relicensed from GPL-3.0-only to Apache-2.0 for ko-suda by the copyright holder
# (6 December 2026; docs/provenance.md). What changed: the model is Gemma 3's text model (``model.model``), an
# example is scored on several spans (the buddy's turns of a dialogue), not one suffix; the horizon is given in
# epochs, not by a timing run; the metrics go to a JSON-lines file.
"""Stage 1's fine-tune (docs/stage1.md, Section 7): LoRA on the student's checkpoint, low in memory.

**LoRA**: rank and alpha on q, k, v, o, gate, up and down of every decoder layer, A a seeded Gaussian, B zero, so
that step 0 is the base; the base frozen in the checkpoint's precision, the factors in float32.

**The loss**: the cross-entropy of the scored tokens (``sft``'s spans: each reply and the ``<end_of_turn>`` that
ends it), over the batch's scored tokens; the logits computed in chunks of rows that are recomputed in the
backward pass, so that no batch's logits over the 262,144-token vocabulary are kept.

**The optimiser**: AdamW (0.9, 0.999) without weight decay, warm-up over 3% of the steps, cosine decay to zero,
gradients clipped at norm 1; a batch of ``batch`` examples run as micro-batches of at most ``micro_tokens`` padded
tokens (halved when memory runs out), each loss divided by the batch's scored tokens, so the gradient is the
batch's. ``last.pt`` is written every ``save_every`` steps and a stopped run resumes from it exactly.

**The code that runs** is the installed torch and transformers only: no layer is replaced by a kernel fetched
from the Hub, and attention is PyTorch's scaled dot-product attention (``load_student``).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ko_suda.common import read_jsonl, utc_now, write_json

__all__ = ["LORA_TARGETS", "EpochStream", "LoRALinear", "SFTConfig", "SFTTrainer", "add_lora", "batch_loss",
           "capped_cross_entropy", "deltas", "load_lora_state", "load_student", "lora_state", "micro_batches",
           "train_adapter"]

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ---------------------------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus (alpha / rank) x B A x, the factors in float32 (B starts at zero)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator) -> None:
        super().__init__()
        self.base = base
        self.rank, self.alpha = rank, alpha
        self.scale = alpha / rank
        device = base.weight.device
        a = torch.randn(rank, base.in_features, generator=generator, dtype=torch.float32) / math.sqrt(base.in_features)
        self.lora_a = nn.Parameter(a.to(device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        update = (x.to(self.lora_a.dtype) @ self.lora_a.t()) @ self.lora_b.t()
        return out + (self.scale * update).to(out.dtype)

    def delta(self) -> Tensor:
        """The update of the base weight that merging adds, in float32."""
        return self.scale * (self.lora_b.detach() @ self.lora_a.detach())


def add_lora(module: nn.Module, targets: Sequence[str] = LORA_TARGETS, rank: int = 16, alpha: float = 32.0,
             seed: int = 0) -> list[str]:
    """Wraps every ``nn.Linear`` under ``module`` whose last name is in ``targets`` (module docstring); returns
    their names, in ``named_modules`` order. Everything else is frozen."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    names = [n for n, m in module.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in targets]
    if not names:
        raise ValueError("no module to adapt")
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha, generator))
    return names


def _adapted(module: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    for name, m in module.named_modules():
        if isinstance(m, LoRALinear):
            yield name, m


def lora_state(module: nn.Module) -> dict[str, Any]:
    """The factors of every adapted matrix, by name, with the rank and alpha."""
    layers = {name: {"a": m.lora_a.detach().cpu(), "b": m.lora_b.detach().cpu()} for name, m in _adapted(module)}
    first = next(iter(_adapted(module)))[1]
    return {"rank": first.rank, "alpha": first.alpha, "layers": layers}


def load_lora_state(module: nn.Module, state: Mapping[str, Any]) -> None:
    adapted = dict(_adapted(module))
    if set(adapted) != set(state["layers"]):
        raise ValueError("the adapter's layers are not this model's")
    with torch.no_grad():
        for name, m in adapted.items():
            m.lora_a.copy_(state["layers"][name]["a"])
            m.lora_b.copy_(state["layers"][name]["b"])


def deltas(state: Mapping[str, Any]) -> dict[str, Tensor]:
    """W' - W of every adapted matrix (float32), from a saved adapter."""
    scale = float(state["alpha"]) / int(state["rank"])
    return {name: scale * (f["b"].float() @ f["a"].float()) for name, f in state["layers"].items()}


# ---------------------------------------------------------------------------------------------
# The loss
# ---------------------------------------------------------------------------------------------

def _capped_nll(hidden: Tensor, weight: Tensor, targets: Tensor, cap: float | None) -> Tensor:
    logits = hidden @ weight.t()
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))     # bfloat16 in, float32 out
    if cap:
        logits = cap * torch.tanh(logits / cap)
    return torch.nn.functional.cross_entropy(logits, targets, reduction="sum")


def capped_cross_entropy(hidden: Tensor, weight: Tensor, targets: Tensor, cap: float | None,
                         chunk: int = 512) -> Tensor:
    """The summed cross-entropy of ``targets`` under the (soft-capped, if ``cap``) logits of ``hidden`` ``[N, D]``
    against the output layer ``weight`` ``[V, D]``, in chunks of rows recomputed in the backward pass."""
    from torch.utils.checkpoint import checkpoint

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk):
        part = slice(start, start + chunk)
        total = total + checkpoint(_capped_nll, hidden[part], weight, targets[part], cap, use_reentrant=False)
    return total


def batch_loss(model: Any, ids: Tensor, valid: Tensor, scored: Tensor, chunk: int = 512) -> tuple[Tensor, int]:
    """The summed cross-entropy of the scored positions of a padded batch (``scored[b, t]``: token t is scored, so
    position t - 1 predicts it) and their number."""
    out = model.model(input_ids=ids, attention_mask=valid.long(), use_cache=False)
    hidden = out.last_hidden_state[:, :-1]
    mask = scored[:, 1:]
    targets = ids[:, 1:][mask]
    if targets.numel() == 0:
        return hidden.new_zeros((), dtype=torch.float32), 0
    cap = getattr(model.config, "final_logit_softcapping", None)
    return capped_cross_entropy(hidden[mask], model.lm_head.weight, targets, cap, chunk), int(targets.numel())


def micro_batches(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Consecutive groups of examples whose padded size (count x longest) stays within ``max_tokens`` (an example
    longer than that is a group of its own)."""
    groups: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i, n in enumerate(lengths):
        if current and max(longest, n) * (len(current) + 1) > max_tokens:
            groups.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, n)
    if current:
        groups.append(current)
    return groups


def scored_tokens(example: Mapping[str, Any]) -> int:
    return sum(b - a for a, b in example["spans"])


def _pad(examples: Sequence[Mapping[str, Any]], pad_id: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    width = max(len(e["ids"]) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    valid = torch.zeros((len(examples), width), dtype=torch.bool)
    scored = torch.zeros((len(examples), width), dtype=torch.bool)
    for row, e in enumerate(examples):
        n = len(e["ids"])
        ids[row, :n] = torch.tensor(e["ids"])
        valid[row, :n] = True
        for a, b in e["spans"]:
            scored[row, a:b] = True
    return ids.to(device), valid.to(device), scored.to(device)


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------

class EpochStream:
    """The examples, epoch after epoch, each epoch a seeded permutation that depends only on the seed, the epoch
    and the number of examples. ``state()``, (epoch, position), resumes it exactly."""

    def __init__(self, examples: Sequence[Any], seed: int, state: Mapping[str, int] | None = None) -> None:
        if not examples:
            raise ValueError("no examples")
        self.examples, self.seed = list(examples), seed
        self.epoch, self.position = (int(state["epoch"]), int(state["position"])) if state else (0, 0)
        self._order = self.permutation(self.epoch)

    def permutation(self, epoch: int) -> list[int]:
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
        return torch.randperm(len(self.examples), generator=generator).tolist()

    def take(self, count: int) -> list[Any]:
        out: list[Any] = []
        while len(out) < count:
            if self.position == len(self._order):
                self.epoch, self.position = self.epoch + 1, 0
                self._order = self.permutation(self.epoch)
            out.append(self.examples[self._order[self.position]])
            self.position += 1
        return out

    def state(self) -> dict[str, int]:
        return {"epoch": self.epoch, "position": self.position}


class SFTConfig:
    """The settings of a run (module docstring); ``steps`` is the horizon."""

    FIELDS = ("steps", "batch", "lr", "warmup_fraction", "grad_clip", "rank", "alpha", "micro_tokens", "seed",
              "chunk", "eval_every", "save_every", "log_every")

    def __init__(self, steps: int, batch: int = 16, lr: float = 2e-4, warmup_fraction: float = 0.03,
                 grad_clip: float = 1.0, rank: int = 16, alpha: float = 32.0, micro_tokens: int = 8_192,
                 seed: int = 0, chunk: int = 512, eval_every: int = 0, save_every: int = 100,
                 log_every: int = 10) -> None:
        self.steps, self.batch, self.lr, self.warmup_fraction = int(steps), int(batch), float(lr), warmup_fraction
        self.grad_clip, self.rank, self.alpha, self.micro_tokens = grad_clip, int(rank), float(alpha), micro_tokens
        self.seed, self.chunk = int(seed), int(chunk)
        self.eval_every = int(eval_every) or max(1, math.ceil(self.steps / 4))
        self.save_every, self.log_every = int(save_every), int(log_every)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.FIELDS}

    def learning_rate(self, step: int) -> float:
        warmup = max(1, round(self.warmup_fraction * self.steps))
        if step < warmup:
            return self.lr * (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, self.steps - warmup))
        return self.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _is_oom(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


class SFTTrainer:
    def __init__(self, cfg: SFTConfig, model: Any, train: Sequence[dict[str, Any]], heldout: Sequence[dict[str, Any]],
                 pad_id: int, run: Path, device: torch.device) -> None:
        self.cfg, self.model, self.heldout, self.pad_id, self.device = cfg, model, list(heldout), pad_id, device
        self.run = Path(run)
        self.run.mkdir(parents=True, exist_ok=True)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=0.0)
        self.stream = EpochStream(list(train), cfg.seed)
        self.step = 0
        self.step_seconds: list[float] = []
        self.micro_tokens = cfg.micro_tokens

    def _forward(self, rows: Sequence[dict[str, Any]], total: int) -> float:
        loss_sum = 0.0
        for group in micro_batches([len(r["ids"]) for r in rows], self.micro_tokens):
            ids, valid, scored = _pad([rows[i] for i in group], self.pad_id, self.device)
            loss, count = batch_loss(self.model, ids, valid, scored, self.cfg.chunk)
            if count:
                (loss / total).backward()
                loss_sum += float(loss.detach())
        return loss_sum

    def train_step(self) -> dict[str, float]:
        rows = self.stream.take(self.cfg.batch)
        total = max(sum(scored_tokens(r) for r in rows), 1)
        for group in self.optimizer.param_groups:
            group["lr"] = self.cfg.learning_rate(self.step)
        self.model.train()
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            try:
                loss_sum = self._forward(rows, total)
                break
            except RuntimeError as error:
                if not _is_oom(error) or self.micro_tokens <= 512:
                    raise
                self.micro_tokens //= 2
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"out of memory: micro-batches of at most {self.micro_tokens} tokens from now on", flush=True)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.cfg.grad_clip)
        self.optimizer.step()
        self.step += 1
        return {"loss": loss_sum / total, "grad_norm": float(norm), "lr": self.cfg.learning_rate(self.step - 1),
                "tokens": float(total)}

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """The held-out mean NLL per scored token, by register and overall."""
        begin = time.perf_counter()
        self.model.eval()
        sums: dict[str, list[float]] = {}
        for row in self.heldout:
            ids, valid, scored = _pad([row], self.pad_id, self.device)
            loss, n = batch_loss(self.model, ids, valid, scored, self.cfg.chunk)
            for key in ("all", str(row.get("register", "all"))):
                entry = sums.setdefault(key, [0.0, 0.0])
                entry[0] += float(loss)
                entry[1] += n
        return {**{f"nll_{k}": v[0] / v[1] for k, v in sums.items() if v[1]}, "seconds": time.perf_counter() - begin}

    def save(self) -> None:
        payload = {"lora": lora_state(self.model), "optimizer": self.optimizer.state_dict(), "step": self.step,
                   "stream": self.stream.state(), "config": self.cfg.to_dict(), "micro_tokens": self.micro_tokens}
        tmp = self.run / "last.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(self.run / "last.pt")

    def restore(self, payload: Mapping[str, Any]) -> None:
        load_lora_state(self.model, payload["lora"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.step = int(payload["step"])
        self.stream = EpochStream(self.stream.examples, self.cfg.seed, payload["stream"])
        self.micro_tokens = int(payload.get("micro_tokens", self.micro_tokens))

    def log(self, metrics: Mapping[str, float], kind: str) -> None:
        with open(self.run / "metrics.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": self.step, "kind": kind, **metrics}) + "\n")
        shown = " ".join(f"{k}={v:.4g}" for k, v in metrics.items())
        print(f"  step {self.step}/{self.cfg.steps} {kind}: {shown}", flush=True)

    def fit(self) -> None:
        cfg = self.cfg
        if self.step == 0 and self.heldout:
            self.log(self.evaluate(), "eval")
        window: list[dict[str, float]] = []
        while self.step < cfg.steps:
            begin = time.perf_counter()
            window.append(self.train_step())
            self.step_seconds.append(time.perf_counter() - begin)
            if self.step % cfg.log_every == 0 or self.step == cfg.steps:
                mean = {k: sum(m[k] for m in window) / len(window) for k in window[0]}
                rate = len(window) / max(sum(self.step_seconds[-len(window):]), 1e-9)
                extra = {"steps_per_s": rate, "eta_min": (cfg.steps - self.step) / max(rate, 1e-9) / 60}
                if self.device.type == "cuda":
                    extra["peak_memory_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
                self.log({**mean, **extra}, "train")
                window = []
            if self.step % cfg.save_every == 0 or self.step == cfg.steps:
                self.save()
            if self.heldout and (self.step % cfg.eval_every == 0 or self.step == cfg.steps):
                self.log(self.evaluate(), "eval")


def load_student(base: Path, dtype: str, device: torch.device) -> Any:
    """The student's checkpoint (Gemma 3's causal model: ``model.model`` is its text model, ``model.lm_head`` its
    output layer) in ``dtype``, on PyTorch's own operations.

    transformers 5.26 kernelizes every model it loads unless told not to (``use_kernels`` defaults to true when the
    environment does not set ``USE_HUB_KERNELS=0``), and again whenever ``train()`` or ``eval()`` changes the mode:
    on a GPU that replaces layers with code fetched from the Hub at run time (``kernels-community/rotary`` for Gemma
    3's rotary embedding). Offline that fetch fails, which stopped the pilot's first ``train`` (7 December 2026);
    online it would train on code that is not in the environment. So no Hub kernel (``use_kernels=False``),
    attention by PyTorch's scaled dot-product attention (``sdpa``, transformers' default, named), and a model that
    comes back kernelized all the same is refused."""
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(str(base), dtype=getattr(torch, dtype), use_kernels=False,
                                                              attn_implementation="sdpa")
    if not hasattr(model, "model") or not hasattr(model, "lm_head"):
        raise SystemExit(f"{base} is not a causal model with .model and .lm_head: {type(model).__name__}")
    if getattr(model, "use_kernels", False):
        raise SystemExit(f"transformers kernelized {base} with Hub kernels although use_kernels=False was asked")
    return model.to(device)


def _keep_metrics_until(run: Path, step: int) -> None:
    """Drops the rows of ``run/metrics.jsonl`` that a stopped run logged after its last save, all of them if it saved
    none: the resumed or restarted run logs those steps again, each once."""
    path = run / "metrics.jsonl"
    if not path.exists():
        return
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if step else []
    kept = [line for line in lines if json.loads(line)["step"] <= step]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    tmp.replace(path)


def train_adapter(base: Path, data: Path, run: Path, epochs: float, device: str = "cuda", dtype: str = "bfloat16",
                  pad_id: int = 0, **settings: Any) -> dict[str, Any]:
    """LoRA SFT of ``base`` on ``data/train.jsonl`` for ``epochs`` (the steps are ceil(epochs x examples /
    batch)); ``run/adapter.pt`` and ``run/training.json``. Resumes ``run/last.pt`` if it holds the same settings."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(Path(data) / "train.jsonl")
    heldout = read_jsonl(Path(data) / "heldout.jsonl")
    batch = int(settings.get("batch", 16))
    cfg = SFTConfig(steps=max(1, math.ceil(epochs * len(rows) / batch)), **settings)
    payload = torch.load(run / "last.pt", map_location="cpu", weights_only=False) if (run / "last.pt").exists() \
        else None
    if payload is not None and payload["config"] != cfg.to_dict():
        raise SystemExit(f"{run} holds a run with other settings: {payload['config']} against {cfg.to_dict()}")
    where = torch.device(device)
    model = load_student(base, dtype, where)
    names = add_lora(model.model, LORA_TARGETS, cfg.rank, cfg.alpha, cfg.seed)
    trainer = SFTTrainer(cfg, model, rows, heldout, pad_id, run, where)
    trained = sum(p.numel() for p in trainer.parameters)
    started = time.monotonic()
    _keep_metrics_until(run, int(payload["step"]) if payload is not None else 0)
    if payload is not None:
        trainer.restore(payload)
        print(f"  resumed {run} at step {trainer.step}", flush=True)
    else:
        print(f"  LoRA on {len(names)} matrices, {trained / 1e6:.2f}M trained parameters, {len(rows)} examples, "
              f"{cfg.steps} steps of {cfg.batch} ({epochs} epochs)", flush=True)
    trainer.fit()
    torch.save(lora_state(model), run / "adapter.pt")
    curve = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    evals = [row for row in curve if row["kind"] == "eval"]
    info = {"base": str(base), "data": str(data), "examples": len(rows), "held_out": len(heldout), "epochs": epochs,
            "config": cfg.to_dict(), "adapted": len(names), "trained_parameters": trained, "dtype": dtype,
            "device": str(where), "step": trainer.step, "minutes": (time.monotonic() - started) / 60.0,
            "micro_tokens": trainer.micro_tokens, "finished": utc_now(),
            "heldout_nll_first": evals[0].get("nll_all") if evals else None,
            "heldout_nll_last": evals[-1].get("nll_all") if evals else None,
            "train_loss_last": next((r["loss"] for r in reversed(curve) if r["kind"] == "train"), None)}
    write_json(run / "training.json", info)
    return info
