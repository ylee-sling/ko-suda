# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_target.py (write_safetensors,
# merge_checkpoint, the conversion of quantize_like). Relicensed from GPL-3.0-only to Apache-2.0 for ko-suda by the
# copyright holder (6 December 2026; docs/provenance.md). What changed: the checkpoint's keys are Gemma 3's; the
# file is quantised as Stage 0's own Q4_0 file was (plain ``llama-quantize ... Q4_0``), not typed after a stock file.
"""Stage 1's export (docs/stage1.md, Section 7): the adapter merged into a copy of the student's checkpoint, and
that copy as GGUF files.

**Merge** (``merge_checkpoint``): each adapted matrix becomes W + (alpha / rank) B A, computed in float32 and
stored in the checkpoint's own dtype in a copy of the base's files, written one tensor at a time; every other
tensor and file is copied unchanged.

**GGUF** (``to_gguf``): the pinned converter writes the merged checkpoint at its own precision (BF16 for Google's
bfloat16 checkpoint: lossless), ``llama-quantize`` writes Q4_0 from it, exactly as Stage 0 made ``qat-q4_0`` from
Google's checkpoint; then every Q4_0 block of the file is compared with Q4_0 of the merged checkpoint
(``gguf_io.compare_checkpoint``).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ko_suda.common import file_sha256, run_logged, write_json
from ko_suda.train import deltas

__all__ = ["merge_checkpoint", "to_gguf", "write_safetensors"]

_SIZES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def _shards(directory: Path) -> list[Path]:
    files = sorted(Path(directory).glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors file under {directory}")
    return files


def _checkpoint_key(name: str, keys: set[str]) -> str:
    """The checkpoint's key of the text model's module ``name`` (its weight)."""
    for candidate in (f"model.{name}.weight", f"model.language_model.{name}.weight", f"{name}.weight"):
        if candidate in keys:
            return candidate
    raise KeyError(name)


def write_safetensors(path: Path, keys: Sequence[str], header: Mapping[str, Any], tensor: Any,
                      metadata: Mapping[str, str] | None = None) -> None:
    """A safetensors file written one tensor at a time (``tensor(key)`` gives each, in ``keys``' order), so that a
    checkpoint never sits in memory twice: ``header[key]`` holds its ``dtype`` (safetensors' name) and ``shape``.
    The format: the header's length (8 bytes, little-endian), the JSON header padded with spaces to a multiple of
    8, then the tensors' bytes in order."""
    entries: dict[str, Any] = {"__metadata__": dict(metadata)} if metadata else {}
    offset = 0
    for key in keys:
        count = math.prod(int(n) for n in header[key]["shape"]) * _SIZES[header[key]["dtype"]]
        entries[key] = {"dtype": header[key]["dtype"], "shape": list(header[key]["shape"]),
                        "data_offsets": [offset, offset + count]}
        offset += count
    text = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for key in keys:
            value = tensor(key).contiguous()
            raw = value.reshape(-1).view(torch.uint8).numpy()
            if raw.size != entries[key]["data_offsets"][1] - entries[key]["data_offsets"][0]:
                raise ValueError(f"{key}: {raw.size} bytes, the header says otherwise")
            raw.tofile(handle)


def merge_checkpoint(base: Path, adapter: Mapping[str, Any], out: Path) -> dict[str, Any]:
    """A copy of ``base`` with every adapted matrix replaced by W + delta (module docstring); ``out/merge.json``
    says how much each changed."""
    from safetensors import safe_open

    base, out = Path(base), Path(out)
    shards = _shards(base)
    where: dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), "pt") as handle:
            for key in handle.keys():                       # noqa: SIM118 - safe_open has no __iter__
                where[key] = shard
    keyed: dict[str, Tensor] = {}
    for name, delta in deltas(adapter).items():
        try:
            keyed[_checkpoint_key(name, set(where))] = delta
        except KeyError:
            raise SystemExit(f"the checkpoint has no weight for the adapted module {name}") from None
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(base, tmp, ignore=shutil.ignore_patterns("*.safetensors", ".complete*", ".cache"))
    stats: list[dict[str, Any]] = []
    for shard in shards:
        with safe_open(str(shard), "pt") as handle:
            metadata = handle.metadata() or {"format": "pt"}
            keys = list(handle.keys())                      # noqa: SIM118
            header = {k: {"dtype": handle.get_slice(k).get_dtype(), "shape": handle.get_slice(k).get_shape()}
                      for k in keys}

            def tensor(key: str, handle: Any = handle) -> Tensor:
                weight = handle.get_tensor(key)
                if key not in keyed:
                    return weight
                delta = keyed[key]
                if tuple(weight.shape) != tuple(delta.shape):
                    raise SystemExit(f"{key}: the adapter's shape {tuple(delta.shape)} is not the weight's "
                                     f"{tuple(weight.shape)}")
                merged = (weight.float() + delta).to(weight.dtype)
                stats.append({"key": key, "dtype": str(weight.dtype),
                              "relative_change": float((merged.float() - weight.float()).norm() /
                                                       weight.float().norm().clamp_min(1e-30))})
                return merged

            write_safetensors(tmp / shard.name, keys, header, tensor, metadata)
    if len(stats) != len(keyed):
        raise SystemExit(f"{len(keyed)} adapted matrices, {len(stats)} merged")
    if out.exists():
        shutil.rmtree(out)
    tmp.replace(out)
    info = {"base": str(base), "out": str(out), "merged": len(stats), "dtypes": sorted({s["dtype"] for s in stats}),
            "relative_change_max": max(s["relative_change"] for s in stats),
            "relative_change_mean": sum(s["relative_change"] for s in stats) / len(stats), "tensors": stats}
    write_json(out / "merge.json", info)
    return info


def to_gguf(merged: Path, backend: Mapping[str, Any], out: Path, name: str, threads: int = 4) -> dict[str, Any]:
    """``out/NAME-float.gguf`` (at the checkpoint's precision) and ``out/NAME-Q4_0.gguf`` from the merged
    checkpoint (module docstring), with the files' sizes, hashes and tensor types, and the block check. A file
    that exists is kept."""
    from safetensors import safe_open

    from ko_suda.gguf_io import compare_checkpoint, inventory

    with safe_open(str(_shards(merged)[0]), "pt") as handle:
        dtypes = {handle.get_slice(k).get_dtype() for k in handle.keys() if len(handle.get_slice(k).get_shape()) == 2}  # noqa: SIM118
    outtype = "bf16" if dtypes == {"BF16"} else "f16" if dtypes == {"F16"} else "f32"

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "conversions.log"
    cpu = backend["cpu"]
    env = {**(cpu.get("env") or {}), "LD_LIBRARY_PATH": str(cpu["dir"])}
    float_file, q4_file = out / f"{name}-float.gguf", out / f"{name}-Q4_0.gguf"
    if not float_file.exists():
        tmp = float_file.with_name(float_file.name + ".tmp")
        run_logged([sys.executable, backend["src"]["converter"], merged, "--outtype", outtype, "--outfile", tmp], log)
        os.replace(tmp, float_file)
    if not q4_file.exists():
        tmp = q4_file.with_name(q4_file.name + ".tmp")
        run_logged([Path(cpu["dir"]) / "llama-quantize", float_file, tmp, "Q4_0", str(threads)], log, env)
        os.replace(tmp, q4_file)
    blocks = compare_checkpoint(q4_file, _shards(merged))
    blocks.pop("tensors", None)
    info: dict[str, Any] = {"merged": str(merged), "outtype": outtype, "blocks": blocks, "files": {}}
    for key, path in (("float", float_file), ("q4_0", q4_file)):
        listed = inventory(path)
        info["files"][key] = {"gguf": str(path), "bytes": listed["bytes"], "sha256": file_sha256(path),
                              "types": {kind: entry["tensors"] for kind, entry in listed["types"].items()}}
    write_json(out / f"{name}-export.json", info)
    return info
