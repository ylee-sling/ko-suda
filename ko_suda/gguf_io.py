# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_gguf.py (inventory, row_chunks,
# read_tensor, gguf_name, compare_checkpoint). Relicensed from GPL-3.0-only to Apache-2.0 for ko-suda by the
# copyright holder (6 December 2026; docs/provenance.md). Not ported yet: mirror_weights (a GGUF file's weights
# inside a Transformers model), which Stage 2's QAT path will need.
"""GGUF files read with llama.cpp's own gguf-py: what a file holds, its tensors dequantised, and whether its Q4_0
tensors are Q4_0 of a float checkpoint.

``inventory`` gives a file's exact size, its architecture and the bytes per tensor type: the size gate of Stage 0
reads it, and it shows which tensors ``llama-quantize`` moved to another type (a k-quant needs rows that are a
multiple of 256 wide; Gemma 3 1B's rows are 1,152 wide).

``compare_checkpoint`` answers "is this file the 4-bit quantisation of that checkpoint, block for block": for
every Q4_0 tensor, the checkpoint's tensor that the pinned converter maps to it is quantised by
``quant.q4_0_quantize`` (GGML's reference rule) and compared with the file's blocks. On our own Q4_0 file it
checks the port of the quantiser against llama.cpp on real weights; on Google's QAT file it says how that file
relates to the unquantised QAT checkpoint.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ROWS_PER_CHUNK", "architecture", "compare_checkpoint", "gguf_name", "inventory", "read_tensor",
           "reader", "row_chunks"]

ROWS_PER_CHUNK = 8_192


def _gguf() -> Any:
    try:
        import gguf
    except ImportError as error:                                  # pragma: no cover - the server's check names it
        raise SystemExit("gguf-py is missing in this Python: bash scripts/ncp/stage0.sh check says how it is "
                         "added") from error
    return gguf


def reader(path: str | Path) -> Any:
    return _gguf().GGUFReader(str(path))


def _field(read: Any, key: str) -> Any:
    field = read.fields.get(key)
    return None if field is None else field.contents()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def architecture(read: Any) -> tuple[Any, int]:
    """The file's architecture (gguf-py's ``MODEL_ARCH``) and block count."""
    gguf = _gguf()
    name = _field(read, "general.architecture")
    by_name = {v: k for k, v in gguf.MODEL_ARCH_NAMES.items()}
    if name not in by_name:
        raise ValueError(f"unknown architecture {name!r}")
    blocks = _field(read, f"{name}.block_count")
    if blocks is None:
        raise ValueError(f"the file has no {name}.block_count")
    return by_name[name], int(blocks)


def inventory(path: str | Path, tensors: bool = False) -> dict[str, Any]:
    """What a GGUF file holds: its bytes, its architecture, the totals per tensor type (tensors, bytes, elements)
    and, if asked, every tensor's type, shape (GGML order) and bytes."""
    read = reader(path)
    arch = _field(read, "general.architecture")
    rows, types = [], {}
    for t in read.tensors:
        kind = t.tensor_type.name
        rows.append({"name": t.name, "type": kind, "shape": [int(x) for x in t.shape], "bytes": int(t.n_bytes)})
        entry = types.setdefault(kind, {"tensors": 0, "bytes": 0, "elements": 0})
        entry["tensors"] += 1
        entry["bytes"] += int(t.n_bytes)
        entry["elements"] += int(t.n_elements)
    keys = ("general.architecture", "general.name", "general.file_type", "general.quantization_version",
            f"{arch}.block_count", f"{arch}.context_length", f"{arch}.embedding_length",
            f"{arch}.attention.sliding_window", "tokenizer.ggml.model", "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id")
    meta = {k: _jsonable(_field(read, k)) for k in keys if k in read.fields}
    tokens = read.fields.get("tokenizer.ggml.tokens")
    template = _field(read, "tokenizer.chat_template")
    elements = sum(entry["elements"] for entry in types.values())
    tensor_bytes = sum(entry["bytes"] for entry in types.values())
    out = {"path": str(path), "bytes": Path(path).stat().st_size, "metadata": meta, "types": types,
           "elements": elements, "tensor_bytes": tensor_bytes,
           "bits_per_weight": 8.0 * tensor_bytes / elements if elements else None,
           "vocab": len(tokens.data) if tokens is not None else None,
           "token_table": next(({"type": r["type"], "bytes": r["bytes"]} for r in rows
                                if r["name"] == "token_embd.weight"), None),
           "has_chat_template": template is not None}
    if tensors:
        out["tensors"] = rows
    return out


def gguf_name(checkpoint_name: str, tensor_map: Any) -> str | None:
    """The GGUF name llama.cpp's converter gives a Transformers parameter (``language_model.`` dropped, then
    gguf-py's ``TensorNameMap`` of the file's architecture)."""
    name = checkpoint_name.replace("language_model.", "")
    return tensor_map.get_name(name, try_suffixes=(".weight", ".bias"))


def row_chunks(tensor: Any, rows: int = ROWS_PER_CHUNK) -> Iterator[tuple[int, Any]]:
    """A GGUF tensor dequantised to float32, ``rows`` rows at a time: (first row, a ``[n, ne0]`` torch tensor).
    Rows are the file's: a tensor of GGML shape (ne0, ne1, ...) has ne1 * ... rows of ne0 values, which is the
    row layout of the Transformers weight it holds (``[out, in]`` for a matrix, ``[vocab, dim]`` for a table)."""
    import torch

    gguf = _gguf()
    kind = tensor.tensor_type
    data = np.asarray(tensor.data)
    width = int(tensor.shape[0])
    flat = data.reshape(-1, data.shape[-1]) if data.ndim > 1 else data.reshape(1, -1)
    total = int(tensor.n_elements) // width
    if flat.shape[0] != total:                                 # one record per row is what the reader gives
        flat = flat.reshape(total, -1)
    for start in range(0, total, rows):
        part = flat[start:start + rows]
        if kind == gguf.GGMLQuantizationType.F32:
            values = np.asarray(part, dtype=np.float32)
        elif kind == gguf.GGMLQuantizationType.F16:
            values = np.asarray(part, dtype=np.float16).astype(np.float32)
        else:
            values = gguf.quants.dequantize(np.ascontiguousarray(part), kind)
        yield start, torch.from_numpy(np.array(values, dtype=np.float32, copy=True).reshape(-1, width))


def read_tensor(tensor: Any) -> Any:
    """A whole GGUF tensor in float32, in the row layout of ``row_chunks`` (``[rows, ne0]``, or ``[ne0]``)."""
    import torch

    parts = [values for _, values in row_chunks(tensor)]
    out = torch.cat(parts) if len(parts) > 1 else parts[0]
    return out.reshape(-1) if len(tensor.shape) == 1 else out


def compare_checkpoint(path: str | Path, checkpoint_files: list[Path], rows: int = ROWS_PER_CHUNK) -> dict[str, Any]:
    """Whether a GGUF file's Q4_0 tensors are Q4_0 of a float checkpoint (safetensors files): for every Q4_0
    tensor, the share of blocks whose scale and 32 codes are the file's, and the cosine of the two dequantised
    tensors (module docstring). ``missing`` lists Q4_0 tensors that no checkpoint tensor maps to."""
    import torch
    from safetensors import safe_open

    from ko_suda.quant import q4_0_dequantize, q4_0_quantize

    gguf = _gguf()
    read = reader(path)
    arch, blocks = architecture(read)
    tensor_map = gguf.get_tensor_name_map(arch, blocks)
    tensors = {t.name: t for t in read.tensors}
    sources: dict[str, tuple[Path, str]] = {}
    for file in checkpoint_files:
        with safe_open(str(file), "pt") as handle:
            for key in handle.keys():                       # noqa: SIM118 - safe_open has no __iter__
                name = gguf_name(key, tensor_map)
                if name is not None and name in tensors:
                    sources[name] = (Path(file), key)
    rows_out, missing = [], []
    totals = {"blocks": 0, "equal": 0}
    with torch.no_grad():
        for name, tensor in tensors.items():
            if tensor.tensor_type.name != "Q4_0":
                continue
            if name not in sources:
                missing.append(name)
                continue
            file, key = sources[name]
            with safe_open(str(file), "pt") as handle:
                weight = handle.get_tensor(key)
            width = int(tensor.shape[0])
            weight = weight.reshape(-1, width)
            equal = count = 0
            dot = norm_a = norm_b = 0.0
            for start, values in row_chunks(tensor, rows):
                reference = q4_0_dequantize(*q4_0_quantize(weight[start:start + values.shape[0]].float()))
                same = (reference.view(-1, 32) == values.view(-1, 32)).all(dim=-1)
                equal += int(same.sum())
                count += same.numel()
                a, b = reference.double(), values.double()
                dot += float((a * b).sum())
                norm_a += float((a * a).sum())
                norm_b += float((b * b).sum())
            rows_out.append({"gguf": name, "checkpoint": key, "blocks": count, "equal_blocks": equal,
                             "cosine": dot / math.sqrt(norm_a * norm_b) if norm_a > 0 and norm_b > 0 else None})
            totals["blocks"] += count
            totals["equal"] += equal
    return {"file": str(path), "checkpoint": [str(f) for f in checkpoint_files], "tensors": rows_out,
            "q4_0_tensors": len(rows_out), "missing": missing, "blocks": totals["blocks"],
            "equal_share": totals["equal"] / totals["blocks"] if totals["blocks"] else None,
            "lowest_cosine": min((r["cosine"] for r in rows_out if r["cosine"] is not None), default=None)}
