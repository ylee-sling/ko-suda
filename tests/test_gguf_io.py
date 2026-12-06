# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""GGUF files (ko_suda/gguf_io.py) on a small file written here with gguf-py: the inventory against the bytes
gguf-py's own quantiser produced, the tensors against its dequantiser, and the block comparison against a
checkpoint that is, and one that is not, what the file was quantised from."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")
safetensors_torch = pytest.importorskip("safetensors.torch")

from ko_suda.gguf_io import compare_checkpoint, inventory, read_tensor, reader  # noqa: E402

Q4_0, Q8_0 = gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q8_0


@pytest.fixture
def files(tmp_path: Path) -> dict[str, object]:
    rng = np.random.default_rng(0)
    attn = rng.standard_normal((16, 64)).astype(np.float32)             # [out, in]: rows of 64
    table = rng.standard_normal((40, 64)).astype(np.float32)
    norm = rng.standard_normal(64).astype(np.float32)
    path = tmp_path / "small.gguf"
    writer = gguf.GGUFWriter(str(path), "gemma3")
    writer.add_block_count(1)
    writer.add_context_length(128)
    writer.add_embedding_length(64)
    writer.add_tensor("blk.0.attn_q.weight", gguf.quants.quantize(attn, Q4_0), raw_dtype=Q4_0)
    writer.add_tensor("token_embd.weight", gguf.quants.quantize(table, Q8_0), raw_dtype=Q8_0)
    writer.add_tensor("output_norm.weight", norm)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {"path": path, "attn": attn, "table": table, "norm": norm, "dir": tmp_path}


def test_inventory_counts_bytes_by_type(files: dict[str, object]) -> None:
    info = inventory(files["path"], tensors=True)
    assert info["bytes"] == Path(files["path"]).stat().st_size
    assert info["metadata"]["general.architecture"] == "gemma3" and info["metadata"]["gemma3.block_count"] == 1
    # Q4_0: 18 bytes per block of 32; Q8_0: 34 bytes per block of 32; float32: 4 bytes.
    assert info["types"]["Q4_0"] == {"tensors": 1, "bytes": 16 * 2 * 18, "elements": 16 * 64}
    assert info["types"]["Q8_0"] == {"tensors": 1, "bytes": 40 * 2 * 34, "elements": 40 * 64}
    assert info["types"]["F32"] == {"tensors": 1, "bytes": 64 * 4, "elements": 64}
    assert info["token_table"] == {"type": "Q8_0", "bytes": 40 * 2 * 34}
    total = 16 * 2 * 18 + 40 * 2 * 34 + 64 * 4
    assert info["tensor_bytes"] == total
    assert info["bits_per_weight"] == pytest.approx(8 * total / (16 * 64 + 40 * 64 + 64))
    assert {t["name"] for t in info["tensors"]} == {"blk.0.attn_q.weight", "token_embd.weight", "output_norm.weight"}
    assert "tensors" not in inventory(files["path"]) and info["has_chat_template"] is False


def test_tensors_are_dequantised_as_gguf_py_does(files: dict[str, object]) -> None:
    tensors = {t.name: t for t in reader(files["path"]).tensors}
    for name, values, kind in (("blk.0.attn_q.weight", files["attn"], Q4_0),
                               ("token_embd.weight", files["table"], Q8_0)):
        expected = gguf.quants.dequantize(gguf.quants.quantize(values, kind), kind)
        got = read_tensor(tensors[name])
        assert tuple(got.shape) == values.shape
        np.testing.assert_array_equal(got.numpy(), expected)
    np.testing.assert_array_equal(read_tensor(tensors["output_norm.weight"]).numpy(), files["norm"])


def test_blocks_are_compared_with_a_checkpoint(files: dict[str, object]) -> None:
    directory = Path(files["dir"])
    state = {"model.layers.0.self_attn.q_proj.weight": torch.from_numpy(files["attn"]),
             "model.embed_tokens.weight": torch.from_numpy(files["table"])}
    safetensors_torch.save_file(state, str(directory / "same.safetensors"))
    same = compare_checkpoint(files["path"], [directory / "same.safetensors"])
    assert same["q4_0_tensors"] == 1 and same["blocks"] == 32 and same["equal_share"] == 1.0
    assert same["missing"] == [] and same["lowest_cosine"] == pytest.approx(1.0)
    assert same["tensors"][0]["checkpoint"] == "model.layers.0.self_attn.q_proj.weight"
    other = dict(state)
    changed = files["attn"].copy()
    changed[:4] *= 1.5                                                  # the first 4 rows: 8 of the 32 blocks
    other["model.layers.0.self_attn.q_proj.weight"] = torch.from_numpy(changed)
    safetensors_torch.save_file(other, str(directory / "other.safetensors"))
    differs = compare_checkpoint(files["path"], [directory / "other.safetensors"])
    assert differs["equal_share"] == pytest.approx(24 / 32) and differs["lowest_cosine"] < 1.0
    safetensors_torch.save_file({"model.embed_tokens.weight": state["model.embed_tokens.weight"]},
                                str(directory / "partial.safetensors"))
    partial = compare_checkpoint(files["path"], [directory / "partial.safetensors"])
    assert partial["missing"] == ["blk.0.attn_q.weight"] and partial["equal_share"] is None
