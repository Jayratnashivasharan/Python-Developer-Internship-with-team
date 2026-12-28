"""Tests for grid/weights/loader.py: file discovery, shard slicing and error handling."""
import json
import os
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from grid.weights.loader import _read, _weight_map
from tests.helpers import make_runner

Q_PROJ = "model.layers.0.self_attn.q_proj.weight"   # column-parallel: split rows (dim 0)
O_PROJ = "model.layers.0.self_attn.o_proj.weight"   # row-parallel: split columns (dim 1)


def _model_file(model_dir):
    return os.path.join(model_dir, "model.safetensors")


def _checkpoint_without(src_dir, dst_dir, drop):
    """Copy a checkpoint into a new folder, leaving out one tensor (never overwrites the original)."""
    os.makedirs(dst_dir)
    shutil.copy(os.path.join(src_dir, "config.json"), dst_dir)
    tensors = load_file(_model_file(src_dir))
    del tensors[drop]
    save_file(tensors, _model_file(dst_dir))
    return dst_dir


# ---------- finding the weight files (_weight_map) ----------

def test_weight_map_raises_when_folder_has_no_safetensors(tmp_path):
    # tmp_path is a fresh, empty folder that pytest creates for this test.
    with pytest.raises(FileNotFoundError, match="no .safetensors files"):
        _weight_map(str(tmp_path))


def test_weight_map_lists_every_tensor_of_a_single_file_checkpoint(tiny_model):
    wmap = _weight_map(tiny_model)
    assert "model.embed_tokens.weight" in wmap
    assert "lm_head.weight" in wmap
    assert Q_PROJ in wmap
    assert "model.layers.2.mlp.down_proj.weight" in wmap      # the fixture has 3 layers: 0, 1, 2
    assert "model.layers.3.mlp.down_proj.weight" not in wmap
    assert all(path == _model_file(tiny_model) for path in wmap.values())


def test_weight_map_follows_the_index_file_of_a_sharded_checkpoint(tmp_path):
    # Big HuggingFace models are split over several files, with an index saying which tensor is where.
    index = {"weight_map": {"a.weight": "part1.safetensors", "b.weight": "part2.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    wmap = _weight_map(str(tmp_path))

    assert wmap == {
        "a.weight": os.path.join(str(tmp_path), "part1.safetensors"),
        "b.weight": os.path.join(str(tmp_path), "part2.safetensors"),
    }


# ---------- reading one worker's slice (_read) ----------

def test_read_column_parallel_shards_rebuild_the_full_weight(tiny_model):
    path = _model_file(tiny_model)
    full = _read({}, path, Q_PROJ, None, 0, 1)                      # dim=None: read everything
    parts = [_read({}, path, Q_PROJ, 0, rank, 2) for rank in range(2)]

    assert parts[0].shape[0] == full.shape[0] // 2                  # each worker holds half the rows
    assert torch.equal(torch.cat(parts, dim=0), full)               # the halves glue back together exactly


def test_read_row_parallel_shards_rebuild_the_full_weight(tiny_model):
    path = _model_file(tiny_model)
    full = _read({}, path, O_PROJ, None, 0, 1)
    parts = [_read({}, path, O_PROJ, 1, rank, 2) for rank in range(2)]

    assert parts[0].shape[1] == full.shape[1] // 2                  # each worker holds half the columns
    assert torch.equal(torch.cat(parts, dim=1), full)


def test_read_rejects_a_dimension_that_does_not_divide_evenly(tiny_model):
    # q_proj has 128 rows, and 128 % 3 != 0, so it cannot be split across 3 workers.
    # The loader currently uses `assert`; accept ValueError too so this test survives a later cleanup.
    with pytest.raises((AssertionError, ValueError), match="not divisible"):
        _read({}, _model_file(tiny_model), Q_PROJ, 0, 0, 3)


# ---------- building a whole model from a checkpoint (load_sharded, via ModelRunner) ----------

def test_loading_fails_clearly_when_a_weight_is_missing(tiny_model, tmp_path):
    broken = _checkpoint_without(tiny_model, str(tmp_path / "no_norm"), drop="model.norm.weight")

    with pytest.raises(KeyError, match="model.norm.weight"):
        make_runner(broken)


def test_missing_lm_head_falls_back_to_the_embedding_matrix(tiny_model, tmp_path):
    # Many HuggingFace models "tie" lm_head to the embeddings and do not store lm_head separately.
    tied = _checkpoint_without(tiny_model, str(tmp_path / "tied"), drop="lm_head.weight")

    runner = make_runner(tied)

    assert torch.equal(runner.model.lm_head.weight, runner.model.model.embed_tokens.weight)
