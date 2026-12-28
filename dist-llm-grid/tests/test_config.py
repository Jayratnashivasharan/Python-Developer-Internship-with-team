import pytest

from grid.model.config import ModelConfig


def test_validate_tp_accepts_1_worker():
    # Everything divides evenly by 1, so a single worker is always valid.
    ModelConfig().validate_tp(1)


def test_validate_tp_accepts_2_workers():
    # 8 heads, 4 KV heads and 352 FFN size all divide evenly by 2.
    ModelConfig().validate_tp(2)


def test_validate_tp_accepts_4_workers():
    # 8 / 4 = 2, 4 / 4 = 1, 352 / 4 = 88: all whole numbers.
    ModelConfig().validate_tp(4)


def test_validate_tp_rejects_when_attention_heads_not_divisible():
    # 8 % 3 = 2, so 8 attention heads cannot be split across 3 workers.
    with pytest.raises(ValueError, match="num_attention_heads"):
        ModelConfig().validate_tp(3)


def test_validate_tp_rejects_when_kv_heads_not_divisible():
    # 8 % 8 = 0 passes, but 4 KV heads % 8 = 4, so the KV-head check fails.
    with pytest.raises(ValueError, match="num_key_value_heads"):
        ModelConfig().validate_tp(8)


def test_validate_tp_rejects_when_ffn_size_not_divisible():
    # Heads and KV heads divide by 2, but 351 is odd, so only the FFN size fails.
    cfg = ModelConfig(intermediate_size=351)
    with pytest.raises(ValueError, match="intermediate_size"):
        cfg.validate_tp(2)
