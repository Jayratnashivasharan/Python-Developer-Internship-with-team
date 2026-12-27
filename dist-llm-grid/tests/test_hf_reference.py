"""Compare our LlamaTP with HuggingFace's reference Llama, using the very same weights.

Idea: build a small random Llama with the `transformers` library, save it to disk, load that
file with OUR loader and OUR model, feed both the same tokens, and compare the output scores
(logits). If they match, our model computes the same maths as the reference implementation.
The test is skipped automatically when `transformers` is not installed.
"""
import pytest
import torch

pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from tests.helpers import logits_for, make_runner, seq  # noqa: E402

TOKS = [256, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 120]   # 12 token ids (all below vocab size 259)
BLOCKS = [0, 1, 2, 3]       # 4 KV blocks x 4 slots (tests/helpers.py uses block size 4) = room for 12 tokens
TOLERANCE = 1e-3            # float32 rounding noise is ~1e-5; a real bug gives differences of 0.1 or more


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """A random HuggingFace Llama saved to disk, plus its logits for every position of TOKS."""
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=259, hidden_size=128, intermediate_size=352, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=2048,
        rms_norm_eps=1e-5, tie_word_embeddings=False, initializer_range=0.15,
    )
    hf = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:                       # make the norm weights non-trivial (default is all 1.0)
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
    model_dir = str(tmp_path_factory.mktemp("hf_llama"))
    hf.save_pretrained(model_dir)                    # writes config.json + model.safetensors
    with torch.no_grad():
        ref_logits = hf(input_ids=torch.tensor([TOKS])).logits[0]    # shape [12, 259]
    return model_dir, ref_logits


def _max_diff(ours, ref):
    return (ours - ref).abs().max().item()


def test_prefill_matches_huggingface_at_every_position(reference):
    model_dir, ref = reference
    runner = make_runner(model_dir)
    for n in range(1, len(TOKS) + 1):
        ours = logits_for(runner, [seq(TOKS[:n], 0, BLOCKS)])[0]     # logits after reading the first n tokens
        assert _max_diff(ours, ref[n - 1]) < TOLERANCE, f"prefix of {n} tokens differs"
        assert int(ours.argmax()) == int(ref[n - 1].argmax())        # both would pick the same next token


def test_incremental_decoding_with_kv_cache_matches_huggingface(reference):
    model_dir, ref = reference
    runner = make_runner(model_dir)
    start = 4
    ours = logits_for(runner, [seq(TOKS[:start], 0, BLOCKS)])[0]     # prefill: read the first 4 tokens at once
    assert _max_diff(ours, ref[start - 1]) < TOLERANCE
    for pos in range(start, len(TOKS)):                              # then add ONE token at a time, using the KV cache
        ours = logits_for(runner, [seq([TOKS[pos]], pos, BLOCKS)])[0]
        assert _max_diff(ours, ref[pos]) < TOLERANCE, f"decode step at position {pos} differs"


def test_a_corrupted_weight_is_detected(reference):
    # Proves the comparison has teeth: damage one weight and the outputs must stop matching.
    model_dir, ref = reference
    runner = make_runner(model_dir)
    runner.model.model.layers[0].self_attn.q_proj.weight.data += 0.5
    ours = logits_for(runner, [seq(TOKS, 0, BLOCKS)])[0]
    assert _max_diff(ours, ref[-1]) > 1e-2
    