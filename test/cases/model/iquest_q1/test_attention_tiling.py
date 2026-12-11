"""Regression checks for bounded-memory IQuest attention query tiling."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.model.iquest_q1 import iquest_q1_model as model_module
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1Attention, IQuestQ1DecoderLayer


def make_attention(layer_type: str, dtype: torch.dtype) -> IQuestQ1Attention:
    config = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=16,
        head_dim=4,
        rotary_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        enable_sink_attention=True,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        use_hybrid_layers=True,
        first_layers_types=[layer_type],
        sliding_window=4,
    )
    attention = IQuestQ1Attention(config, 0).to(dtype).eval()
    attention.sink_k.normal_()
    return attention


class FitPositionRecorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fit_positions = "not called"

    def forward(self, value, *, fit_positions=None):
        self.fit_positions = fit_positions
        return value


@pytest.mark.parametrize(
    ("layer_type", "forwards_fit_positions"),
    [("full_attention", False), ("sliding_attention", True)],
)
@torch.no_grad()
def test_decoder_only_forwards_fit_positions_to_swa_collect_v(layer_type, forwards_fit_positions):
    config = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=16,
        dense_intermediate_size=24,
        head_dim=4,
        rotary_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        enable_sink_attention=False,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        use_hybrid_layers=True,
        first_layers_types=[layer_type],
        sliding_window=4,
        mlp_only_layers=[0],
    )
    layer = IQuestQ1DecoderLayer(config, 0).eval()
    recorder = FitPositionRecorder()
    layer.self_attn.fa_v = recorder
    fit_positions = torch.tensor([0, 3, 6])

    result = layer(
        torch.arange(7),
        torch.randn(1, 7, config.hidden_size),
        collect_iquest_v_only=True,
        iquest_v_fit_positions=fit_positions,
    )

    assert result is None
    if forwards_fit_positions:
        assert recorder.fit_positions is fit_positions
    else:
        assert recorder.fit_positions is None


@pytest.mark.parametrize("layer_type", ["full_attention", "sliding_attention"])
@pytest.mark.parametrize("p_mode", ["eager", "exact_max", "ln2_aligned"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_query_tiling_matches_untiled_attention_and_keeps_whole_sequence_hooks(
    layer_type, p_mode, dtype, monkeypatch
):
    torch.manual_seed(20261209)
    attention = make_attention(layer_type, dtype)
    attention.qfa_p_scale = None if p_mode == "eager" else 448.0
    attention.qfa_p_ln2_aligned = p_mode == "ln2_aligned"

    hook_shapes = {name: [] for name in ("fa_q", "fa_k", "fa_v")}
    for name in hook_shapes:
        attention.add_module(name, nn.Identity())
        getattr(attention, name).register_forward_pre_hook(
            lambda _module, args, key=name: hook_shapes[key].append(tuple(args[0].shape))
        )

    positions = torch.tensor([0, 1, 2, 5, 6, 10, 11])
    hidden_states = torch.randn(2, len(positions), 16, dtype=dtype)

    replay_calls = []
    replay_name = "ln2_aligned_pv" if attention.qfa_p_ln2_aligned else "exact_max_pv"
    original_replay = getattr(model_module, replay_name)

    def inspect_replay(scores, values, **kwargs):
        replay_calls.append(
            (tuple(scores.shape), tuple(values.shape), tuple(kwargs["sink_logits"].shape))
        )
        return original_replay(scores, values, **kwargs)

    if p_mode != "eager":
        monkeypatch.setattr(model_module, replay_name, inspect_replay)

    monkeypatch.setattr(model_module, "_MAX_UNTILED_ATTENTION_TOKENS", len(positions))
    expected = attention(positions, hidden_states)
    for shapes in hook_shapes.values():
        shapes.clear()
    replay_calls.clear()

    monkeypatch.setattr(model_module, "_MAX_UNTILED_ATTENTION_TOKENS", 3)
    monkeypatch.setattr(model_module, "_LONG_ATTENTION_QUERY_TILE", 2)
    actual = attention(positions, hidden_states)

    if dtype == torch.float32 and p_mode != "eager":
        # Query-row GEMM tiling can change the last FP32 accumulation bit.
        torch.testing.assert_close(actual, expected, rtol=5e-7, atol=2e-8)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert hook_shapes == {
        "fa_q": [(2, 4, 7, 4)],
        "fa_k": [(2, 2, 7, 4)],
        "fa_v": [(2, 2, 7, 4)],
    }
    if p_mode != "eager":
        assert len(replay_calls) == 4
        assert all(score[-2] <= 2 and score[-1] == 7 for score, _, _ in replay_calls)
        assert all(value[-2] == 7 for _, value, _ in replay_calls)
        assert all(sink[-2] == score[-2] for score, _, sink in replay_calls)
