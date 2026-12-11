"""CPU checks for IQuest-Q1's QFA probability replay."""

import math
from types import SimpleNamespace

import pytest
import torch

from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1Attention
from msmodelslim.model.iquest_q1.qfa_p import exact_max_pv, ln2_aligned_pv


def e4m3fn_value(code):
    exponent, fraction = divmod(code, 8)
    if exponent == 0:
        return fraction * 2**-9
    return (1 + fraction / 8) * 2 ** (exponent - 7)


def nearest_e4m3fn(x):
    # Positive finite E4M3FN codes. Ties choose the code with an even significand.
    codes = range(127)
    closest = min(codes, key=lambda c: (abs(x - e4m3fn_value(c)), c % 2))
    return e4m3fn_value(closest)


def scalar_oracle(scores, values, p_scale, block_size, sink, *, align_max=False):
    """Reconstruct each key's coefficient in final-row coordinates without a running accumulator."""
    output = values.new_zeros((*scores.shape[:-1], values.shape[-1]))
    for b, h, q in torch.cartesian_prod(*(torch.arange(n) for n in scores.shape[:-1])).tolist():
        row = scores[b, h, q].tolist()
        maximum = max(row)
        if maximum == -math.inf:
            continue
        total = sum(math.exp(s - maximum) for s in row)
        factors = []
        for key, s in enumerate(row):
            if s == -math.inf:
                factors.append(0.0)
                continue
            end = (key // block_size + 1) * block_size
            prefix_max = max(row[:end])
            if align_max:
                ln2 = math.log(2)
                prefix_max = math.ceil(prefix_max / ln2) * ln2
            rounded = nearest_e4m3fn(p_scale * math.exp(s - prefix_max))
            factors.append(rounded * math.exp(prefix_max - maximum) / (p_scale * total))
        raw = torch.tensor(factors, dtype=torch.float64) @ values[b, h].double()
        native_output = raw.to(values.dtype)
        if sink is not None:
            # The deployed kernel's returned LSE represents the unscaled exponential mass.
            keep = total / (total + math.exp(sink[b, h, q, 0].item() - maximum))
            native_output = (native_output.double() * keep).to(values.dtype)
        output[b, h, q] = native_output
    return output


@pytest.mark.parametrize("p_scale", [1.0, 448.0])
def test_quantize_unnormalized_numerator_only(p_scale):
    scores = torch.tensor([[[[0.0, math.log(0.603)]]]])
    values = torch.eye(2).reshape(1, 1, 2, 2)
    raw_second = scores[0, 0, 0, 1].exp().item()
    rounded_second = nearest_e4m3fn(raw_second * p_scale) / p_scale
    expected = torch.tensor([1.0, rounded_second]) / (1.0 + raw_second)
    actual = exact_max_pv(scores, values, p_scale=p_scale, block_size=16)
    torch.testing.assert_close(actual.flatten(), expected, atol=1e-7, rtol=1e-6)
    # The coefficients reveal both a rounded denominator and premature normalization.
    assert abs(actual.sum().item() - 1.0) > 0.005
    post_softmax = torch.tensor([nearest_e4m3fn(p.item() * p_scale) / p_scale
                                 for p in scores.softmax(-1).flatten()])
    assert not torch.allclose(actual.flatten(), post_softmax, atol=1e-3)


@pytest.mark.parametrize("p_scale", [1.0, 448.0])
@pytest.mark.parametrize("window", [None, 2], ids=["causal", "sliding_window"])
@pytest.mark.parametrize("replay", [exact_max_pv, ln2_aligned_pv])
def test_prefix_maximum_mask_and_learned_sink(p_scale, window, replay):
    # K=7 leaves an incomplete last block. The maximum first stays in an old
    # block, then moves to a later block. The SWA rows may start fully masked.
    logits = torch.tensor([1.1, 0.6, -2.1, -1.3, 1.9, 3.6, 0.3])
    scores = torch.stack([logits, -logits]).reshape(1, 2, 1, 7).expand(1, 2, 7, 7).clone()
    q = torch.arange(7)[:, None]
    k = torch.arange(7)[None, :]
    visible = k <= q
    if window is not None:
        visible &= q - k < window
    scores.masked_fill_(~visible, -torch.inf)
    inputs = torch.eye(7).expand(1, 2, 7, 7).to(torch.bfloat16)
    sink = torch.linspace(-1.4, 2.8, 14).reshape(1, 2, 7, 1)
    actual = replay(scores, inputs, p_scale=p_scale, block_size=2, sink_logits=sink)
    expected = scalar_oracle(scores, inputs, p_scale, 2, sink, align_max=replay is ln2_aligned_pv)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_ln2_aligned_rescales_first_block_by_exact_power_of_two():
    scores = torch.tensor([[[[0.2, -0.8, 0.9, 0.5]]]])
    values = torch.eye(4).reshape(1, 1, 4, 4)
    actual = ln2_aligned_pv(scores, values, p_scale=448, block_size=2)
    # The running grid moves from ln(2) to 2*ln(2); only the first block
    # contributes to output channel zero, with a factor of exactly 1/2.
    ln2 = math.log(2)
    first = nearest_e4m3fn(448 * math.exp(scores.flatten()[0].item() - ln2))
    denominator = 448 * sum(math.exp(s - 2 * ln2) for s in scores.flatten().tolist())
    torch.testing.assert_close(actual.flatten()[0], torch.tensor(0.5 * first / denominator))
    torch.testing.assert_close(actual, scalar_oracle(scores, values, 448, 2, None, align_max=True))
    assert not torch.allclose(actual, exact_max_pv(scores, values, p_scale=448, block_size=2))


@pytest.mark.parametrize("p_scale", [1.0, 448.0])
@pytest.mark.parametrize("replay", [exact_max_pv, ln2_aligned_pv])
def test_sink_receives_unscaled_lse_and_empty_rows(p_scale, replay):
    scores = torch.tensor([[[[-torch.inf] * 4, [-torch.inf, -torch.inf, 0.0, -torch.inf]]]])
    sink = torch.zeros(1, 1, 2, 1)
    values = torch.ones(1, 1, 4, 1)
    actual = replay(scores, values, p_scale=p_scale, block_size=2, sink_logits=sink)
    torch.testing.assert_close(actual.flatten(), torch.tensor([0.0, 0.5]))
    if p_scale == 448:
        scaled_lse_result = 448.0 / 449.0
        assert abs(actual.flatten()[1].item() - scaled_lse_result) > 0.49


def test_sink_applied_after_bfloat16_output_rounding():
    scores = torch.tensor([[[[0.0, math.log(0.603)]]]])
    values = torch.tensor([1.0, 3.0], dtype=torch.bfloat16).reshape(1, 1, 2, 1)
    sink = torch.full((1, 1, 1, 1), -0.8)
    actual = exact_max_pv(scores, values, p_scale=1, block_size=2, sink_logits=sink)
    # Native BF16 PV is 1.796875; applying sink before its cast gives 1.3984375 instead.
    assert actual.dtype == torch.bfloat16
    assert actual.item() == 1.40625


@pytest.mark.parametrize("window", [None, 2], ids=["full", "swa"])
def test_iquest_attention_default_and_exact_max_forward(window):
    config = SimpleNamespace(
        num_attention_heads=1, num_key_value_heads=1, head_dim=2, hidden_size=2,
        rms_norm_eps=1e-6, enable_sink_attention=True, rope_theta=10000.0,
        use_hybrid_layers=window is not None, num_hidden_layers=1, sliding_window=window,
        first_layers_types=["sliding_attention"],
    )
    attn = IQuestQ1Attention(config, 0).to(torch.bfloat16).eval()
    with torch.no_grad():
        attn.q_proj.weight.zero_()
        attn.k_proj.weight.zero_()
        attn.v_proj.weight.copy_(torch.eye(2))
        attn.o_proj.weight.copy_(torch.eye(2))
        x = torch.tensor([[[1.0, -1.0], [4.0, 3.0], [-4.0, 5.0]]], dtype=torch.bfloat16)
        pos = torch.arange(3)
        default = attn(pos, x)
        assert attn.qfa_p_scale is None
        attn.qfa_p_scale = 448
        simulated = attn(pos, x)
    # All logits including the sink are zero. Count exactly the visible keys.
    expected_default = torch.empty_like(x)
    expected_simulated = torch.empty_like(x)
    for i in range(x.shape[1]):
        visible = x[0, max(0, i + 1 - (window or x.shape[1])):i + 1]
        n = len(visible)
        p = torch.full((1, n), 1.0 / (n + 1), dtype=x.dtype)
        expected_default[0, i] = p @ visible
        native = visible.float().mean(dim=0).to(x.dtype)
        expected_simulated[0, i] = native.float() * (n / (n + 1))
    torch.testing.assert_close(default, expected_default, atol=0, rtol=0)
    torch.testing.assert_close(simulated, expected_simulated, atol=0, rtol=0)
    assert not torch.equal(default, simulated)


def test_exact_max_uses_query_before_fa_q_for_sink():
    config = SimpleNamespace(num_attention_heads=1, num_key_value_heads=1, head_dim=2,
                             hidden_size=2, rms_norm_eps=1e-6, enable_sink_attention=True,
                             rope_theta=10000.0)
    attn = IQuestQ1Attention(config, 0).to(torch.bfloat16).eval()
    # A zeroing FA3 hook makes the raw and attention queries distinguishable.
    attn.fa_q = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        attn.q_proj.weight.copy_(torch.eye(2))
        attn.k_proj.weight.zero_()
        attn.fa_q.weight.zero_()
        attn.v_proj.weight.copy_(torch.eye(2))
        attn.o_proj.weight.copy_(torch.eye(2))
        attn.sink_k.fill_(1.0)
        x = torch.ones(1, 1, 2, dtype=torch.bfloat16)
        pos = torch.tensor([0])
        eager = attn(pos, x)
        attn.qfa_p_scale = 1
        simulated = attn(pos, x)
    torch.testing.assert_close(eager, torch.full_like(x, 0.5), atol=0, rtol=0)
    # Only one key, with score zero. Raw Q gives a sink logit sqrt(2).
    expected = torch.full_like(x, 1.0 / (1.0 + math.exp(math.sqrt(2))))
    torch.testing.assert_close(simulated, expected, atol=0, rtol=0)
