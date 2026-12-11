"""CPU checks for IQuest-Q1's optional online Q/K Hadamard rotation."""

import math
from types import SimpleNamespace

import pytest
import torch
from scipy.linalg import hadamard
from torch import nn

import msmodelslim.model.iquest_q1.iquest_q1_model as iquest_model
from msmodelslim.ir.activation_dynamic import FakeQuantActivationPerBlock
from msmodelslim.ir.qal import QDType, QParam, QScheme, QScope
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1Attention
from msmodelslim.model.iquest_q1.qk_rotation import normalized_hadamard, rotate_qk


HEAD_DIM = 128


def attention_config(enable_sink=False):
    return SimpleNamespace(
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=HEAD_DIM,
        hidden_size=HEAD_DIM,
        rms_norm_eps=1e-6,
        enable_sink_attention=enable_sink,
        rope_theta=10000.0,
        rotary_dim=32,
    )


def identity_attention(enable_sink=False, dtype=torch.float32):
    attention = IQuestQ1Attention(attention_config(enable_sink), 0).to(dtype).eval()
    with torch.no_grad():
        identity = torch.eye(HEAD_DIM, dtype=dtype)
        attention.q_proj.weight.copy_(identity)
        attention.k_proj.weight.copy_(identity)
        attention.v_proj.weight.copy_(identity)
        attention.o_proj.weight.copy_(identity)
    return attention


class Capture(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, x):
        self.seen = x.detach().clone()
        return x


def cpu_mxfp8(x):
    scheme = QScheme(scope=QScope.PER_BLOCK, dtype=QDType.MXFP8, symmetric=True)
    return FakeQuantActivationPerBlock(QParam(scheme=scheme))(x)


def test_normalized_hadamard_matches_scipy_sylvester_and_va_rounding():
    # The integer pattern is exactly representable in BF16 and exercises every
    # row of scipy's Sylvester construction without relying on random signs.
    source = ((torch.arange(3 * HEAD_DIM) % 37) - 18).reshape(3, HEAD_DIM).to(torch.bfloat16)
    sylvester = torch.tensor(hadamard(HEAD_DIM), dtype=torch.float32)
    expected_fp32 = (source.float() @ sylvester) * (1.0 / math.sqrt(HEAD_DIM))

    rotated_qk = normalized_hadamard(source)
    assert rotated_qk.dtype == torch.bfloat16
    assert torch.equal(rotated_qk, expected_fp32.to(torch.bfloat16))

    # VA keeps the learned sink in FP32 after the same transform.
    rotated_sink = normalized_hadamard(source[0].float())
    assert rotated_sink.dtype == torch.float32
    torch.testing.assert_close(rotated_sink, expected_fp32[0], atol=0, rtol=0)
    assert rotate_qk(source, "none") is source
    with pytest.raises(ValueError, match="Unsupported IQuest Q/K rotation"):
        rotate_qk(source, "random")


def test_attention_rotates_after_norm_and_rope_before_fa_hooks():
    torch.manual_seed(7)
    attention = identity_attention()
    attention.fa_q = Capture()
    attention.fa_k = Capture()
    attention.fa_v = Capture()
    positions = torch.tensor([0, 11, 29])
    hidden = torch.randn(1, 3, HEAD_DIM)

    with torch.no_grad():
        assert attention.qfa_qk_rotation == "none"
        eager_output = attention(positions, hidden)
        eager_q = attention.fa_q.seen
        eager_k = attention.fa_k.seen
        eager_v = attention.fa_v.seen

        attention.qfa_qk_rotation = "hadamard"
        rotated_output = attention(positions, hidden)

    # Captured default tensors are the real post-norm/post-RoPE inputs.  The
    # opt-in path transforms exactly those tensors, while V is untouched.
    torch.testing.assert_close(attention.fa_q.seen, normalized_hadamard(eager_q), atol=0, rtol=0)
    torch.testing.assert_close(attention.fa_k.seen, normalized_hadamard(eager_k), atol=0, rtol=0)
    assert torch.equal(attention.fa_v.seen, eager_v)
    torch.testing.assert_close(rotated_output, eager_output, atol=3e-6, rtol=3e-6)


def test_exact_max_sink_uses_rotated_raw_query_and_fp32_rotated_sink(monkeypatch):
    attention = identity_attention(enable_sink=True, dtype=torch.bfloat16)
    attention.qfa_qk_rotation = "hadamard"
    attention.qfa_p_scale = 1.0
    attention.fa_q = nn.Linear(HEAD_DIM, HEAD_DIM, bias=False, dtype=torch.bfloat16)
    captured = {}

    def capture_exact_max(scores, values, p_scale, block_size, sink_logits):
        captured["scores"] = scores.detach().clone()
        captured["sink_logits"] = sink_logits.detach().clone()
        return values.new_zeros((*scores.shape[:-1], values.shape[-1]))

    monkeypatch.setattr(iquest_model, "exact_max_pv", capture_exact_max)
    with torch.no_grad():
        attention.fa_q.weight.zero_()
        attention.sink_k.copy_(torch.linspace(-1.75, 2.25, HEAD_DIM).to(torch.bfloat16))
        sink_before = attention.sink_k.detach().clone()
        hidden = (((torch.arange(HEAD_DIM) * 13) % 47) - 23).reshape(1, 1, -1).to(torch.bfloat16)
        positions = torch.tensor([0])

        raw_q = attention.q_norm(attention.q_proj(hidden).view(1, 1, 1, HEAD_DIM))
        raw_q = normalized_hadamard(raw_q.transpose(1, 2))
        rotated_sink_fp32 = normalized_hadamard(attention.sink_k.float())
        expected_sink = (
            raw_q.float() * rotated_sink_fp32.view(1, 1, 1, HEAD_DIM)
        ).sum(-1, keepdim=True) * attention.scaling

        attention(positions, hidden)

    # fa_q produces zero, so a sink computed from the post-FA tensor would be
    # zero.  exact-max instead receives the rotated, pre-FA raw Q.
    assert torch.count_nonzero(captured["scores"]) == 0
    torch.testing.assert_close(captured["sink_logits"], expected_sink, atol=0, rtol=0)
    assert torch.count_nonzero(captured["sink_logits"]) > 0
    assert torch.equal(attention.sink_k, sink_before)

    # Guard the VA-specific FP32 sink rule against an accidental BF16 round.
    rounded_sink = normalized_hadamard(attention.sink_k).float()
    rounded_result = (raw_q.float() * rounded_sink.view(1, 1, 1, HEAD_DIM)).sum(-1, keepdim=True)
    rounded_result = rounded_result * attention.scaling
    assert not torch.equal(captured["sink_logits"], rounded_result)


def test_online_hadamard_recovers_known_mxfp8_outlier_drop_on_cpu():
    q = torch.tensor([0.015625 * ((index % 7) - 3) for index in range(HEAD_DIM)])
    k = torch.tensor([0.015625 * ((index % 5) - 2) for index in range(HEAD_DIM)])
    q[0], k[0] = 11.0, 7.7
    q = q.reshape(1, 1, 1, HEAD_DIM)
    k = k.reshape(1, 1, 1, HEAD_DIM)

    reference = (q.double() * k.double()).sum()
    unrotated = (cpu_mxfp8(q).double() * cpu_mxfp8(k).double()).sum()
    rotated_q = cpu_mxfp8(normalized_hadamard(q))
    rotated_k = cpu_mxfp8(normalized_hadamard(k))
    rotated = (rotated_q.double() * rotated_k.double()).sum()

    unrotated_error = (unrotated - reference).abs()
    rotated_error = (rotated - reference).abs()
    assert unrotated_error > 7.0
    assert rotated_error < unrotated_error * 0.1
