from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from msmodelslim.core.quantizer.linear import LinearQConfig, LinearQuantizer
from msmodelslim.model.iquest_q1.configuration_iquest_q1 import IQuestQ1Config
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1Attention, IQuestQ1MoE
from msmodelslim.model.iquest_q1.model_adapter import IQuestQ1ModelAdapter


def test_config_preserves_untied_embeddings():
    assert IQuestQ1Config().tie_word_embeddings is False
    assert IQuestQ1Config(tie_word_embeddings=True).tie_word_embeddings is True


def test_moe_calibration_uses_w4a8_projections_for_routed_rows():
    width = 32
    config = SimpleNamespace(num_experts=2, num_experts_per_tok=1, hidden_size=width, intermediate_size=width)
    moe = IQuestQ1MoE(config).to(dtype=torch.bfloat16)
    moe.capture_fused_weights(
        torch.zeros(2, 2 * width, width, dtype=torch.bfloat16),
        torch.zeros(2, width, width, dtype=torch.bfloat16),
    )
    qconfig = LinearQConfig.model_validate({
        "act": {"dtype": "mxfp8", "scope": "per_block", "symmetric": True, "method": "minmax"},
        "weight": {"dtype": "mxfp4", "scope": "per_block", "symmetric": True, "method": "minmax"},
    })

    def quantize(linear):
        linear.weight.fill_(0.25)
        quantizer = LinearQuantizer(qconfig)
        quantizer.setup(linear)
        return quantizer.deploy()

    with torch.no_grad():
        moe.router.weight[0].zero_()
        moe.router.weight[1].fill_(1)
        tokens = torch.ones(1, 2, width, dtype=torch.bfloat16)
        assert torch.count_nonzero(moe(tokens)) == 0
        fc = moe.experts.fc["1"]
        fc.gate_proj = quantize(fc.gate_proj)
        fc.up_proj = quantize(fc.up_proj)
        expert = moe.experts.proj["1"]
        expert.down_proj = quantize(expert.down_proj)
        rows = tokens.flatten(0, 1)
        expected = expert.down_proj(F.silu(fc.gate_proj(rows)) * fc.up_proj(rows))

        assert torch.count_nonzero(expected) > 0
        torch.testing.assert_close(moe(tokens), expected.reshape_as(tokens))


def test_k_center_observes_keys_and_exports_only_full_layers(tmp_path, monkeypatch):
    monkeypatch.delenv("IQUEST_MAX_LAYERS", raising=False)
    config = IQuestQ1Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1,
        head_dim=32, first_layers_types=["full_attention", "sliding_attention"],
    )
    full, swa = IQuestQ1Attention(config, 0), IQuestQ1Attention(config, 1)
    adapter = SimpleNamespace(
        config=config, _calibrate_k_center=True, _k_center_stats={}, _visit_limit=lambda: 2,
    )
    for layer in (full, swa):
        IQuestQ1ModelAdapter.inject_fa3_placeholders(adapter, "", layer, lambda _: True)
        # K is [batch, heads, tokens, channels]. Combine samples of different lengths.
        layer.fa_k(torch.full((1, 1, 2, 32), -2.0))
        layer.fa_k(torch.full((1, 1, 1, 32), 7.0))

    IQuestQ1ModelAdapter.ascendv1_save_postprocess(adapter, nn.Module(), str(tmp_path))
    outputs = list((tmp_path / "kv_center").glob("*.pt"))
    assert [file.name for file in outputs] == ["0.pt"]
    table = torch.load(outputs[0], weights_only=True)
    expected = torch.tensor([1.0, 11.0 / 3]).reshape(2, 1, 1).expand(2, 1, 32)
    torch.testing.assert_close(table, expected)
