from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from msmodelslim.core.quantizer.linear import LinearQConfig, LinearQuantizer
from msmodelslim.model.iquest_q1.configuration_iquest_q1 import IQuestQ1Config, parse_moe_layer_ids
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1Attention, IQuestQ1MoE
from msmodelslim.model.iquest_q1.model_adapter import IQuestQ1ModelAdapter
from msmodelslim.utils.config_map import ConfigSet
from script.quantize.prepare_iquest_q1_w4a4c8 import build_recipe


def test_config_preserves_untied_embeddings():
    assert IQuestQ1Config().tie_word_embeddings is False
    assert IQuestQ1Config(tie_word_embeddings=True).tie_word_embeddings is True


@pytest.mark.parametrize("act_dtype", ["mxfp8", "mxfp4"])
def test_moe_calibration_uses_quantized_projections_for_routed_rows(act_dtype):
    width = 32
    config = SimpleNamespace(num_experts=2, num_experts_per_tok=1, hidden_size=width, intermediate_size=width)
    moe = IQuestQ1MoE(config).to(dtype=torch.bfloat16)
    moe.capture_fused_weights(
        torch.zeros(2, 2 * width, width, dtype=torch.bfloat16),
        torch.zeros(2, width, width, dtype=torch.bfloat16),
    )
    qconfig = LinearQConfig.model_validate({
        "act": {"dtype": act_dtype, "scope": "per_block", "symmetric": True, "method": "minmax"},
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


def test_mixed_recipe_limits_w4a4_to_selected_moe_experts():
    cfg = IQuestQ1Config(num_hidden_layers=12, mlp_only_layers=[0, 5])
    w4a8, w4a4, fa3 = build_recipe(parse_moe_layer_ids("1, 10", cfg))["spec"]["process"]
    w4a8_include, w4a8_exclude = ConfigSet(w4a8["include"]), ConfigSet(w4a8["exclude"])
    w4a4_include = ConfigSet(w4a4["include"])
    assert w4a4["qconfig"]["act"]["dtype"] == "mxfp4"
    assert w4a8["qconfig"]["act"]["dtype"] == "mxfp8"
    assert w4a4["qconfig"]["weight"] == w4a8["qconfig"]["weight"]
    for target in ("model.layers.1.mlp.experts.fc.7.gate_proj", "model.layers.10.mlp.experts.proj.3.down_proj"):
        assert target in w4a4_include and target in w4a8_exclude
    for target in ("model.layers.11.mlp.experts.fc.7.up_proj", "model.layers.1.self_attn.q_proj",
                   "model.layers.5.mlp.gate_proj"):
        assert target in w4a8_include and target not in w4a8_exclude and target not in w4a4_include
    assert fa3["type"] == "fa3_quant" and fa3["include"] == ["model.layers.*.self_attn"]


@pytest.mark.parametrize("selection", ["", "-1", "1,", "0", "5", "12", "1,1"])
def test_moe_layer_selection_rejects_invalid_ids(selection):
    cfg = IQuestQ1Config(num_hidden_layers=12, mlp_only_layers=[0, 5])
    with pytest.raises(ValueError):
        parse_moe_layer_ids(selection, cfg)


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
