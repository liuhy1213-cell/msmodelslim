"""Exercise IQuest routed-expert up/down AWQ through the real Flex processor."""

from math import isfinite
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1DecoderLayer
from msmodelslim.model.iquest_q1.model_adapter import IQuestQ1ModelAdapter
from msmodelslim.processor.anti_outlier.flex_smooth.alpha_beta_search import FlexAWQSSZAlphaBetaSearcher
from msmodelslim.processor.anti_outlier.flex_smooth.processor import StatKey
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor


@pytest.mark.parametrize("search", [False, True], ids=["fixed-scale", "mx-search"])
@torch.no_grad()
def test_iquest_awq_on_routed_expert_preserves_storage_and_skips_unused(search, monkeypatch):
    torch.manual_seed(109)
    config = SimpleNamespace(num_hidden_layers=2, hidden_size=32, head_dim=8, num_attention_heads=4,
                             num_key_value_heads=2, rope_theta=10000.0, rms_norm_eps=1e-6,
                             mlp_only_layers=[0], num_experts=2, num_experts_per_tok=1, intermediate_size=32)
    adapter = object.__new__(IQuestQ1ModelAdapter)
    adapter.config = config
    layer = IQuestQ1DecoderLayer(config, 1).bfloat16().eval()
    moe = layer.mlp
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Identity(), layer])
    # Aliased 2D modules are a supported view of IQuest's packed checkpoint.
    packed_fc = torch.randn(2, 64, 32).bfloat16() * 0.125
    packed_down = torch.randn(2, 32, 32).bfloat16() * 0.125
    packed_fc[0, 32].zero_()  # Dead intermediate activation channel.
    for e in range(2):
        fc = moe.experts.fc[str(e)]
        fc.gate_proj.weight = nn.Parameter(packed_fc[e, :32])
        fc.up_proj.weight = nn.Parameter(packed_fc[e, 32:])
        moe.experts.proj[str(e)].down_proj.weight = nn.Parameter(packed_down[e])
    moe.capture_fused_weights(packed_fc, packed_down)
    layer.self_attn.o_proj.weight.zero_()
    moe.router.weight[0].fill_(1)
    moe.router.weight[1].fill_(-1)
    positions = torch.arange(6)
    hidden = (torch.rand(1, 6, 32) + 0.25).bfloat16()
    before = layer(positions, hidden)
    old_fc, old_down = packed_fc.clone(), packed_down.clone()
    q = {"dtype": "mxfp8", "scope": "per_block", "symmetric": True, "method": "minmax"}
    recipe = {"type": "flex_awq_ssz", "qconfig": {"act": q, "weight": q}, "enable_subgraph_type": ["up-down"],
              "include": ["model.layers.*.mlp.experts.fc.*.up_proj"]}
    if not search:
        recipe["alpha"] = 0.5
    processor = AutoSessionProcessor.from_config(model, AutoProcessorConfig.model_validate(recipe), adapter)
    request = BatchProcessRequest("model.layers.1", layer, datas=[((positions, hidden), {})], outputs=[])
    trials = []
    evaluate = FlexAWQSSZAlphaBetaSearcher.evaluate_alpha_beta

    def record_loss(self, act, linear, alpha, **kwargs):
        loss = evaluate(self, act, linear, alpha, **kwargs)
        trials.append((alpha, loss))
        return loss

    monkeypatch.setattr(FlexAWQSSZAlphaBetaSearcher, "evaluate_alpha_beta", record_loss)
    processor.preprocess(request)
    assert moe.use_expert_modules_for_calibration
    processor.process(request)
    stats = processor.stats_collector.act_stats
    key = "model.layers.1.mlp.experts.proj.0.down_proj"
    assert set(stats) == {key}
    activation = torch.cat(stats[key][StatKey.TENSOR])
    assert activation.shape == (6, 32)
    assert torch.count_nonzero(activation[:, 0]) == 0
    processor.postprocess(request)

    if search:
        assert len(trials) > 1 and trials[0][0] == 0
        assert all(isfinite(loss) for _, loss in trials)
        alpha = min(trials, key=lambda item: item[1])[0]
    else:
        assert not trials
        alpha = 0.5
    means = activation.float().abs().mean(0)
    scale = torch.where(means > 0, means.pow(alpha).clamp_min(1e-5), 1.0).bfloat16()
    assert scale[0].item() == 1
    assert torch.equal(packed_fc[0, 32:], old_fc[0, 32:] * (1.0 / scale[:, None]))
    assert torch.equal(packed_down[0], old_down[0] * scale)
    assert torch.equal(packed_fc[0, :32], old_fc[0, :32])
    assert torch.equal(packed_fc[1], old_fc[1]) and torch.equal(packed_down[1], old_down[1])
    assert moe.experts.fc["0"].up_proj.weight.data_ptr() == packed_fc[0, 32:].data_ptr()
    assert moe.experts.proj["0"].down_proj.weight.data_ptr() == packed_down[0].data_ptr()
    if not search:
        assert not torch.equal(packed_down[0], old_down[0])
    after = layer(positions, hidden)
    assert (after.float() - before.float()).norm() <= 0.01 * before.float().norm()
