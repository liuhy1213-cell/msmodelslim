"""V calibration must propagate the deployed expert computation to later layers."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from msmodelslim.core.quantizer.linear import LinearQConfig, LinearQuantizer
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1MoE


def test_v_calibration_uses_deployed_expert_modules():
    with torch.random.fork_rng():
        torch.manual_seed(97)
        moe = IQuestQ1MoE(SimpleNamespace(
            num_experts=1, num_experts_per_tok=1, hidden_size=32, intermediate_size=32,
        )).bfloat16()
        inputs = torch.randn(1, 5, 32).bfloat16()
    fc = moe.experts.fc["0"]
    proj = moe.experts.proj["0"]
    moe.capture_fused_weights(torch.cat((fc.gate_proj.weight, fc.up_proj.weight)).unsqueeze(0),
                              proj.down_proj.weight.detach().clone().unsqueeze(0))
    q = dict(scope="per_block", dtype="mxfp8", symmetric=True, method="minmax")
    with torch.no_grad():
        original = moe(inputs)
        for parent, name in [(fc, "gate_proj"), (fc, "up_proj"), (proj, "down_proj")]:
            quantizer = LinearQuantizer(LinearQConfig(act=q, weight=q))
            quantizer.setup(getattr(parent, name))
            setattr(parent, name, quantizer.deploy())
        assert torch.equal(moe(inputs), original)
        moe.use_expert_modules_for_calibration = True
        expected = proj.down_proj(F.silu(fc.gate_proj(inputs[0])) * fc.up_proj(inputs[0]))
        assert torch.equal(moe(inputs)[0], expected)
        assert not torch.equal(original[0], expected)
