"""Verify that fitted V and deployed dynamic Q/K feed the next calibration layer."""

import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.model.iquest_q1.configuration_iquest_q1 import IQuestQ1Config
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1DecoderLayer
from msmodelslim.model.iquest_q1.model_adapter import IQuestQ1AdapterConfig, IQuestQ1ModelAdapter
from msmodelslim.processor.quant.fa3.processor import FA3QuantProcessor, FA3QuantProcessorConfig


@torch.no_grad()
def test_propagate_finalized_full_and_swa_layer_with_single_observation_per_sample():
    config = IQuestQ1Config(hidden_size=32, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=32, dense_intermediate_size=64, mlp_only_layers=[0, 1],
                           first_layers_types=["full_attention", "sliding_attention"],
                           num_hidden_layers=2, enable_sink_attention=False)
    net = nn.Module()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net.layers = nn.ModuleList([IQuestQ1DecoderLayer(config, i).bfloat16() for i in range(2)])
        inputs = [torch.randn(1, n, 32).bfloat16() for n in (5, 7)]
    positions = [torch.arange(x.shape[1]) for x in inputs]
    adapter = object.__new__(IQuestQ1ModelAdapter)
    adapter._adapter_config = IQuestQ1AdapterConfig(swa_v_scale_fit=True)
    scheme = dict(dtype="mxfp8", scope="per_block", symmetric=True, method="minmax")
    cfg = FA3QuantProcessorConfig(details=dict(fa_q=scheme, fa_k=scheme,
                                               fa_v={**scheme, "scope": "per_channel"}))
    processor = FA3QuantProcessor(net, cfg, adapter)

    for i, layer in enumerate(net.layers):
        datas = [((pos, x), {}) for pos, x in zip(positions, inputs)]
        req = BatchProcessRequest(f"layers.{i}", layer, datas)
        processor.preprocess(req)
        observer = layer.self_attn.fa_v
        assert (observer.v_scale_fitter is not None) == (i == 1)
        seen_v, seen_q = [], []
        v_hook = observer.register_forward_pre_hook(lambda _, args: seen_v.append(args[0].clone()))
        q_hook = layer.self_attn.q_proj.register_forward_hook(lambda *_: seen_q.append(1))
        processor.process(req)
        assert req.outputs is None
        assert not seen_q
        assert observer._audit_calls == len(inputs)
        assert observer._audit_rows == 12
        for x, captured in zip(inputs, seen_v, strict=True):
            v = layer.self_attn.v_proj(layer.attention_norm(x))
            expected = v.view(1, x.shape[1], 1, config.head_dim).transpose(1, 2)
            assert torch.equal(captured, expected)
        processor.postprocess(req)
        v_hook.remove()
        q_hook.remove()
        assert len(seen_q) == len(inputs)
        assert observer._audit_calls == len(inputs)
        # Each following layer sees precisely the post-deployment output.
        for (args, _), propagated in zip(datas, req.outputs, strict=True):
            assert torch.equal(propagated, layer(*args))
        inputs = req.outputs
