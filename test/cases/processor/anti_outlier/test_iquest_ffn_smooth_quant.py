"""CPU regressions for the real IQuest-Q1 FFN SmoothQuant path."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.model.iquest_q1.configuration_iquest_q1 import IQuestQ1Config
from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1Model, IQuestQ1MoE
from msmodelslim.processor.anti_outlier.iquest_ffn_smooth_quant.processor import (
    IQuestFFNSmoothQuantProcessor,
    IQuestFFNSmoothQuantProcessorConfig,
)


@dataclass
class _Observation:
    output: torch.Tensor
    logits: torch.Tensor
    experts: torch.Tensor


def _cache(mlp: IQuestQ1MoE, name: str) -> torch.Tensor:
    tensor = mlp.__dict__.get(name)
    assert isinstance(tensor, torch.Tensor)
    return tensor


def _install_fused_weights(mlp: IQuestQ1MoE) -> None:
    factors = mlp.experts.fc["0"].gate_proj.weight.new_tensor([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
    with torch.no_grad():
        mlp.router.weight.mul_(factors.to(mlp.router.weight))
        for fc in mlp.experts.fc.values():
            fc.gate_proj.weight.mul_(factors)
            fc.up_proj.weight.mul_(factors)
        gates = torch.stack([fc.gate_proj.weight.detach().clone() for fc in mlp.experts.fc.values()])
        ups = torch.stack([fc.up_proj.weight.detach().clone() for fc in mlp.experts.fc.values()])
        downs = torch.stack([proj.down_proj.weight.detach().clone() for proj in mlp.experts.proj.values()])
        mlp.capture_fused_weights(torch.cat((gates, ups), dim=1), downs)
    # One exact alias exercises de-duplication; other Linears stay independent.
    mlp.experts.fc["0"].gate_proj.weight = nn.Parameter(_cache(mlp, "_gate3")[0], requires_grad=False)


def _model(dtype=torch.float32, *, router_dtype=None, zero_attention=True) -> IQuestQ1Model:
    torch.manual_seed(20261203)
    config = IQuestQ1Config(
        vocab_size=32, hidden_size=8, intermediate_size=6, dense_intermediate_size=12,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        num_experts=21, num_experts_per_tok=20,
        mlp_only_layers=[0],
        use_hybrid_layers=False, rotary_dim=4, enable_sink_attention=True, tie_word_embeddings=False,
    )
    model = IQuestQ1Model(config).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.feed_forward_norm.weight.copy_(torch.tensor([8, 4, 2, 1, .5, .25, .125, .0625]))
            if zero_attention:
                for projection in (
                    layer.self_attn.q_proj, layer.self_attn.k_proj,
                    layer.self_attn.v_proj, layer.self_attn.o_proj,
                ):
                    projection.weight.zero_()
                layer.self_attn.sink_k.zero_()
    model.to(dtype=dtype)
    router_dtype = dtype if router_dtype is None else router_dtype
    for layer in model.model.layers:
        if isinstance(layer.mlp, IQuestQ1MoE):
            layer.mlp.router.to(dtype=router_dtype)
            _install_fused_weights(layer.mlp)
    return model


def _observe(layer: nn.Module, hidden: torch.Tensor, *, full_layer: bool = False) -> _Observation:
    assert isinstance(layer.mlp, IQuestQ1MoE)
    with torch.no_grad():
        if full_layer:
            normed = []
            hook = lambda _module, _inputs, output: normed.append(output.detach().clone())
            handle = layer.feed_forward_norm.register_forward_hook(hook)
            try:
                output = layer(torch.arange(hidden.shape[1]), hidden).clone()
            finally:
                handle.remove()
            assert len(normed) == 1
            ffn_input = normed[0]
        else:
            ffn_input = layer.feed_forward_norm(hidden)
            output = layer.mlp(ffn_input).clone()
        logits = F.linear(ffn_input.float(), layer.mlp.router.weight.float())
    return _Observation(output, logits, logits.topk(layer.mlp.top_k, dim=-1).indices)


def _request(model: IQuestQ1Model, layer_idx: int, hidden: torch.Tensor) -> BatchProcessRequest:
    return BatchProcessRequest(
        name=f"model.layers.{layer_idx}", module=model.model.layers[layer_idx],
        datas=[((torch.arange(hidden.shape[1]), hidden), {})],
    )


def _run(model, layer_idx, hidden, config=None) -> None:
    processor = IQuestFFNSmoothQuantProcessor(model, config or IQuestFFNSmoothQuantProcessorConfig(), object())
    request = _request(model, layer_idx, hidden)
    processor.preprocess(request)
    processor.process(request)
    processor.postprocess(request)


def _state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _assert_state(state: dict[str, torch.Tensor], module: nn.Module) -> None:
    assert state.keys() == module.state_dict().keys()
    for name, expected in state.items():
        torch.testing.assert_close(module.state_dict()[name], expected, rtol=0, atol=0)


@pytest.fixture
def fp32_model() -> IQuestQ1Model:
    return _model()


def test_fp32_equivalence_mutation_boundaries_and_weight_surfaces(fp32_model: IQuestQ1Model) -> None:
    model, layer = fp32_model, fp32_model.model.layers[1]
    mlp = layer.mlp
    assert isinstance(mlp, IQuestQ1MoE)
    sample = torch.randn(2, 3, model.config.hidden_size)
    gate3, up3, down3 = (_cache(mlp, name) for name in ("_gate3", "_up3", "_down3"))
    alias = mlp.experts.fc["0"].gate_proj.weight
    independent = mlp.experts.fc["1"].gate_proj.weight
    assert gate3.untyped_storage().data_ptr() == up3.untyped_storage().data_ptr()
    assert alias.untyped_storage().data_ptr() == gate3.untyped_storage().data_ptr()
    assert independent.untyped_storage().data_ptr() != gate3.untyped_storage().data_ptr()

    before = _observe(layer, sample)
    changed_before = [x.clone() for x in (layer.feed_forward_norm.weight, mlp.router.weight, gate3, up3)]
    down_before, attention_before = down3.clone(), _state(layer.self_attn)
    pointers = alias.data_ptr(), independent.data_ptr()
    _run(model, 1, sample)
    after = _observe(layer, sample)

    torch.testing.assert_close(after.output, before.output, rtol=4e-5, atol=4e-6)
    torch.testing.assert_close(after.logits, before.logits, rtol=2e-5, atol=2e-6)
    assert torch.equal(after.experts, before.experts)
    assert mlp.num_experts >= 21 and mlp.top_k == model.config.num_experts_per_tok == 20
    changed_after = (layer.feed_forward_norm.weight, mlp.router.weight, gate3, up3)
    assert all(not torch.equal(old, new) for old, new in zip(changed_before, changed_after))
    torch.testing.assert_close(down3, down_before, rtol=0, atol=0)
    _assert_state(attention_before, layer.self_attn)
    assert (alias.data_ptr(), independent.data_ptr()) == pointers
    for expert in range(mlp.num_experts):
        torch.testing.assert_close(mlp.experts.fc[str(expert)].gate_proj.weight, gate3[expert])
        torch.testing.assert_close(mlp.experts.fc[str(expert)].up_proj.weight, up3[expert])
        torch.testing.assert_close(mlp.experts.proj[str(expert)].down_proj.weight, down3[expert])


@pytest.mark.parametrize("router_dtype", [torch.bfloat16, torch.float32], ids=["bf16-router", "fp32-router"])
def test_bf16_layer_precision_and_margin_safe_topk(router_dtype: torch.dtype) -> None:
    model = _model(torch.bfloat16, router_dtype=router_dtype, zero_attention=False)
    layer, mlp = model.model.layers[1], model.model.layers[1].mlp
    assert isinstance(mlp, IQuestQ1MoE)
    with torch.no_grad():
        mlp.router.weight.zero_()
        mlp.router.weight[: mlp.top_k, 0] = torch.linspace(1, 2, mlp.top_k)
        mlp.router.weight[mlp.top_k :, 0] = -2
    sample = torch.tensor([[[8, 1, -1, .5, -.5, .25, -.25, .125],
                            [7, -1, .5, 1, -.25, .5, .25, -.125]]], dtype=torch.bfloat16)
    bf16_weights = (
        layer.feed_forward_norm.weight, mlp.experts.fc["0"].gate_proj.weight,
        mlp.experts.proj["0"].down_proj.weight,
        *(_cache(mlp, name) for name in ("_gate3", "_up3", "_down3")),
    )
    assert all(weight.dtype == torch.bfloat16 for weight in bf16_weights)
    assert mlp.router.weight.dtype == router_dtype

    before = _observe(layer, sample, full_layer=True)
    ranked = before.logits.sort(dim=-1, descending=True).values
    assert before.logits.dtype == torch.float32
    assert (ranked[..., mlp.top_k - 1] - ranked[..., mlp.top_k]).amin().item() > 1
    _run(model, 1, sample)
    after = _observe(layer, sample, full_layer=True)

    torch.testing.assert_close(after.logits, before.logits, rtol=2e-2, atol=2e-2)
    assert torch.equal(after.experts.sort(-1).values, before.experts.sort(-1).values)
    torch.testing.assert_close(after.output.float(), before.output.float(), rtol=2e-2, atol=2e-2)


def test_zero_channels_use_identity_scale(fp32_model: IQuestQ1Model) -> None:
    layer, sample = fp32_model.model.layers[1], torch.randn(2, 3, fp32_model.config.hidden_size)
    mlp = layer.mlp
    assert isinstance(mlp, IQuestQ1MoE)
    with torch.no_grad():
        layer.feed_forward_norm.weight[0] = 0
        mlp.router.weight[:, 1] = 0
        for expert in range(mlp.num_experts):
            mlp.experts.fc[str(expert)].gate_proj.weight[:, 1] = 0
            mlp.experts.fc[str(expert)].up_proj.weight[:, 1] = 0
        _cache(mlp, "_gate3")[:, :, 1] = 0
        _cache(mlp, "_up3")[:, :, 1] = 0
    tracked = (layer.feed_forward_norm.weight[:2], mlp.router.weight[:, :2],
               _cache(mlp, "_gate3")[:, :, :2], _cache(mlp, "_up3")[:, :, :2])
    tracked_before = [tensor.clone() for tensor in tracked]
    before = _observe(layer, sample)
    _run(fp32_model, 1, sample)
    after = _observe(layer, sample)
    for expected, actual in zip(tracked_before, tracked):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.isfinite(actual).all()
    torch.testing.assert_close(after.output, before.output, rtol=4e-5, atol=4e-6)
    torch.testing.assert_close(after.logits, before.logits, rtol=2e-5, atol=2e-6)


def test_layer_scope_and_skip_forward_policy(fp32_model, monkeypatch: pytest.MonkeyPatch) -> None:
    model, sample = fp32_model, torch.randn(1, 3, fp32_model.config.hidden_size)
    before = [_state(layer) for layer in model.model.layers]
    excluded_cache = {name: _cache(model.model.layers[2].mlp, name).clone()
                      for name in ("_gate3", "_up3", "_down3")}
    config = IQuestFFNSmoothQuantProcessorConfig(
        include=["model.layers.{0,1}.feed_forward_norm"], forward_on_skip=False
    )
    processor = IQuestFFNSmoothQuantProcessor(model, config, adapter=object())
    sentinel, calls = object(), 0
    original_forward = model.model.layers[2].forward

    def counted_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model.model.layers[2], "forward", counted_forward)
    requests = []
    for layer_idx in range(3):
        request = _request(model, layer_idx, sample)
        request.outputs = [sentinel]
        processor.preprocess(request)
        processor.process(request)
        processor.postprocess(request)
        requests.append(request)

    _assert_state(before[0], model.model.layers[0])
    _assert_state(before[2], model.model.layers[2])
    for name, expected in excluded_cache.items():
        torch.testing.assert_close(_cache(model.model.layers[2].mlp, name), expected, rtol=0, atol=0)
    assert not torch.equal(model.model.layers[1].feed_forward_norm.weight,
                           before[1]["feed_forward_norm.weight"])
    assert requests[1].outputs[0] is not sentinel
    assert requests[2].outputs[0] is sentinel and calls == 0

    # Standalone/default use still propagates an unmatched layer.
    default = IQuestFFNSmoothQuantProcessor(
        model, IQuestFFNSmoothQuantProcessorConfig(include=["model.layers.1"]), adapter=object()
    )
    propagated = _request(model, 2, sample)
    default.preprocess(propagated)
    default.process(propagated)
    default.postprocess(propagated)
    assert calls == 1 and propagated.outputs
    assert IQuestFFNSmoothQuantProcessorConfig().type == "iquest_ffn_smooth_quant"
