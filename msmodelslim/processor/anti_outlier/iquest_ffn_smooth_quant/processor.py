#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Any, List, Literal, Optional, Set, Tuple, Type

import torch
from pydantic import AfterValidator, Field
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import InvalidModelError, MisbehaviorError, UnsupportedError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation import pydantic as pydtc

if TYPE_CHECKING:
    from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1DecoderLayer, IQuestQ1MoE


_CHUNK_ROWS = 1024
_RegionKey = Tuple[str, Optional[int], int, int, Tuple[int, ...], Tuple[int, ...], torch.dtype]


class IQuestFFNSmoothQuantProcessorConfig(AutoProcessorConfig):
    """IQuest-Q1 MoE FFN-input SmoothQuant configuration.

    ``include`` and ``exclude`` match layer names such as ``model.layers.70``.
    The full ``model.layers.70.feed_forward_norm`` name is accepted too.
    """

    type: Literal["iquest_ffn_smooth_quant"] = Field(
        default="iquest_ffn_smooth_quant",
        description="Processor type, fixed to `iquest_ffn_smooth_quant`.",
    )
    alpha: Annotated[float, AfterValidator(pydtc.validate_normalized_value)] = Field(
        default=0.5,
        description="SmoothQuant activation-to-weight migration strength in (0, 1).",
    )
    scale_min: Annotated[float, AfterValidator(pydtc.greater_than_zero)] = Field(
        default=1e-5,
        description="Minimum positive smoothing scale.",
    )
    forward_on_skip: bool = Field(
        default=True,
        description="Run a propagation forward on unselected layers when no later processor is guaranteed to do so.",
    )
    include: List[Annotated[str, AfterValidator(pydtc.validate_str_length())]] = Field(
        default_factory=lambda: ["model.layers.*"],
        description="Included IQuest decoder-layer name patterns.",
    )
    exclude: List[Annotated[str, AfterValidator(pydtc.validate_str_length())]] = Field(
        default_factory=list,
        description="Excluded layer patterns; takes precedence over include.",
    )


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched = [pattern for pattern in config_set.unmatched_keys() if pattern != "*"]
    if unmatched:
        get_logger().warning("These %s patterns match no IQuest MoE layer: %s", name, unmatched)


@lru_cache(maxsize=1)
def _iquest_types() -> Tuple[Type[nn.Module], Type[nn.Module]]:
    """Load model classes only when processing a model, not while parsing config."""

    from msmodelslim.model.iquest_q1.iquest_q1_model import IQuestQ1DecoderLayer, IQuestQ1MoE

    return IQuestQ1DecoderLayer, IQuestQ1MoE


def _tensor_region_key(tensor: torch.Tensor) -> _RegionKey:
    """Identify an exact view so a fused/Linear alias is scaled only once."""

    if tensor.device.type == "meta":
        raise InvalidModelError(
            "IQuest FFN smoothing received a meta tensor.",
            action="Place the smooth processor after the layer load processor.",
        )
    try:
        storage_ptr = tensor.untyped_storage().data_ptr()
    except AttributeError:
        storage_ptr = tensor.storage().data_ptr()
    return (
        tensor.device.type,
        tensor.device.index,
        storage_ptr,
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


@torch.no_grad()
def _channel_absmax(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce all leading dimensions in bounded FP32 chunks."""

    if tensor.ndim < 1 or tensor.numel() == 0 or tensor.shape[-1] == 0:
        raise InvalidModelError(
            f"Cannot collect channel statistics from shape {tuple(tensor.shape)}.",
            action="Use non-empty calibration inputs and check the IQuest hidden size.",
        )

    result: Optional[torch.Tensor] = None

    def _reduce(part: torch.Tensor) -> None:
        nonlocal result
        if part.ndim > 2:
            for child in part.unbind(0):
                _reduce(child)
            return

        rows = part.unsqueeze(0) if part.ndim == 1 else part
        for start in range(0, rows.shape[0], _CHUNK_ROWS):
            chunk = rows[start : start + _CHUNK_ROWS].detach().to(torch.float32, copy=True)
            chunk.abs_()
            chunk_max = chunk.amax(dim=0)
            result = chunk_max if result is None else torch.maximum(result, chunk_max)

    _reduce(tensor)
    if result is None:
        raise InvalidModelError(f"Failed to collect statistics from shape {tuple(tensor.shape)}.")
    return result


@torch.no_grad()
def _apply_channel_scale_once(
    weight: torch.Tensor,
    scale: torch.Tensor,
    seen: Set[_RegionKey],
    *,
    divide: bool = False,
) -> None:
    """Apply a shared FP32 scale and round once when copying back to the source dtype."""

    if not weight.is_floating_point() or weight.ndim not in (1, 2) or weight.shape[-1] != scale.numel():
        raise UnsupportedError(
            f"Unsupported IQuest smoothing weight: shape={tuple(weight.shape)}, dtype={weight.dtype}.",
            action="Place iquest_ffn_smooth_quant before linear_quant and check the model layout.",
        )
    key = _tensor_region_key(weight)
    if key in seen:
        return

    rows = weight.unsqueeze(0) if weight.ndim == 1 else weight
    fp32_scale = scale.to(device=weight.device, dtype=torch.float32)
    for start in range(0, rows.shape[0], _CHUNK_ROWS):
        target = rows[start : start + _CHUNK_ROWS]
        updated = target.to(torch.float32, copy=True)
        updated.div_(fp32_scale) if divide else updated.mul_(fp32_scale)
        target.copy_(updated)
    seen.add(key)


@QABCRegistry.register(dispatch_key=IQuestFFNSmoothQuantProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.iquest_ffn_smooth_quant")
class IQuestFFNSmoothQuantProcessor(AutoSessionProcessor):
    """Smooth IQuest-Q1 MoE FFN inputs without replacing norms or residuals.

    Calibration forward reads fused ``_gate3``/``_up3`` tensors, while later
    quantization/export reads per-expert Linears. Both representations and the
    unquantized router are compensated by the same scale.
    """

    def __init__(
        self,
        model: nn.Module,
        config: IQuestFFNSmoothQuantProcessorConfig,
        adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self.adapter = adapter
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)
        self._hook_handle: Optional[Any] = None
        self._active_layer: Optional[IQuestQ1DecoderLayer] = None
        self._active_layer_name: Optional[str] = None
        self._act_absmax: Optional[torch.Tensor] = None

    def is_data_free(self) -> bool:
        return False

    def support_distributed(self) -> bool:
        return False

    def post_run(self) -> None:
        _warning_unmatched_pattern("include", self.include)
        _warning_unmatched_pattern("exclude", self.exclude)

    def preprocess(self, request: BatchProcessRequest) -> None:
        self._reset_layer_state()
        if not self._is_selected(request.name):
            return
        decoder_type, moe_type = _iquest_types()
        if not isinstance(request.module, decoder_type):
            raise UnsupportedError(
                f"{request.name} is not an IQuest-Q1 decoder layer.",
                action="Use this processor only with the IQuest-Q1 model adapter.",
            )
        if not isinstance(request.module.mlp, moe_type):
            get_logger().debug("Skip non-MoE IQuest layer %s", request.name)
            return

        self._validate_moe(request.name, request.module.mlp)
        self._active_layer = request.module
        self._active_layer_name = request.name
        self._hook_handle = request.module.feed_forward_norm.register_forward_hook(self._collect_norm_output)
        get_logger().info("Collecting IQuest MoE FFN-input statistics for %s", request.name)

    def process(self, request: BatchProcessRequest) -> None:
        # Selected layers must run to collect statistics. Composite recipes can
        # disable skip forwarding when a later calibration processor (FA3 in
        # the IQuest recipe) is guaranteed to produce the propagation output.
        if self._active_layer is not None or self.config.forward_on_skip:
            self._run_forward_if_need(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        _ = request
        if self._active_layer is None:
            return

        self._remove_hook()
        try:
            if self._act_absmax is None:
                raise MisbehaviorError(
                    f"No feed_forward_norm statistics were collected for {self._active_layer_name}.",
                    action="Use non-empty calibration data and put this processor before linear_quant.",
                )
            scale = self._compute_scale(self._active_layer.mlp, self._act_absmax)
            self._apply_scale(self._active_layer, scale)
            get_logger().info(
                "Applied IQuest MoE FFN-input SmoothQuant to %s (alpha=%s, scale=[%g, %g])",
                self._active_layer_name,
                self.config.alpha,
                scale.min().item(),
                scale.max().item(),
            )
        finally:
            self._reset_layer_state()

    def _is_selected(self, layer_name: str) -> bool:
        candidates = (layer_name, f"{layer_name}.feed_forward_norm")
        return any(name in self.include for name in candidates) and not any(name in self.exclude for name in candidates)

    @staticmethod
    def _validate_moe(layer_name: str, mlp: IQuestQ1MoE) -> None:
        gate3 = mlp.__dict__.get("_gate3")
        up3 = mlp.__dict__.get("_up3")
        expected = (mlp.num_experts, mlp.intermediate_size, mlp.hidden_size)
        if not isinstance(gate3, torch.Tensor) or not isinstance(up3, torch.Tensor):
            raise InvalidModelError(
                f"{layer_name} is missing fused gate/up weights.",
                action="Place the processor after the IQuest layer load processor.",
            )
        if tuple(gate3.shape) != expected or tuple(up3.shape) != expected:
            raise InvalidModelError(
                f"{layer_name} fused gate/up shape must be {expected}, got "
                f"{tuple(gate3.shape)} and {tuple(up3.shape)}.",
                action="Check the IQuest routed-expert checkpoint layout.",
            )
        if len(mlp.experts.fc) != mlp.num_experts:
            raise InvalidModelError(
                f"{layer_name} exposes {len(mlp.experts.fc)} of {mlp.num_experts} expert Linears.",
                action="All routed experts must be loaded before smoothing.",
            )
        for expert_fc in mlp.experts.fc.values():
            if not isinstance(expert_fc.gate_proj, nn.Linear) or not isinstance(expert_fc.up_proj, nn.Linear):
                raise UnsupportedError(
                    f"{layer_name} expert gate/up has already been quantized.",
                    action="Place iquest_ffn_smooth_quant before linear_quant.",
                )

    def _collect_norm_output(self, _module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, torch.Tensor):
            raise InvalidModelError(f"{self._active_layer_name}.feed_forward_norm returned {type(output).__name__}.")
        current = _channel_absmax(output)
        self._act_absmax = current if self._act_absmax is None else torch.maximum(self._act_absmax, current)

    def _compute_scale(self, mlp: IQuestQ1MoE, act_absmax: torch.Tensor) -> torch.Tensor:
        gate_absmax = _channel_absmax(mlp.__dict__["_gate3"])
        up_absmax = _channel_absmax(mlp.__dict__["_up3"])
        weight_absmax = torch.maximum(gate_absmax, up_absmax).to(act_absmax.device)
        act = act_absmax.to(torch.float32)
        weight = weight_absmax.to(torch.float32)
        if not torch.isfinite(act).all().item() or not torch.isfinite(weight).all().item():
            raise MisbehaviorError(
                f"Non-finite smoothing statistics found in {self._active_layer_name}.",
                action="Check calibration data and source model weights.",
            )

        valid = (act > 0) & (weight > 0)
        scale = act.clamp(min=self.config.scale_min).pow(self.config.alpha)
        scale.div_(weight.clamp(min=self.config.scale_min).pow(1.0 - self.config.alpha))
        scale.clamp_(min=self.config.scale_min)
        scale = torch.where(valid, scale, torch.ones_like(scale))
        if not torch.isfinite(scale).all().item():
            raise MisbehaviorError(f"Non-finite smoothing scale found in {self._active_layer_name}.")
        return scale

    @staticmethod
    @torch.no_grad()
    def _apply_scale(layer: IQuestQ1DecoderLayer, scale: torch.Tensor) -> None:
        mlp = layer.mlp
        _, moe_type = _iquest_types()
        if not isinstance(mlp, moe_type):
            raise UnsupportedError("IQuest FFN smoothing requires an MoE layer.")

        seen: Set[_RegionKey] = set()
        _apply_channel_scale_once(layer.feed_forward_norm.weight, scale, seen, divide=True)
        _apply_channel_scale_once(mlp.router.weight, scale, seen)
        for expert_fc in mlp.experts.fc.values():
            _apply_channel_scale_once(expert_fc.gate_proj.weight, scale, seen)
            _apply_channel_scale_once(expert_fc.up_proj.weight, scale, seen)

        gate3 = mlp.__dict__["_gate3"]
        up3 = mlp.__dict__["_up3"]
        for expert_id in range(mlp.num_experts):
            _apply_channel_scale_once(gate3[expert_id], scale, seen)
            _apply_channel_scale_once(up3[expert_id], scale, seen)

    def _remove_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def _reset_layer_state(self) -> None:
        self._remove_hook()
        self._active_layer = None
        self._active_layer_name = None
        self._act_absmax = None
