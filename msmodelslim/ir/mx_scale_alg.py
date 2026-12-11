"""BF16 Q/K replay of the Ascend E4M3FN dynamic MX operator, scale_alg=1."""

import torch
import torch.nn.functional as F


def _cpu_quantize(blocks: torch.Tensor):
    values = blocks.float()
    amax = values.abs().amax(dim=-1)
    # 448 = 0.875 * 2**9. frexp keeps the boundary exact even for BF16
    # subnormals, where dividing by 448 before taking a log could underflow.
    fraction, exponent = torch.frexp(amax)
    exponent = (exponent - 9 + (fraction > 0.875).int()).clamp(-127, 127)
    exponent = exponent.masked_fill(amax == 0, -127)
    scaled = torch.ldexp(values, -exponent.unsqueeze(-1))
    invalid = ~torch.isfinite(amax)
    payload = scaled.masked_fill(invalid.unsqueeze(-1), 0).to(torch.float8_e4m3fn)
    codes = (exponent + 127).to(torch.uint8).masked_fill(invalid, 255)
    return payload, codes


def fake_quant_mxfp8_scale_alg1(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        raise TypeError("IQuest C8 scale_alg=1 expects BF16 Q/K")
    if not x.numel():
        return x
    width = x.shape[-1]
    rows = x.reshape(-1, width)
    groups = (width + 31) // 32
    if width % 32:
        rows = F.pad(rows, (0, groups * 32 - width))
    if x.device.type == "npu":
        import torch_npu

        payload, packed_scales = torch_npu.npu_dynamic_mx_quant(
            rows.contiguous(), dst_type=torch.float8_e4m3fn, scale_alg=1,
        )
        # CANN packs consecutive E8M0 scales in pairs, padding an odd group.
        codes = packed_scales.contiguous().view(torch.uint8).reshape(rows.shape[0], -1)[:, :groups]
        payload = payload.reshape(-1, groups, 32)
    elif x.device.type == "cpu":
        blocks = rows.reshape(-1, groups, 32)
        payload, codes = _cpu_quantize(blocks)
    else:
        raise ValueError(f"IQuest C8 scale_alg=1 requires CPU or Ascend NPU, got {x.device}")

    exponent = codes.to(torch.int32) - 127
    # Handle E8M0's reserved NaN separately from the finite exponent range.
    exponent = exponent.clamp_max(127)
    decoded = torch.ldexp(payload.float(), exponent.unsqueeze(-1))
    decoded = decoded.masked_fill((codes == 255).unsqueeze(-1), float("nan"))
    return decoded.reshape(rows.shape[0], -1)[:, :width].reshape_as(x).to(x.dtype)
