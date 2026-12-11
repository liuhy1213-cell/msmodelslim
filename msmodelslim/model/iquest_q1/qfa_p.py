"""IQuest QFA probability replay for calibration and diagnostics."""

import math

import torch


def exact_max_pv(scores, values, *, p_scale, block_size, sink_logits=None):
    """Replay the online P cast with already masked FP32 scores and dequantized V.

    The iquestn2tgdpmax kernel stores row_max - log(p_scale). Apply the sink after
    the attention output has been cast to the model dtype, as in vLLM-Ascend.
    """
    return _qfa_pv(scores, values, p_scale, block_size, sink_logits, align_max=False)


def ln2_aligned_pv(scores, values, *, p_scale, block_size, sink_logits=None):
    """Replay QFA with the running maximum rounded up to the ln(2) grid."""
    return _qfa_pv(scores, values, p_scale, block_size, sink_logits, align_max=True)


def _qfa_pv(scores, values, p_scale, block_size, sink_logits, *, align_max):
    if block_size < 1 or not 0 < p_scale <= 448:
        raise ValueError("QFA P replay requires a positive block size and 0 < p_scale <= 448")
    rows = scores.shape[:-1]
    running_max = scores.new_full((*rows, 1), -torch.inf)
    denominator = scores.new_zeros((*rows, 1))
    numerator = scores.new_zeros((*rows, values.shape[-1]))
    log_scale = math.log(p_scale)
    ln2 = math.log(2)

    for start in range(0, scores.shape[-1], block_size):
        stop = start + block_size
        tile = scores[..., start:stop]
        tile_max = tile.amax(dim=-1, keepdim=True)
        if align_max:
            # Keep integer log2 buckets so both accumulators can use the same
            # power-of-two rescale without subtracting rounded FP32 log offsets.
            tile_max = torch.ceil(tile_max / ln2)
        else:
            tile_max = tile_max - log_scale
        next_max = torch.maximum(running_max, tile_max)
        # Before the first visible key, both maxima can be -inf (sliding window).
        safe_max = torch.where(torch.isneginf(next_max), 0.0, next_max)
        if align_max:
            rescale = torch.exp2(running_max - safe_max)
            shift = safe_max * ln2 - log_scale
        else:
            rescale = torch.exp(running_max - safe_max)
            shift = safe_max
        raw = torch.exp(tile - shift)
        denominator = denominator * rescale + raw.sum(dim=-1, keepdim=True)
        rounded = raw.to(torch.float8_e4m3fn).float()
        numerator = numerator * rescale + torch.matmul(rounded, values[..., start:stop, :].float())
        running_max = next_max

    visible = denominator > 0
    safe_denominator = torch.where(visible, denominator, 1.0)
    output = (numerator / safe_denominator).to(values.dtype)
    if sink_logits is not None:
        # Convert the accumulator's origin back to natural log before restoring LSE.
        origin = running_max * ln2 - log_scale if align_max else running_max
        lse = origin + torch.log(safe_denominator)
        factor = torch.where(visible, torch.sigmoid(lse - sink_logits), 0.0)
        output = (output.float() * factor).to(values.dtype)
    return output
