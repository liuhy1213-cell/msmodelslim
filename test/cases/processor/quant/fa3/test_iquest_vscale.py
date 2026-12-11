"""Check the in-process V scale decision against the standalone deployment fitter."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.quant.fa3 import FA3QuantAdapterInterface, FA3QuantPlaceHolder
from msmodelslim.processor.quant.fa3.iquest_vscale import IQuestVScaleFitter
from msmodelslim.processor.quant.fa3.processor import FA3QuantProcessor, FA3QuantProcessorConfig
from msmodelslim.utils.exception import UnsupportedError


def reference_fitter():
    path = Path(__file__).resolve().parents[5] / "script/quantize/swa_vscale_fit/vfit.py"
    spec = importlib.util.spec_from_file_location("standalone_vfit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_histogram_matches_standalone_across_full_bf16_exponent_range():
    ref = reference_fitter()
    rng = np.random.default_rng(8)
    bits = rng.integers(0, 0x7f80, size=(1031, 128), dtype=np.uint16)
    bits[::2] |= 0x8000
    bits[:, 0] = 0x8000  # Signed zero keeps the baseline on an exact tie.
    bits[:, 1] = 1  # Smallest subnormal.
    bits[:, 2] = 0x7f7f  # Largest finite BF16.
    samples = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)
    base = np.linspace(0, 254, 128).astype(np.int32)
    base[0] = 165
    offline = ref.VHistogram()
    offline.update(samples)
    expected = ref.select_codes(ref.score(offline, base))
    online = IQuestVScaleFitter()
    online.update(samples[:600])
    online.update(samples[600:])
    fitted = online.fit(torch.from_numpy(base - 127).bfloat16()).float().numpy() + 127
    np.testing.assert_array_equal(fitted, expected)
    assert fitted[0] == base[0]


def processor_case(marked=True, dtype="mxfp8", scope="per_channel"):
    root = nn.Module()
    root.block = nn.Module()
    for name in ["full", "swa"]:
        attn = nn.Module()
        attn.fa_v = FA3QuantPlaceHolder()
        root.block.add_module(name, attn)
    if marked:
        root.block.swa.fa_v.iquest_fit_v_scale = True
    config = FA3QuantProcessorConfig(details={"fa_v": dict(dtype=dtype, scope=scope, symmetric=True, method="minmax")})
    proc = FA3QuantProcessor(root, config, Mock(spec=FA3QuantAdapterInterface))
    return root.block, proc, BatchProcessRequest(name="block", module=root.block, datas=None, outputs=None)


@pytest.mark.parametrize("sample_positions", [False, True])
def test_processor_preserves_full_and_fits_multihead_batched_swa(tmp_path, monkeypatch, sample_positions):
    ref = reference_fitter()
    audit = tmp_path / "v_scale.jsonl"
    monkeypatch.setenv("IQUEST_VSCALE_AUDIT", str(audit))
    block, proc, request = processor_case()
    proc.preprocess(request)
    assert block.full.fa_v.v_scale_fitter is None
    assert block.swa.fa_v.v_scale_fitter is not None
    histograms = [ref.VHistogram(), ref.VHistogram()]
    rng = torch.Generator().manual_seed(9)
    for batch, length in [(2, 11), (3, 19)]:
        v = torch.randn(batch, 2, length, 128, generator=rng).bfloat16()
        v[:, 0, :, 0] = 0
        v[:, 1, :, 2] = -1.875  # Baseline clips to 1.75.
        positions = torch.arange(0, length, 3) if sample_positions else None
        for head, hist in enumerate(histograms):
            selected = v[:, head] if positions is None else v[:, head].index_select(1, positions)
            hist.update(selected.reshape(-1, 128))
        assert block.full.fa_v(v) is v
        assert block.swa.fa_v(v, fit_positions=positions) is v
    proc.postprocess(request)
    baseline = (block.full.fa_v.input_scale.float() + 127).to(torch.uint8).numpy().reshape(2, 128)
    output = (block.swa.fa_v.input_scale.float() + 127).to(torch.uint8).numpy().reshape(2, 128)
    scores = [ref.score(hist, base) for hist, base in zip(histograms, baseline)]
    expected = np.stack([ref.select_codes(score) for score in scores])
    np.testing.assert_array_equal(output, expected)
    assert output[0, 0] == baseline[0, 0]
    assert output[1, 2] != baseline[1, 2]
    records = {record["name"]: record for record in map(json.loads, audit.read_text().splitlines())}
    assert "v_scale_fit" not in records["block.full.fa_v"]
    fit = records["block.swa.fa_v"]["v_scale_fit"]
    np.testing.assert_array_equal(fit["baseline_codes"], baseline.ravel())
    np.testing.assert_allclose(fit["candidate_delta_sse"], np.hstack([s["delta_sse"] for s in scores]), rtol=1e-14)


def test_fit_rejects_incompatible_branch_config_and_multiple_ranks():
    _, proc, request = processor_case(scope="per_block")
    with pytest.raises(ValueError, match="per-channel MXFP8"):
        proc.preprocess(request)
    _, proc, request = processor_case()
    with patch("torch.distributed.is_initialized", return_value=True), patch("torch.distributed.get_world_size", return_value=2):
        with pytest.raises(UnsupportedError, match="single calibration rank"):
            proc.preprocess(request)


def test_fit_rejects_nonfinite_and_non_bf16_inputs():
    hist = IQuestVScaleFitter()
    with pytest.raises(TypeError, match="requires BF16"):
        hist.update(torch.ones(1, 128))
    with pytest.raises(ValueError, match="Nonfinite"):
        hist.update(torch.full((1, 128), torch.inf, dtype=torch.bfloat16))
