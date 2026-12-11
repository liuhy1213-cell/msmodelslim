import json
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from msmodelslim import ir
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quant_service.modelslim_v1.save.ascendv1 import AscendV1Config, AscendV1Saver
from msmodelslim.ir.mx_scale_alg import _cpu_quantize, fake_quant_mxfp8_scale_alg1
from msmodelslim.processor.quant.fa3 import FA3QuantAdapterInterface, FA3QuantPlaceHolder
from msmodelslim.processor.quant.fa3.processor import FA3QuantProcessor, FA3QuantProcessorConfig


def test_maximum_boundary_ties_even_and_all_zero():
    blocks = torch.zeros(4, 32, dtype=torch.bfloat16)
    blocks[0, :5] = torch.tensor([448, 1.0625, 1.1875, -1.0625, -1.1875])
    blocks[1, 0] = 450
    blocks[2, 0] = 480
    payload, codes = _cpu_quantize(blocks)
    assert codes.tolist() == [127, 128, 128, 0]
    assert payload[0, :5].float().tolist() == [448, 1, 1.25, -1, -1.25]
    assert payload[1:, 0].float().tolist() == [224, 240, 0]
    assert fake_quant_mxfp8_scale_alg1(blocks)[:, 0].tolist() == [448, 448, 480, 0]


def test_full_bf16_range_matches_independent_float64_exponent_reference():
    # One block per positive finite BF16 magnitude; include its negative.
    pos = torch.arange(0x7f80, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    blocks = torch.stack((pos, -pos), dim=1).repeat(1, 16)
    payload, codes = _cpu_quantize(blocks)
    reference_exp = torch.ceil(torch.log2(pos.double() / 448)).clamp(-127, 127)
    scale = torch.exp2(reference_exp)
    expected_payload = (blocks.double() / scale[:, None]).float().to(torch.float8_e4m3fn)
    assert torch.equal(codes, (127 + reference_exp).to(torch.uint8))
    assert torch.equal(payload.view(torch.uint8), expected_payload.view(torch.uint8))
    assert torch.equal(fake_quant_mxfp8_scale_alg1(blocks), (expected_payload.float() * scale[:, None]).bfloat16())


def test_groups_do_not_cross_heads_or_tokens():
    x = torch.randn(2, 5, 3, 65).bfloat16().transpose(1, 2)
    out = fake_quant_mxfp8_scale_alg1(x)
    assert out.shape == x.shape and out.dtype == x.dtype
    for row, expected in zip(x.reshape(-1, 65), out.reshape(-1, 65)):
        assert torch.equal(expected, torch.cat([fake_quant_mxfp8_scale_alg1(g) for g in row.split(32)]))


def test_nonfinite_scale_and_signed_zero():
    blocks = torch.zeros(4, 32, dtype=torch.bfloat16)
    blocks[:, 0] = torch.tensor([-0., float("nan"), float("inf"), -float("inf")])
    payload, codes = _cpu_quantize(blocks)
    assert codes.tolist() == [0, 255, 255, 255]
    assert payload.view(torch.uint8)[:, 0].tolist() == [128, 0, 0, 0]
    decoded = fake_quant_mxfp8_scale_alg1(blocks)
    assert torch.signbit(decoded[0, 0])
    assert torch.isnan(decoded[1:]).all()


def processor_case(marker_on="fa_q"):
    model = nn.Module()
    model.block = nn.Module()
    for name in ("fa_q", "fa_k", "fa_v"):
        model.block.add_module(name, FA3QuantPlaceHolder())
    getattr(model.block, marker_on).iquest_qk_scale_alg = 1
    config = FA3QuantProcessorConfig(details={
        name: dict(dtype="mxfp8", scope="per_block", symmetric=True, method="minmax")
        for name in ("fa_q", "fa_k", "fa_v")
    })
    request = BatchProcessRequest(name="block", module=model.block, datas=None, outputs=None)
    processor = FA3QuantProcessor(model, config, Mock(spec=FA3QuantAdapterInterface))
    return model.block, processor, request


@pytest.mark.parametrize("marked", ["fa_q", "fa_k"])
def test_marker_installs_only_requested_ir_branch_before_calibration(marked, tmp_path):
    block, processor, request = processor_case(marked)
    processor.preprocess(request)
    x = torch.full((1, 2, 3, 128), 480, dtype=torch.bfloat16)
    assert type(getattr(block, marked)) is ir.FakeQuantActivationPerBlock
    assert torch.equal(getattr(block, marked)(x), x)
    processor.postprocess(request)
    saver = AscendV1Saver(block, AscendV1Config(save_directory=str(tmp_path)), Mock())
    for name in ("fa_q", "fa_k", "fa_v"):
        module = getattr(block, name)
        # AscendV1Saver dispatches by exact type.
        assert type(module) is ir.FakeQuantActivationPerBlock
        expected = 480 if name == marked else 448
        assert torch.all(module(x) == expected)
        saver._process_module(f"block.{name}", module)
    saver.json_writer.close()
    assert json.loads((tmp_path / "quant_model_description.json").read_text())["block.quant_type"] == "MXFP8_DYNAMIC"


def test_v_cannot_take_qk_algorithm():
    _, processor, request = processor_case("fa_v")
    with pytest.raises(ValueError, match="MXFP8 minmax Q/K"):
        processor.preprocess(request)
