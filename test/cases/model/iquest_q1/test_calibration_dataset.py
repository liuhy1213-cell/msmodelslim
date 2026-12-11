"""IQuest fixed token trajectories and effective sliding-window coverage."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from msmodelslim.core.const import DeviceType
from msmodelslim.infra.file_dataset_loader import FileDatasetLoader
from msmodelslim.model.iquest_q1.model_adapter import IQuestQ1AdapterConfig, IQuestQ1ModelAdapter
from msmodelslim.utils.exception import InvalidDatasetError, InvalidModelError


def adapter(fit=True, swa=True, window=8):
    a = object.__new__(IQuestQ1ModelAdapter)
    a.config = SimpleNamespace(num_hidden_layers=1, use_hybrid_layers=swa,
                               first_layers_types=["sliding_attention"], sliding_window=window)
    a.apply_adapter_config(IQuestQ1AdapterConfig(swa_v_scale_fit=fit))

    def tokenize(text, *, return_tensors, truncation, max_length):
        ids = torch.arange(min(len(text), max_length)).unsqueeze(0)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    a.tokenizer = Mock(side_effect=tokenize)
    return a


def trajectory(length, split="fit"):
    return dict(prompt_token_ids=list(range(4)), completion_token_ids=list(range(4, length)), split=split)


def test_file_loader_replays_fixed_ids_and_excludes_holdout(tmp_path, monkeypatch):
    monkeypatch.setenv("IQUEST_CALIB_SEQ_LEN", "12")
    p = tmp_path / "records.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in [trajectory(9), trajectory(200, "holdout")]))
    data = FileDatasetLoader(tmp_path).get_dataset_by_name(str(p))
    a = adapter()
    sample, = a.handle_dataset(data, DeviceType.CPU)
    assert sample["input_ids"].tolist() == [list(range(9))]
    assert sample["attention_mask"].tolist() == [[1] * 9]
    assert sample["iquest_v_fit_positions"].tolist() == list(range(9))
    a.tokenizer.assert_not_called()


def test_rejects_truncating_any_fixed_fit_trajectory_and_reports_longest(monkeypatch):
    monkeypatch.setenv("IQUEST_CALIB_SEQ_LEN", "12")
    data = [trajectory(13), "x" * 50, trajectory(18), trajectory(32, "holdout")]
    with pytest.raises(InvalidDatasetError, match=r"18 tokens; after truncation longest=12, calibration_max_seq_len=12"):
        adapter().handle_dataset(data, DeviceType.CPU)


@pytest.mark.parametrize("cap,length", [(8, 12), (12, 8)])
def test_text_must_really_cross_window(cap, length, monkeypatch):
    monkeypatch.setenv("IQUEST_CALIB_SEQ_LEN", str(cap))
    message = rf"sliding_window=8; after truncation longest=8, calibration_max_seq_len={cap}"
    with pytest.raises(InvalidDatasetError, match=message):
        adapter().handle_dataset([{"text": "a" * length}, trajectory(400, "holdout")], DeviceType.CPU)


def test_text_uses_attention_mask_for_effective_length(monkeypatch):
    monkeypatch.setenv("IQUEST_CALIB_SEQ_LEN", "20")
    a = adapter()
    a.tokenizer = Mock(return_value=dict(input_ids=torch.zeros(1, 15, dtype=torch.long),
                                         attention_mask=torch.tensor([[1] * 8 + [0] * 7])))
    with pytest.raises(InvalidDatasetError, match="after truncation longest=8"):
        a.handle_dataset(["padded input"], DeviceType.CPU)


def test_no_automatic_raise_of_default_cap(monkeypatch):
    monkeypatch.delenv("IQUEST_CALIB_SEQ_LEN", raising=False)
    message = r"4097 tokens; after truncation longest=4096, calibration_max_seq_len=4096"
    with pytest.raises(InvalidDatasetError, match=message):
        adapter(window=4096).handle_dataset([trajectory(4097)], DeviceType.CPU)


def test_recipe_cap_replays_mixed_lengths_with_environment_override(monkeypatch):
    monkeypatch.delenv("IQUEST_CALIB_SEQ_LEN", raising=False)
    a = adapter(window=4096)
    a.apply_adapter_config(IQuestQ1AdapterConfig(swa_v_scale_fit=True, calibration_max_seq_len=16384))
    data = [trajectory(256), trajectory(16250), trajectory(17000, "holdout")]

    samples = a.handle_dataset(data, DeviceType.CPU)
    assert [sample["input_ids"].shape[1] for sample in samples] == [256, 16250]
    assert {4094, 4095, 4096, 4097} <= set(samples[1]["iquest_v_fit_positions"].tolist())

    monkeypatch.setenv("IQUEST_CALIB_SEQ_LEN", "8192")
    with pytest.raises(InvalidDatasetError, match="calibration_max_seq_len=8192"):
        a.handle_dataset(data, DeviceType.CPU)


@pytest.mark.parametrize("fit,swa", [(False, True), (True, False)])
def test_unaffected_text_recipes_and_full_only_allow_short_sequences(fit, swa, monkeypatch):
    monkeypatch.setenv("IQUEST_CALIB_SEQ_LEN", "10")
    a = adapter(fit=fit, swa=swa, window=16)
    records = ["bare string", {"prompt": "text prompt"}, {"inputs_pretokenized": "legacy text"}]
    assert [ids.shape[1] for ids, _ in a.handle_dataset(records, DeviceType.CPU)] == [10, 10, 10]


def test_invalid_swa_window_is_explicit_and_full_only_needs_no_window():
    a = adapter()
    del a.config.sliding_window
    with pytest.raises(InvalidModelError, match="sliding_window"):
        a.handle_dataset([trajectory(12)], DeviceType.CPU)
    a.config.use_hybrid_layers = False
    assert len(a.handle_dataset([trajectory(12)], DeviceType.CPU)) == 1


def test_malformed_trajectory_is_not_tokenized_as_text():
    a = adapter()
    with pytest.raises(InvalidDatasetError, match="nonnegative integers"):
        a.handle_dataset([{"prompt_token_ids": [1], "completion_token_ids": ["bad"]}], DeviceType.CPU)
    with pytest.raises(InvalidDatasetError, match="split"):
        a.handle_dataset([trajectory(12, "evaluation")], DeviceType.CPU)
    a.tokenizer.assert_not_called()


def test_sampled_rows_include_separate_spans_and_window_boundary(monkeypatch):
    a = adapter(window=4096)
    monkeypatch.setenv("IQUEST_CALIB_SEQ_LEN", "8192")
    rec = dict(prompt_token_ids=[1] * 3100, completion_token_ids=[2] * 2100, split="fit")
    fixed, text = a.handle_dataset([rec, "a" * 16], DeviceType.CPU)
    rows = fixed["iquest_v_fit_positions"]
    assert rows.device == fixed["input_ids"].device and rows.ndim == 1 and rows.dtype == torch.long
    assert rows.tolist() == sorted(set(rows.tolist()))
    assert set([0, 3099, 3100, 5199, 4094, 4095, 4096, 4097]) <= set(rows.tolist())
    assert (rows < 3100).sum().item() == 256
    assert 512 <= rows.numel() <= 516
    assert fixed["input_ids"].shape == (1, 5200)
    assert isinstance(text, list) and len(text) == 2


def test_generated_runner_propagates_selections_on_each_step():
    class Shell(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

        def forward(self, ids):
            return self.model.layers[0](torch.arange(ids.shape[-1]), ids.float())

    a = adapter()
    shell = Shell()
    a.generate_decoder_layer = lambda model: enumerate(model.model.layers)
    sample, = a.handle_dataset([trajectory(18)], DeviceType.CPU)
    forward = a.generate_model_forward(shell, sample)
    first = next(forward)
    second = forward.send(first.args[1])
    for request in (first, second):
        assert request.kwargs["iquest_v_fit_positions"] is sample["iquest_v_fit_positions"]
        assert request.args[0].numel() == 18
    forward.close()
