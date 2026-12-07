#!/usr/bin/env python3
"""Create an IQuest-Q1 mixed W4A4/W4A8 C8 recipe for selected MoE layers."""
import argparse
from copy import deepcopy
from pathlib import Path

import yaml

from msmodelslim.model.iquest_q1.configuration_iquest_q1 import IQuestQ1Config, parse_moe_layer_ids


BASE_RECIPE = (Path(__file__).resolve().parents[2] / "lab_practice" / "iquest_q1"
               / "iquest_q1_w4a8c8_mxfp4.yaml")


def build_recipe(layer_ids: set[int]) -> dict:
    recipe = yaml.safe_load(BASE_RECIPE.read_text(encoding="utf-8"))
    recipe["metadata"]["config_id"] = "iquest_q1_mixed_w4a4_w4a8_c8_mxfp4"
    recipe["metadata"]["label"]["a_bit"] = 4
    processes = recipe["spec"]["process"]
    w4a8 = processes[0]
    targets = [f"model.layers.{layer}.mlp.experts.*" for layer in sorted(layer_ids)]
    w4a8["exclude"] = targets
    qconfig = deepcopy(w4a8["qconfig"])
    qconfig["act"]["dtype"] = "mxfp4"
    processes.insert(1, {"type": "linear_quant", "qconfig": qconfig, "include": targets.copy()})
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--moe-w4a4-layers", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        config = IQuestQ1Config.from_json_file(str(args.model_path / "config.json"))
        layer_ids = parse_moe_layer_ids(args.moe_w4a4_layers, config)
        with args.output.open("x", encoding="utf-8") as output:
            yaml.safe_dump(build_recipe(layer_ids), output, sort_keys=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"W4A4 expert layers: {sorted(layer_ids)}; recipe: {args.output}")


if __name__ == "__main__":
    main()
