#!/usr/bin/env python3
"""量化产物自检：分片、shard 完整性、FA3 描述、fa_v scale 形状。

用法:
    python3 verify_quant.py <量化产物目录> [--mode v1|c8|w4a8c8|w4a4c8] [--layers 88] [--fa-layers full|all]

混合模式 `w4a4c8` 需要 `--moe-w4a4-layers` 指定预期的 W4A4 MoE 层，例如 `1,5,9`。

`--fa-layers all` 用于本任务的 SWA V-scale 配方（88 层全部带 fa_v.scale）；
默认 `full` 保持仓库原有 25 Full 契约。kv_center 始终只要求 25 个 Full 层。

退出码 0 = 通过，非 0 = 有问题（打印原因）。
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

FULL_ATTN_LAYERS = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49,
                    53, 57, 61, 65, 69, 73, 77, 81, 85, 86, 87]
REQUIRED_FILES = [
    "config.json", "quant_model_description.json",
    "quant_model_weights.safetensors.index.json",
]


def fail(msg):
    print(f"[FAIL] {msg}")
    sys.exit(1)


def verify_mxfp4_c8(directory, weight_map, desc, moe_w4a4_layers=None):
    """检查 W4A8/C8 或混合 W4A4/W4A8/C8 产物的逐层契约。"""
    from safetensors import safe_open

    from msmodelslim.model.iquest_q1.configuration_iquest_q1 import IQuestQ1Config, parse_moe_layer_ids
    from msmodelslim.model.iquest_q1.iquest_q1_model import layer_types

    root = Path(directory)
    cfg = IQuestQ1Config.from_json_file(str(root / "config.json"))
    try:
        w4a4_layers = set() if moe_w4a4_layers is None else parse_moe_layer_ids(moe_w4a4_layers, cfg)
    except ValueError as error:
        fail(str(error))
    w4a8_tag = "W4A8_MXFP"
    w4a4_tag = "W4A4_MXFP4"
    model_tag = w4a4_tag if w4a4_layers else w4a8_tag
    fa_tag = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
    scale_file = "c8_kv_v_scales.safetensors"
    if desc.get("model_quant_type") != model_tag or desc.get("group_size") != 32:
        fail(f"预期 model_quant_type={model_tag}、group_size=32")
    if desc.get("kv_cache_type") != "K_DYNAMIC_V_STATIC_MXFP8_PER_CHANNEL":
        fail("缺少 MXFP8 KV cache 元数据，请先完成成品整理")
    if any(key.endswith(".fa_v.offset") for key in weight_map.keys() | desc.keys()):
        fail("索引或描述仍包含 fa_v.offset")

    expected = defaultdict(dict)
    expected_w4a4 = set()

    def require(key, shape):
        shard = weight_map.get(key)
        if not shard:
            fail(f"缺少张量 {key}")
        if Path(shard).name != shard:
            fail(f"{key} 的 shard 名称无效")
        expected[shard][key] = shape

    def require_desc(key, tag):
        if desc.get(key) != tag:
            fail(f"{key} 预期 {tag}，实际 {desc.get(key)}")
        if tag == w4a4_tag:
            expected_w4a4.add(key)

    def packed(weight_key, shape, tag=w4a8_tag):
        rows, inner = shape[:-1], shape[-1]
        if inner % 32:
            fail(f"{weight_key} 的输入维度 {inner} 无法按 32 通道分块")
        for key, width in ((weight_key, inner // 2), (weight_key + "_scale", inner // 32)):
            require_desc(key, tag)
            require(key, (*rows, width))

    hidden = cfg.hidden_size
    q_width = cfg.num_attention_heads * cfg.head_dim
    kv_width = cfg.num_key_value_heads * cfg.head_dim
    full_layers = set()
    v_keys = set()
    for layer, kind in enumerate(layer_types(cfg)):
        base = f"model.layers.{layer}"
        attn = f"{base}.self_attn"
        for proj, shape in {"q": (q_width, hidden), "k": (kv_width, hidden),
                            "v": (kv_width, hidden), "o": (hidden, q_width)}.items():
            packed(f"{attn}.{proj}_proj.weight", shape)
        v_key = f"{attn}.fa_v.scale"
        v_keys.add(v_key)
        if (weight_map.get(v_key) != scale_file or desc.get(v_key) != "FAQuant"
                or desc.get(f"{attn}.quant_type") != fa_tag):
            fail(f"{attn} 的 C8 描述或 V scale 外置索引不匹配")
        require(v_key, (kv_width,))
        if kind == "full_attention":
            full_layers.add(str(layer))

        mlp = f"{base}.mlp"
        if layer in cfg.mlp_only_layers:
            intermediate = cfg.dense_intermediate_size
            for proj in ("gate", "up", "down"):
                shape = (hidden, intermediate) if proj == "down" else (intermediate, hidden)
                packed(f"{mlp}.{proj}_proj.weight", shape)
        else:
            experts, intermediate = cfg.num_experts, cfg.intermediate_size
            tag = w4a4_tag if layer in w4a4_layers else w4a8_tag
            packed(f"{mlp}.experts.routed_experts.w13_weight", (experts, 2 * intermediate, hidden), tag)
            packed(f"{mlp}.experts.routed_experts.w2_weight", (experts, hidden, intermediate), tag)
            for proj in ("gate", "up", "down"):
                alias = f"{mlp}.experts.0.{proj}_proj.weight"
                require_desc(alias, tag)
                if alias in weight_map:
                    fail(f"{alias} 必须是仅写入描述的 MoE 量化类型别名")

    actual_w4a4 = {key for key, tag in desc.items() if tag == w4a4_tag and key != "model_quant_type"}
    if extras := sorted(actual_w4a4 - expected_w4a4):
        fail(f"发现计划外的 W4A4 描述: {extras[:5]}")
    if {key for key in weight_map if key.endswith(".fa_v.scale")} != v_keys:
        fail("V scale 索引层集合与模型层集合不一致")
    for shard, tensors in expected.items():
        with safe_open(str(root / shard), framework="pt", device="cpu") as handle:
            for key, shape in tensors.items():
                tensor = handle.get_slice(key)
                if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "U8":
                    fail(f"{key} 的形状或 dtype 不符，期望 U8{shape}")

    tables = {file.stem: file for file in (root / "kv_center").glob("*.pt")}
    if set(tables) != full_layers:
        fail(f"K 中心化表层集合不符，差异 {sorted(set(tables) ^ full_layers)}")
    for path in tables.values():
        table = torch.load(path, weights_only=True, map_location="cpu")
        if (not isinstance(table, torch.Tensor)
                or table.shape != (2, cfg.num_key_value_heads, cfg.head_dim)
                or table.dtype != torch.float32 or not torch.isfinite(table).all()):
            fail(f"{path.name} 的 K 中心化表无效")
    print(f"[PASS] {model_tag} packed weights and scales, W4A4 expert layers={sorted(w4a4_layers)}, "
          f"V={len(v_keys)} layers, K center={len(tables)} layers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--mode", choices=["v1", "c8", "w4a8c8", "w4a4c8"], default=None)
    ap.add_argument("--moe-w4a4-layers", help="comma-separated layer IDs for --mode w4a4c8")
    ap.add_argument("--layers", type=int, default=88)
    ap.add_argument("--fa-layers", choices=["full", "all"], default="full")
    args = ap.parse_args()
    if (args.mode == "w4a4c8") != (args.moe_w4a4_layers is not None):
        ap.error("--mode w4a4c8 and --moe-w4a4-layers must be used together")
    d = args.out_dir

    for name in REQUIRED_FILES:
        if not os.path.exists(os.path.join(d, name)):
            fail(f"缺少 {name}")

    with open(os.path.join(d, "quant_model_description.json")) as f:
        desc = json.load(f)

    n_shard = len(glob.glob(os.path.join(d, "quant_model_weights-*-of-*.safetensors")))
    if n_shard == 0:
        fail("没有权重 shard")

    with open(os.path.join(d, "quant_model_weights.safetensors.index.json")) as f:
        idx = json.load(f)
    weight_map = idx.get("weight_map", {})
    if not weight_map:
        fail("index.json 的 weight_map 为空")

    suffix = sorted({v for v in weight_map.values()})
    missing = [s for s in suffix if not os.path.exists(os.path.join(d, s))]
    if missing:
        fail(f"index 引用了不存在的 shard: {missing[:3]}")

    q_keys = [k for k in desc if k.endswith(".weight_scale")]
    if not q_keys:
        fail("没有任何 *.weight_scale，量化描述无效")

    routed = [k for k in weight_map if "routed_experts" in k]
    if not routed:
        fail("没有 routed_experts.* 张量，MoE 专家融合没有写出，vLLM 无法加载")

    print(f"shards        : {n_shard}")
    print(f"desc keys     : {len(desc)}")
    print(f"weight_scale  : {len(q_keys)}")
    print(f"routed_experts: {len(routed)}")

    if args.mode in ("w4a8c8", "w4a4c8"):
        verify_mxfp4_c8(args.out_dir, weight_map, desc, args.moe_w4a4_layers)
        return

    fa_scale = [k for k in desc if k.endswith(".self_attn.fa_v.scale")]
    fa_layers = sorted({int(k.split(".")[2]) for k in fa_scale})
    full_expected = [l for l in FULL_ATTN_LAYERS if l < args.layers]
    if args.fa_layers == "all":
        expected_fa = list(range(args.layers))
    else:
        expected_fa = full_expected
    if args.mode == "c8":
        if fa_layers != expected_fa:
            fail(f"C8 的 fa_v.scale 层不符: 期望 {len(expected_fa)} 层"
                 f"({args.fa_layers})，实际 {len(fa_layers)} 层，差异 {set(fa_layers) ^ set(expected_fa)}")
        for k in fa_scale:
            if desc[k] not in ("FAQuant", "FLOAT"):
                fail(f"{k} 的 desc 类型异常: {desc[k]}")
        qtypes = [desc[k] for k in desc if k.endswith(".self_attn.quant_type")]
        if len(qtypes) != len(expected_fa):
            fail(f"层的 quant_type 数量不符: {len(qtypes)} != {len(expected_fa)}")
        print(f"fa_v.scale    : {len(fa_scale)} 层（fa-layers={args.fa_layers}）OK")

        center_dir = os.path.join(args.out_dir, "kv_center")
        if not os.path.isdir(center_dir):
            fail("缺少 kv_center/ 目录（K 中心化没有产出，运行时每层都会报错）")
        got = sorted(
            int(name[:-3]) for name in os.listdir(center_dir) if name.endswith(".pt")
        )
        if got != full_expected:
            fail(f"kv_center 层不符: 期望 {len(full_expected)} 个 Full 层"
                 f"，实际 {len(got)} 层，差异 {set(got) ^ set(full_expected)}")
        sample = torch.load(
            os.path.join(center_dir, f"{full_expected[0]}.pt"), weights_only=True
        )
        if sample.ndim != 3 or sample.shape[0] != 2:
            fail(f"kv_center 形状异常: {tuple(sample.shape)}，期望 [2, nkv, head_dim]")
        print(f"kv_center     : {len(got)} 个 Full 层，shape={tuple(sample.shape)} OK")
    else:
        if fa_scale:
            print(f"[WARN] 发现 {len(fa_scale)} 个 fa_v.scale，v1 配方不应有")

    print("[PASS] 产物布局检查通过")


if __name__ == "__main__":
    main()
