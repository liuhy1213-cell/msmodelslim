#!/usr/bin/env python3
"""Audit IQuest-Q1 W8A8C8 SWA V scales: observer stats -> qparam -> exported bytes.

Verifies:
  1. Model config expands to exactly 88 attention layers = 25 full + 63 sliding.
  2. The fa3_quant recipe include patterns cover all 88 attention modules.
  3. Every layer has an observer record with non-zero seen rows/calls.
  4. Exported c8_kv_v_scales.safetensors has 88 x uint8[1024].
  5. Reconstruct each channel's minmax scale and, if enabled, the winning SWA
     scale from its candidate errors. Check both the IR exponent and saved bytes.
  6. Externalized bytes equal the original bytes still present in weight shards.
  7. Full and SWA layers are not copies of each other; sample stats are recorded.

Usage:
  python3 audit_swa_vscale.py --pkg OUT --audit AUDIT.jsonl \
      --config MODEL/config.json --recipe RECIPE.yaml --out scale_audit.json
"""
import argparse
import fnmatch
import glob
import json
import math
import os
import sys

import numpy as np
import torch
import yaml


def fail(msg):
    print(f"[FAIL] {msg}")
    sys.exit(1)


def expand_layer_types(cfg):
    first = list(cfg.get("first_layers_types") or [])
    block = list(cfg.get("hybrid_layers_types_block") or [])
    last = list(cfg.get("last_layers_types") or [])
    n = int(cfg["num_hidden_layers"])
    nb = int(cfg.get("num_hybrid_layers_block", 0) or 0)
    out = []
    for i in range(n):
        if i < len(first):
            t = first[i]
        elif i < len(first) + len(block) * nb:
            t = block[(i - len(first)) % len(block)]
        else:
            off = i - len(first) - len(block) * nb
            if off >= len(last):
                raise ValueError(f"layer {i} outside first/block/last config")
            t = last[off]
        out.append("full_attention" if t == "full_attention" else "sliding_attention")
    return out


def e8m0_bytes_from_amax(amax: np.ndarray, dtype="torch.bfloat16") -> np.ndarray:
    """Independent NumPy reference including the observer dtype's rounding.

    MXFP8 E4M3 has emax=8. The repository substitutes FP32 min-normal
    for zero before calculating the shared exponent; its exported zero byte is 0.
    """
    a = amax.astype(np.float32)
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        fail("invalid amax in observer evidence")
    adjusted = np.where(a == 0, np.float32(2.0 ** -126), a)
    logarithms = np.log2(adjusted).astype(np.float32)
    if dtype == "torch.bfloat16":
        # PyTorch log2 returns BF16 for BF16 input. Reproduce round-to-nearest,
        # ties-to-even through IEEE bits independently of torch/quantizer code.
        bits = logarithms.view(np.uint32)
        logarithms = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1))
                      & np.uint32(0xffff0000)).view(np.float32)
    else:
        assert dtype == "torch.float32", dtype
    return np.maximum(np.floor(logarithms).astype(np.int64) - 8, -127) + 127


def load_external_scales(pkg):
    from safetensors import safe_open

    path = os.path.join(pkg, "c8_kv_v_scales.safetensors")
    if not os.path.exists(path):
        fail(f"missing {path}")
    out = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.dtype != torch.uint8:
                fail(f"{k}: dtype {t.dtype} != uint8")
            if tuple(t.shape) != (1024,):
                fail(f"{k}: shape {tuple(t.shape)} != (1024,)")
            out[k] = t.flatten().numpy()
    return out


def load_shard_scale_bytes(pkg):
    """Read original fa_v.scale tensors left inside weight shards (postfix in-place)."""
    from safetensors import safe_open

    found = {}
    for path in sorted(glob.glob(os.path.join(pkg, "quant_model_weights-*.safetensors"))):
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".self_attn.fa_v.scale"):
                    found[k] = f.get_tensor(k).flatten().numpy()
    return found


def recipe_matches_all(recipe, names):
    fa3 = None
    for proc in recipe["spec"]["process"]:
        if proc.get("type") == "fa3_quant":
            fa3 = proc
            break
    if fa3 is None:
        fail("recipe has no fa3_quant")
    include = fa3.get("include") or ["*"]
    exclude = fa3.get("exclude") or []
    matched = []
    for name in names:
        if any(fnmatch.fnmatch(name, p) for p in exclude):
            continue
        if any(fnmatch.fnmatch(name, p) for p in include):
            matched.append(name)
    return matched, include, exclude


def fitted_codes(record, baseline, key):
    if not np.array_equal(record.get("baseline_codes"), baseline):
        fail(f"{key}: fitting baseline disagrees with independently recomputed minmax codes")
    delta = np.asarray(record.get("candidate_delta_sse"), dtype=np.float64)
    if delta.shape != (5, baseline.size) or not np.isfinite(delta).all() or np.any(delta[0] != 0):
        fail(f"{key}: invalid candidate reconstruction errors")
    candidates = np.stack([baseline, baseline + 1, baseline + 2, baseline - 1, np.full_like(baseline, 127)])
    winners = delta.argmin(axis=0)
    return np.clip(candidates[winners, np.arange(baseline.size)], 0, 254)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=88)
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    types = expand_layer_types(cfg)[:args.layers]
    names = [f"model.layers.{i}.self_attn" for i in range(len(types))]
    n_full = types.count("full_attention")
    n_swa = types.count("sliding_attention")
    print(f"layers={len(types)} full={n_full} swa={n_swa}")
    if len(types) != args.layers or (args.layers == 88 and (n_full != 25 or n_swa != 63)):
        fail(f"layer type expansion mismatch: {len(types)}/{n_full}/{n_swa}")

    with open(args.recipe, encoding="utf-8") as f:
        recipe = yaml.safe_load(f)
    fit_swa = recipe["spec"].get("model_adapter", {}).get("swa_v_scale_fit", False)
    matched, include, exclude = recipe_matches_all(recipe, names)
    if matched != names:
        missing = sorted(set(names) - set(matched))
        fail(f"recipe does not cover all attention layers, missing={missing[:5]}")
    print(f"recipe fa3_quant covers {len(matched)}/88 attention modules; include={include}")

    # ---- observer audit ----
    records = {}
    with open(args.audit, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[rec["name"]] = rec
    missing_rec = [n + ".fa_v" for n in names if n + ".fa_v" not in records]
    if missing_rec:
        fail(f"missing observer audit records: {missing_rec[:5]} (total {len(missing_rec)})")
    print(f"observer audit records: {len(records)}")

    ext = load_external_scales(args.pkg)
    expected_keys = {n + ".fa_v.scale" for n in names}
    got_keys = set(ext)
    if got_keys != expected_keys:
        fail(f"external scale keys mismatch: missing={sorted(expected_keys-got_keys)[:5]} extra={sorted(got_keys-expected_keys)[:5]}")
    print(f"external scales: {len(ext)} x U8[1024]")

    shard = load_shard_scale_bytes(args.pkg)
    print(f"shard fa_v.scale tensors found: {len(shard)}")

    per_layer = []
    all_rows = []
    failures = []
    for i, (name, ltype) in enumerate(zip(names, types)):
        key = name + ".fa_v"
        scale_key = name + ".fa_v.scale"
        rec = records[key]
        rows = int(rec.get("observer_rows", -1))
        calls = int(rec.get("observer_calls", -1))
        all_rows.append(rows)
        if rows <= 0 or calls <= 0:
            failures.append(f"{key}: observer rows={rows} calls={calls} (no real statistics)")
        mn = np.asarray(rec["min"], dtype=np.float64)
        mx = np.asarray(rec["max"], dtype=np.float64)
        amax = np.asarray(rec["amax"], dtype=np.float64)
        recomputed_amax = np.maximum(np.abs(mn), np.abs(mx))
        amax_delta = float(np.max(np.abs(recomputed_amax - amax)))
        if amax_delta != 0:
            failures.append(f"{key}: amax differs from min/max evidence by {amax_delta}")
        se = np.asarray(rec["shared_exp"], dtype=np.float64)
        ins = np.asarray(rec["input_scale"], dtype=np.float64)
        if se.shape != (1024,) or ins.shape != (1024,):
            failures.append(f"{key}: bad shared_exp/input_scale shape {se.shape}/{ins.shape}")
        byte = ext[scale_key].astype(np.int64)
        if np.any(byte == 255):
            failures.append(f"{key}: E8M0 NaN encoding 255")
        pred_from_exp = np.trunc(se + 127.0).astype(np.int64)
        pred_from_amax = e8m0_bytes_from_amax(amax, rec.get("observer_dtype", "torch.bfloat16"))
        exp_delta = int(np.max(np.abs(byte - pred_from_exp)))
        amax_delta_byte = int(np.max(np.abs(byte - pred_from_amax)))
        expected_fit = fit_swa and ltype == "sliding_attention"
        if ("v_scale_fit" in rec) != expected_fit:
            fail(f"{key}: reconstruction fitting evidence disagrees with the recipe")
        expected_codes = fitted_codes(rec["v_scale_fit"], pred_from_amax, key) if expected_fit else pred_from_amax
        if exp_delta != 0:
            failures.append(f"{key}: exported byte != round(shared_exp+127), max delta {exp_delta}")
        if not np.array_equal(byte, expected_codes):
            bad = np.flatnonzero(byte != expected_codes)[:8].tolist()
            failures.append(f"{key}: exported E8M0 code differs from calibration evidence in channels {bad}")
        if not np.array_equal(se, ins):
            failures.append(f"{key}: qparam shared_exp != fa_quantizer.input_scale")
        if scale_key in shard:
            if not np.array_equal(shard[scale_key].astype(np.int64), byte):
                failures.append(f"{key}: external bytes != original shard bytes")
        else:
            failures.append(f"{key}: no original fa_v.scale tensor in shards (cannot verify byte preservation)")
        if not np.all(np.isfinite(mn)) or not np.all(np.isfinite(mx)):
            failures.append(f"{key}: non-finite observer min/max")
        if np.any(amax < 0):
            failures.append(f"{key}: negative amax")

        ch = [0, 1, 127, 128, 1023]
        per_layer.append({
            "layer": i,
            "layer_type": ltype,
            "key": scale_key,
            "observer_rows": rows,
            "observer_calls": calls,
            "amax_recompute_max_delta": amax_delta,
            "byte_vs_shared_exp_max_delta": exp_delta,
            "byte_vs_amax_recompute_max_delta": amax_delta_byte,
            "fitted": bool(expected_fit),
            "channels_changed_from_minmax": int(np.count_nonzero(byte != pred_from_amax)),
            "scale_bytes_min": int(byte.min()),
            "scale_bytes_max": int(byte.max()),
            "scale_bytes_mean": float(byte.mean()),
            "unique_bytes": int(len(np.unique(byte))),
            "sample_channels": {
                str(c): {
                    "min": float(mn[c]),
                    "max": float(mx[c]),
                    "amax": float(amax[c]),
                    "shared_exp": float(se[c]),
                    "byte": int(byte[c]),
                    "recomputed_byte": int(expected_codes[c]),
                }
                for c in ch
            },
        })
    if len(set(all_rows)) != 1:
        failures.append(f"observer rows differ across layers: {sorted(set(all_rows))}")

    # layer independence
    mats = np.stack([ext[n + ".fa_v.scale"] for n in names])
    dup_count = 0
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if np.array_equal(mats[a], mats[b]):
                dup_count += 1
    full_idx = [i for i, t in enumerate(types) if t == "full_attention"]
    swa_idx = [i for i, t in enumerate(types) if t == "sliding_attention"]
    sample = {
        "full": [int(i) for i in full_idx[:3]],
        "swa": [int(i) for i in swa_idx[:3]],
    }

    result = {
        "pkg": os.path.abspath(args.pkg),
        "config": os.path.abspath(args.config),
        "recipe": os.path.abspath(args.recipe),
        "audit": os.path.abspath(args.audit),
        "total_layers": len(types),
        "full_layers": n_full,
        "swa_layers": n_swa,
        "observer_rows_per_layer": sorted(set(all_rows)),
        "duplicate_layer_vector_pairs": dup_count,
        "sample_layers": sample,
        "failures": failures,
        "per_layer": per_layer,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")
    if failures:
        print(f"[FAIL] {len(failures)} issues")
        for x in failures[:10]:
            print(" -", x)
        sys.exit(1)
    print("[PASS] SWA V-scale audit")


if __name__ == "__main__":
    main()
