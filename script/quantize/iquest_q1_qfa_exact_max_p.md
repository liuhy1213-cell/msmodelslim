# IQuest-Q1 exact-max P 标定回放

在原量化 YAML 的 `spec` 下设置以下选项，可以在 ModelSlim 的 IQuest attention 前向中模拟 QFA 对 P 的 FP8 舍入。适用于 Full 和 SWA 均走 C8 QFA 的标定实验。

```yaml
spec:
  model_adapter:
    qfa_p_mode: exact_max
    qfa_full_p_scale: 1
```

Full 层取部署使用的 `p_scale`。普通 Full 配置取 1，启用 `full_mx_recipe` 的 Full 配置取 448。SWA 层取 448。省略 `qfa_p_mode` 时使用原来的 eager 前向。

回放沿 K 分块维护精确的累计最大值。在归一化前，把当前分块的指数权重按 E4M3FN 舍入，用于乘 V。分母累加舍入前的指数权重。IQuest 的 128 维头按 256 个 K 分块。Q/K/V 沿用配方本身的 FA3 挂点。

有 learned sink 时，回放使用 FA3 钩子之前的 Q 计算 sink logit。`iquestn2tgdpmax` 包先把 `m − ln(p_scale)` 写进行最大值缓冲区，再与 `ln(sum(scaled_exp))` 相加，返回标准的 log-sum-exp（LSE）。核验现场内核可用单个可见 K，把普通 logit 和 sink logit 都设为 0、V 设为 1、`p_scale` 设为 448。这个包对应的 LSE 应接近 0，含 sink 的 BF16 输出应为 0.5。

用相同的 scores、V、mask 和 sink 对比 `o_proj` 之前的输出，可以单独验证 P 的计算。重新标定之后的整模精度需要另外评测。
