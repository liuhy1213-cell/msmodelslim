# msModelSlim 量化方案开发指南

本文基于 `msmodelslim-iquest-q1-swa-v_scale` 分支，以 IQuest-Q1 的 W4A8C8 为例，覆盖源码定位、配方设计、校准、导出和推理验收。

## 1. 从 CLI 到量化产物

```mermaid
flowchart TD
    CLI["msmodelslim quant"] --> APP["NaiveQuantizationApplication._quant"]
    APP --> CONFIG["PracticeConfig → ModelslimV1QuantConfig"]
    APP --> MODEL["PluginModelFactory.create → 模型适配器"]
    CONFIG --> SERVICE["ModelslimV1QuantService.quant_process"]
    MODEL --> SERVICE
    SERVICE --> RUNNER["LayerWiseRunner → GeneratedRunner.generated_schedule"]
    RUNNER --> LOAD["加载当前层与校准样本"]
    LOAD --> LINEAR["LinearQuantProcessor → 权重参数与线性 IR"]
    LINEAR --> FA["FA3QuantProcessor → Q/K/V 校准与 IR"]
    FA --> SAVE["AscendV1Saver → 描述、索引与分片"]
    SAVE --> NEXT["卸载当前层，传递 hidden states"]
    NEXT -->|"下一层"| LOAD
    SAVE --> PKG["完成所有层后执行模型特定导出"]
```

| 层次 | 路径与入口 | 开发时关注的职责 |
| --- | --- | --- |
| CLI | `msmodelslim/cli/__main__.py` 和 `cli/naive_quantization/__main__.py` | 解析模型、运行设备、配置文件和输出目录 |
| 应用 | `msmodelslim/app/naive_quantization/application.py` | 构建模型适配器，选择或读取配方，校验 `spec.model_adapter`，调用量化服务 |
| 插件 | `config/config.ini`、`setup.py`、`model/plugin_factory/` | 由模型别名解析适配器，由 `apiversion` 解析任务配置及服务。安装时生成 entry points |
| 任务 | `core/quant_service/modelslim_v1/quant_config.py`、`quant_service.py` | 校验 `prior`、`process`、`dataset`、`save`，构建 Runner 并编排阶段 |
| Runner | `core/runner/layer_wise_runner.py` 和 `generated_runner.py` | 为同一层聚合同批样本，依次执行 `preprocess → process → postprocess`，在层间传递当前批输出 |
| 模型适配 | `model/iquest_q1/`、`model/interface_hub.py` | 加载模型与分片，构造逐层前向，提供 FA3 挂点和 IQuest 专家融合导出 |
| Processor | `processor/quant/linear.py`、`processor/quant/fa3/` | 按 include/exclude 选模块，安装量化器或 observer，部署对应伪量化 IR |
| 参数估计与 IR | `core/quantizer/`、`core/observer/`、`ir/qal/`、`ir/api/impl/` | 用 `QScheme` 描述 dtype、scope、symmetric。按 scheme 与 method 查找算法，以 `QParam` 携带参数、`QStorage` 携带数值 |
| 导出 | `core/quant_service/modelslim_v1/save/` | 按 IR 类型选择写盘函数，转换设备格式，生成 AscendV1 分片、索引和描述 |
| 数据与文件 | `lab_calib/`、`lab_practice/`、`infra/` | 管理配方、数据集、文件读写及评测基础设施 |

表中省略的相对路径均以 `msmodelslim/` 为根，`config/`、`setup.py`、`lab_calib/`、`lab_practice/` 位于仓库根。旧版 PTQ 模块位于 `msmodelslim/pytorch/`。当前方案使用 `modelslim_v1` 的 Processor、IR 和 AscendV1 saver。

### 1.1 逐层校准怎样跑

1. `IQuestQ1ModelAdapter.init_model()` 构建单层 BF16 壳，加载 embedding、头部和第 0 层。后续层由 `load_decoder_if_not_exist()` 按需读取。原始 MoE 的 `experts.fc` 和 `experts.proj` 展开为逐专家的 gate、up、down 投影。
2. `handle_dataset()` 用 IQuest tokenizer 编码。每条样本独立截断，`IQUEST_CALIB_SEQ_LEN` 默认 4096。少于 8 token 的样本会跳过。校准前向逐样本传递 hidden states，保留模型的 sliding-window mask 和 learned sink 路径。
3. `GeneratedRunner.generated_schedule()` 检查是否有依赖数据的处理器。纯动态或权重统计可以只遍历模型。只要包含 V per-channel observer，就会使用逐层前向。各样本生成器必须按同一顺序到达同一层。
4. `LinearQuantProcessor.preprocess()` 给命中的 `nn.Linear` 安装量化器。W4A8 per-block 本身 data-free，`postprocess()` 调用 `LinearQuantizer.deploy()` 取得线性 IR。后续 FA3 的校准前向可以直接使用已经替换的线性层。
5. FA3 前向采集 V 的逐通道极值，以及配置要求的 full-attention K 均值。`postprocess()` 生成注意力分支 IR。Runner 将前向输出传到下一层，Saver 落盘当前层并释放层权重。V observer 在收集时透传数值，因此这条前向模拟 W4A8 主干，对 C8 KV 写入、QFA kernel 和 decode 的精确误差需要通过运行时评测。

## 2. IQuest-Q1 W4A8C8 的实现

### 2.1 精度、覆盖范围和生效阶段

| 对象 | 方案 | 生效阶段 |
| --- | --- | --- |
| 权重 W4 | MXFP4 E2M1，对称 per-block，输入维每 32 个元素一组，E8M0 共享尺度 | 量化时由 BF16 权重计算，落盘打包为每字节两个 E2M1 |
| 激活 A8 | MXFP8 E4M3，对称动态 per-block，按 token 的输入通道分组 | ModelSlim 前向用伪量化模拟。vLLM-Ascend 运行时动态计算 |
| 注意力 Q/K | Q/K 动态 MXFP8 per-block | 推理时动态生成共享尺度。K 在全注意力层先做中心化 |
| KV Cache V | MXFP8 静态 per-channel，以头与头内通道为索引 | 量化时统计 V 极值。推理时加载 E8M0 字节 |
| MoE 路由、词嵌入、LM head、RMSNorm、sink | 保持源模型精度 | 作为普通模型张量导出 |
| MTP | 包整理时沿用 BF16 源模型的独立 `mtp/` 子包（存在时） | 独立草稿模型，由推理服务加载 |

`linear_quant.include` 命中主干每层 Q/K/V/O 投影、routed experts 路径和 dense MLP 的 gate/up/down。配置启用主干 88 层的 V 标定，其中 25 层 full attention、63 层 SWA。K 中心化只为 full 层生成约定的均值文件。开启 `shared_kv_num_layers` 的 IQuest 变体仍受原适配器的模型结构限制。

### 2.2 当前分支的量化公式

对每行权重的连续 32 个输入通道，令 `M = max(abs(w_i))`。这个配方走 `ir/api/impl/mx_quantization.py` 的 `calculate_mxfp4_qparam()` 与 `mxfp4_quantize()`。有限普通权重的计算如下。

```text
e = clip(floor(log2(M / (7/8) + 9.6e-7)) - 2, -129, 125)
s = 2^e
u = |w_i| / s
p = clip(floor(log2(u + 9.6e-7)), 0, 2)
q_i = sign(w_i) × min(6, floor(u × 2^(1-p) + 0.5) × 2^(p-1))
ŵ_i = q_i × s
scale_byte = uint8(e + 127)
packed_byte = code(q_even) | (code(q_odd) << 4)
```

E2M1 幅值表为 `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`，bit 3 为符号。源码对 `e < -127` 的网格值清零。这里的舍入和补偿因子来自当前 `minmax` 的 QAL 实现。新增策略时要区分该实现与 `core/dtype_ops/mxfp4_ops.py` 中独立的 ties-to-even 接口。

动态 MXFP8 激活和 Q/K 按块求共享指数。静态 V 先将 `[B,H,T,D]` 变成 `[B×T,H×D]`，跨样本汇总每个通道的极值。对非零有限统计量，当前 V 量化参数可写为 `e_v = max(-127, floor(log2(max(abs(v_min), abs(v_max)))) - 8)`，导出 `uint8(e_v+127)`。零值和指数溢出由 `calculate_mx_qparam()` 的边界分支处理。

K 中心化观察位置为 `k_proj → k_norm → RoPE → fa_k`，在 Q/K 动态量化前用 FP32 累加 `sum(K)`、`sum(abs(K))` 和 token 数。全注意力层导出 `[mean(K), mean(abs(K))]`。运行时中心化 K 和 sink key 都减去同一个均值，理想实数运算中每个 query 的所有 logits 减去相同的项，softmax 权重一致。量化后应实测数值偏差。

### 2.3 代码与部署格式

| 代码 | 本次作用 |
| --- | --- |
| `lab_practice/iquest_q1/iquest_q1_w4a8c8_mxfp4.yaml` | 组装已有 W4A8 线性组合和全层 C8 路径，指定单进程 `layer_wise` |
| `model/iquest_q1/iquest_q1_model.py` 的 `IQuestQ1MoE.forward()` | 已量化的专家调用 W4A8 伪量化 gate/up/down。原有 W8 路径保留 BF16 融合专家参考前向。这里决定后层的 V/K 能否看到 W4 专家误差 |
| `model/iquest_q1/model_adapter.py` | 增加 `calibrate_k_center`，在已注入的 full-attention `fa_k` 上收集均值并从 saver 后处理写盘 |
| `ir/w4a8_mx_dynamic.py` 与 `save/ascendv1.py` | 沿用现有的 `W4A8MXDynamicPerBlockFakeQuantLinear` 与 `on_w4a8_mx_dynamic_per_block()`，输出 `W4A8_MXFP` |
| `model/iquest_q1/expert_fusion.py` | 按专家编号堆叠，保持 gate 在 up 前，保留打包后的列维，写出仅供 MoE 方法分派的描述别名 |
| `script/quantize/iquest_q1_w4a8c8_oneshot.sh` | 完成量化、C8 外置和成品校验。空目录约束防止覆盖旧包 |

CPU 冒烟涉及两处兼容性修复。`IQuestQ1Config` 将 `tie_word_embeddings` 传给 Transformers 父类，保留 IQuest 的非共享 embedding 默认值。`GeneratedProcessUnit` 只在加速设备可用时清理设备缓存。

| 产物 | IQuest-Q1 格式 |
| --- | --- |
| 线性 `weight` 和 `weight_scale` | `uint8[N,K/2]` 与 `uint8[N,K/32]`。这里的 K 表示矩阵输入宽度 |
| `routed_experts.w13_weight`、`w13_weight_scale` | `uint8[E,2I,H/2]`、`uint8[E,2I,H/32]` |
| `routed_experts.w2_weight`、`w2_weight_scale` | `uint8[E,H,I/2]`、`uint8[E,H,I/32]` |
| 描述与索引 | `model_quant_type=W4A8_MXFP`，`group_size=32`，每层 `self_attn.quant_type=QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL` |
| `c8_kv_v_scales.safetensors` | 每个主干 Attention 一条一维 `uint8[1024]`，索引指向外置文件 |
| `kv_center/<layer>.pt` | 25 个 full 层各一份 `float32[2,8,128]`，TP rank 在 vLLM-Ascend 内部切分 |

N 为线性输出宽度，E 为专家数，I 为专家中间宽度，H 为主干隐藏维。理论上，被量化的同一矩阵每权重含共享尺度约 `0.5+1/32` 字节，相比 MXFP8 的 `1+1/32` 字节减少约 48.5%。整包还包括保留精度的张量和附件。服务内存、吞吐和精度以真机记录为准。

### 2.4 运行、冒烟与验证

在装有 PyTorch 和 Transformers 的环境中，使用 `python3 -m pip install .` 安装当前 checkout。NPU 量化与推理需要安装配套的 CANN 和 torch_npu。安装流程注册 `config/config.ini` 的插件入口，可用 `python3 -m msmodelslim.cli --version` 检查命令入口。

```bash
cd /path/to/msmodelslim-iquest-q1-swa-v_scale
unset IQUEST_MAX_LAYERS
MODEL_PATH=/mnt/sfs_turbo/models/IQuest-Q1 \
OUT=/mnt/sfs_turbo/models/IQuest-Q1-W4A8C8-mxfp4 \
DEVICE=npu:0 PYTHON=python3 \
bash script/quantize/iquest_q1_w4a8c8_oneshot.sh
```

脚本会运行 `verify_quant.py <OUT> --mode w4a8c8`。可以单独复查同一产物。检查覆盖主干投影、专家布局、W4 描述别名、每层 V scale 字节布局和 full 层 K 表。量化器按 K 维分块，部署 TP/EP 分片后的矩阵也须满足对应内核的对齐要求。真实量化用单进程，运行时可以单独配置 TP/DP/EP。

开发阶段可限制到前两至三层验证 CPU/NPU 前向、IR 与 saver。临时产物仅用于调试。

```bash
IQUEST_MAX_LAYERS=3 IQUEST_CALIB_SEQ_LEN=128 \
python3 -m msmodelslim.cli quant \
  --model_type IQuest-Q1 --model_path /path/to/bf16 \
  --save_path /path/to/fresh-smoke-dir --device cpu \
  --config lab_practice/iquest_q1/iquest_q1_w4a8c8_mxfp4.yaml \
  --trust_remote_code true
```

本地 vLLM-Ascend 的交接点位于 `quantization/configs/modelslim_config.py` 和 `quantization/methods/w4a8/w4a8_mxfp4.py`。前者解析描述和融合投影，后者注册 `W4A8_MXFP` 的 linear 与 moe 两条 scheme。线性路径用 `npu_dynamic_mx_quant` 产生 A8，用 `npu_quant_matmul` 消费 `float4_e2m1fn_x2` W4 权重。`models/iquest_q1/model.py::load_weights()` 加载 QKV 与 fused experts。`attention/attention_c8_mxfp.py::_kv_center_table()` 是 full 层 K 表的运行时消费者。

真机联调顺序如下。

1. 复用目标环境的 IQuest 启动命令，将主模型换为成品目录。使用 `--quantization ascend --kv-cache-dtype mxfp8`，全层 C8 测试时让 SWA 参与缓存量化。首先关闭 MTP，验证 `/v1/models` 和短请求，检查 dense、MoE 和 C8 加载日志。
2. 发实际覆盖滑窗边界与长上下文的请求。确认 full/SWA V scale 均已加载，full 层 K 表按实际 TP rank 正确切分。对比同口径的 BF16 或 W8A8C8 基线，保留采样、并发、输入输出长度和缓存条件。
3. 依次验证 MTP、目标并行拓扑及融合算子。记录任务准确率、空答案、异常 EOS、截断和每次生成长度，并记录显存、TTFT、TPOT 与吞吐。权重方案效果与融合后端兼容性分别验收。

### 2.5 按层试点 MoE W4A4

`MOE_W4A4_LAYERS` 接收从 0 开始的模型层编号，如 `1,5,9`。脚本根据源 `config.json` 校验编号，并拒绝稠密层、重复项和越界编号。每个选中层的全部 routed experts 的 gate/up/down 都使用 MXFP4 权重和动态 MXFP4 激活。未选中的专家、Attention 投影和稠密 MLP 使用 MXFP4 权重与动态 MXFP8 激活。

脚本从 W4A8C8 基线生成两个匹配范围互斥的 `linear_quant` 处理器，并在输出目录保存 `iquest_q1_mixed_quant_recipe.yaml`。校准前向运行实际选中的专家假量化投影。后续层的 K/V 统计使用这个混合精度前向传播的结果。全层 C8 仍使用动态 MXFP8 Q/K 和静态逐通道 MXFP8 V，K 中心化表只写入 full-attention 层。MTP 从源模型的 `mtp/` 原样带入（源模型包含时）。

在 Linux 昇腾容器、仓库根目录下执行。`MODEL_PATH` 需指向有完整 BF16 权重、配置和 tokenizer 的目录，`OUT` 需为空目录或新目录。安装与量化应使用同一个 Python。

```bash
python3 -m pip install .
unset IQUEST_MAX_LAYERS
export MODEL_PATH=/mnt/sfs_turbo/models/IQuest-Q1
export OUT=/mnt/sfs_turbo/models/IQuest-Q1-W4A4-W4A8-C8-pilot-1-5-9
export MOE_W4A4_LAYERS=1,5,9
export DEVICE=npu:0
bash script/quantize/iquest_q1_w4a8c8_oneshot.sh
python3 script/quantize/verify_quant.py "$OUT" --mode w4a4c8 --moe-w4a4-layers "$MOE_W4A4_LAYERS"
```

整包 `model_quant_type` 按 AscendV1 的优先级为 `W4A4_MXFP4`。vLLM-Ascend 根据逐层描述分派算子，选中专家层的 fused 权重、scale 和 `experts.0.*` 别名为 `W4A4_MXFP4`，其余目标投影为 `W4A8_MXFP`。校验会核对每个目标张量的标记、权重打包与共享尺度的形状、专家别名、C8 的 V scale 和 full 层 K 表。真机加载时沿用 `--quantization ascend --kv-cache-dtype mxfp8`，再检查目标 NPU/CANN 和 EP 路径能否执行 W4A4 MoE 算子。

## 3. 新量化方案开发步骤

### 3.1 明确推理端契约

从推理端的 scheme 注册和 loader 逆推配置。逐项列出量化支持的模块、运行时签名、dtype、scale/offset、block 轴和大小、权重打包顺序、分片对齐、融合前后的参数名。对量化与保留精度的模块分别列出预期描述。先决定混合量化粒度，尤其是共享一个融合权重的 Q/K/V、gate/up 和同组专家。

### 3.2 优先用现有 Processor 组合

1. 选择与模型结构最接近的 `lab_practice` 配方，设置 `apiversion`、`metadata`、`spec.process`、`dataset` 与 `save`。
2. 按模型实际 `named_modules()` 写入 include/exclude。核对符合条件的类型、名称和数量。区分模型本体的张量名、校准适配器模块名与推理端参数名。
3. `linear_quant` 的 act/weight 都使用 `QConfig`。四元组为 dtype、scope、symmetric、method，扩展参数位于 `ext`。先枚举 `core/quantizer/impl/` 的注册项，再核对 `ir/` 的 act/weight scheme 配对与 saver 的分派。
4. 先使用显式 `--config_path`。在目标模型、引擎与设备通过验证后填写验证标签与评分。更改配方时保留固定的校准数据版本、样本数与长度。对于静态 scale、GPTQ 或平滑策略，还需记录采样规则、输入分布与预处理顺序。

### 3.3 增加算法、IR 或 Processor

| 增量 | 修改点 | 验收重点 |
| --- | --- | --- |
| 同一 dtype/scope 的新截断或搜索算法 | 在 `core/quantizer/impl/` 实现 `AutoWeightQuantizer` 或 `AutoActQuantizer`，注册键为 `(QScheme, method)`。通过对应 `impl/__init__.py` 载入 | `get_q_param()`、`get_q_storage()` 及伪量化误差与参考一致，声明准确的 data-free 属性 |
| 新 dtype 或新张量布局 | 扩展 `ir/qal/qbase.py` 的 dtype/scope，以及 `ir/api/impl/` 的 `calculate_qparam`、`quantize`、`dequantize`。用 `QFuncRegistry` 注册 | 先用单块参考向量验证指数、零值、边界、舍入和复原，再检查奇数维或不整除时的处理 |
| 新线性 act/weight 组合 | 实现 `AutoFakeQuantLinear`，通过 `QABCRegistry` 注册 `(act_scheme, weight_scheme)`，确保 `ir/__init__.py` 导入 | 伪量化前向的 shape、dtype、bias 和激活动态行为正确 |
| 跨模块处理或校准逻辑 | 在 `processor/` 定义带 `type: Literal` 的 `AutoProcessorConfig` 和对应 `AutoSessionProcessor`，注册后导入 `processor/__init__.py` | 验证模式匹配、hook 安装与清理、样本覆盖、处理器前后顺序和逐层卸载 |
| 新模型或特殊前向 | 在 `model/<family>/` 实现模型适配器和 loader，按需实现 Pipeline、FA3、SmoothQuant 或 Saver 扩展接口，在 `config/config.ini` 注册别名 | 数据集到输入的映射、真实 forward 与逐层 forward 对齐，长上下文、共享模块、变长输入和分片加载正常 |
| 新部署格式或保存方式 | 先补 Saver 的 IR 分派。单模型命名变换可用 `AscendV1SaveTransformInterface`，新增格式参考 `format/` 的插件和 writer | 标准 safetensors 索引、描述和 loader 三方互相验证。需要权重转换或反读时同时适配对应 decoder |

例如，接入一个只改 MXFP4 共享指数搜索的 `my_method`，可以保留现有 `mxfp4_per_block_sym` scheme。新增量化器实现应在 `init_weight()` 接收原权重，在首次 `forward()` 或获取 qparam 时完成搜索，保留原始矩阵形状，并返回 saver 期望的共享指数。配置中只把权重方法换为 `method: my_method`。如果方法依赖激活或输出误差，需要让处理器参与数据前向，并在测试中对照输出误差与导出码值。

### 3.4 验收与故障定位

| 阶段 | 最小验收 | 常见故障定位 |
| --- | --- | --- |
| 配方 | 配置能通过 Pydantic 校验，目标模块覆盖符合预期 | 报 unsupported scheme 时检查 dtype/scope/method、插件是否安装、实现是否被导入 |
| 数值 | 单块编码和尺度可手算，伪量化输出有限 | 核对 observer 归约轴、E8M0 的 127 偏置、FP4 半字节顺序、临界值舍入 |
| 校准 | 每个需标定的模块均收到样本，前一层输出传递到下一层 | observer 空值时检查 include/exclude、FA3 挂点和数据长度。通过 `IQUEST_VSCALE_AUDIT` 记录 V 的行数和 amax |
| 导出 | 检查描述、索引引用、头部 shape/dtype、别名与附件 | 专家尺度维度或融合类型错误时，从逐专家输出对照 gate/up 顺序、block 轴和每专家数量 |
| 推理 | 服务识别线性、MoE 和缓存方案，完成真实生成 | 遇到 scale 装载失败时先检查 loader 别名、TP 分片和尺寸。遇到算子错误时检查 NPU/CANN 与执行后端 |
| 性能与精度 | 相同条件下对比基线，精度和性能分别达标 | 随机 EOS 或断尾时成对比较 C8 与 BF16 KV，再比较 MTP 开关，保留具体失败样本和解码日志 |

当前仓库已有 `test/cases/ir/test_w4a8_mx_dynamic.py`、`test/cases/processor/quant/test_w4a8_mx_linear_quant_processor.py` 及 `test/smoke/test_w4a8.py`。IQuest 新路径需额外覆盖 FP4 专家对前向的影响、V 的全层索引以及 K 表的 full-only 约束。发布时应记录模型、配方、校准数据、ModelSlim、vLLM-Ascend 和 CANN 版本。
