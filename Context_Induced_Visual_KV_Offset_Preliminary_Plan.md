# 多模态 KV Cache 上下文偏移规律：预实验规划

> Context-Induced Visual KV Cache Offsets: Preliminary Experiments for Cross-Agent Reuse  
> 版本：v1.0 | 2026-12-17 | 项目：`mixkle/vlm-cache`  
> 范围：仅验证问题一（跨图像偏移规律）与问题二（跨上下文偏移规律）。

## 1. 研究背景与目标

此前 E0–E4 固定文本上下文，分析视觉变化对 KV Cache 的影响，并初步验证选择性复用的可行性。本阶段改变研究对象：多个同构 VLM Agent 具有不同的前置角色指令、任务目标或历史文本，但接收到完全相同的视觉内容。希望理解前置上下文如何改变视觉 KV，而不是再次证明视觉内容相似时 KV 也相似。

系统场景：Agent A 已计算共享图像的视觉 KV，Agent B 拥有独立上下文，需要使用该图像完成推理。若上下文诱导的偏移具有可预测、可迁移的规律，未来可能在不完整重做目标视觉 Prefill 的条件下适配缓存。当前不实现网络传输、不设计最终缓存算法、不研究问题三的因素分解，也不预设偏移一定可预测。

### 1.1 文献依据与研究边界

| 工作 | 证据等级 | 对本阶段的启示与边界 |
|---|---|---|
| [KVCOMM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1a074a28c3a6f2056562d00649ae6416-Abstract-Conference.html), NeurIPS 2025 | 正式发表 | 文本跨上下文偏移及 Anchor 估计；本计划的问题一对应其 Offset Proximity 在视觉 Token 上的检验。不能把简单视觉扩展作为已确立的新贡献。 |
| [Visual Representations inside the Language Model](https://arxiv.org/abs/2510.04819), COLM 2025 | 正式发表 | 文本前缀可改变 LLM 内部视觉 Value 的感知能力；功能变化不等于偏移向量具有可预测的语义几何结构。 |
| [Kamera](https://arxiv.org/html/2606.23581v1), 2026.06 | 预印本 | 分析多模态跨内容块条件信息、低秩修正与上下文变化边界；低秩不等价于跨样本偏移相同或可预测。重点关注 §4、§6、附录 B/D。 |
| [KVCMAS](https://arxiv.org/html/2609.34060v2), 2026.10 v2 | 预印本，未在本计划中确认正式录用 | 将低秩、链式跨 Agent 修正用于语言和视觉语言任务。表明简单 Anchor 扩展已有竞争方案，需检验视觉偏移规律及未见上下文的泛化，而非仅证明可以复用。 |

本计划是在上述文献边界下开展现象验证，而非声称相关研究空白已经被穷尽。若后续发现等价的正式研究，应将相应实验定位为复现或外部验证，并及时调整研究方向。

### 1.2 两个研究问题

- **RQ-C1：相同上下文变化对不同图像的影响是否一致？** 固定上下文转移，改变图像及视觉 Token，比较偏移向量是否存在公共规律；检验视觉特征距离能否预测偏移距离，以及历史视觉 Anchor 是否能估计未见图像的偏移。
- **RQ-C2：相同图像在不同上下文中的偏移是否具有规律？** 固定图像，改变前置文本上下文，检验语义相近、改写、任务冲突等关系能否反映在视觉 KV 偏移空间；检验已知上下文的偏移是否能够迁移至未见上下文。

两者构成一个交叉实验：同一图像集合与同一上下文集合进行笛卡尔积，所有缓存独立提取，后续分别沿图像维度、上下文维度分析。不将 RQ-C1 的结论自动推广至 RQ-C2。

## 2. 数学定义与实验对象

设 $I_i$ 为图像，$P_j$ 为图像之前的文本前缀，$P_0$ 为中性参考前缀。模型权重、图像预处理、聊天模板和后缀保持一致。

$$C^X_{l,h,u}(P_j,I_i)\in\mathbb R^{d},\quad X\in\{K,V\}$$

其中 $l,h,u$ 分别表示 LLM 层、KV Head、视觉 Token 位置。对于 Qwen2.5-VL-3B，沿用 E0 验证的配置：36 层、2 KV Head、256 个视觉 Token（448×448 输入）、128 维 Head，K/V 分别保存为 `[36,2,256,128]`。

定义中性参考偏移和一般跨 Agent 偏移：

$$\Delta_j(I_i)=C(P_j,I_i)-C(P_0,I_i)$$

$$\Delta_{a\to b}(I_i)=C(P_b,I_i)-C(P_a,I_i)=\Delta_b(I_i)-\Delta_a(I_i)$$

以下计算均对 K、V 分开执行，默认使用等长度前缀与相同视觉 mRoPE 坐标；差值运算转 FP32。原缓存使用 BF16 存储。后续如需使用归一化偏移进行统计，必须与原始偏移及其范数同时报告。

**必须区分四个概念：** 原始 KV 的相似性、偏移的幅度、偏移向量之间的相似性、偏移预测后真实缓存的重构质量。原始 KV 很相似并不代表偏移相似；偏移余弦很高也不代表幅度可迁移。

## 3. 实验环境与变量控制

| 项目 | 主实验配置 |
|---|---|
| 模型 | Qwen2.5-VL-3B-Instruct，固定现有模型 revision |
| GPU | 单张 RTX 3090 24 GB |
| 依赖 | 复用仓库现有环境（README 记录 PyTorch 2.5.1+cu121、Transformers 4.53.3），运行前核对真实版本 |
| 精度 | BF16 推理；FP32 偏移和指标计算；`eval()`、`inference_mode()` |
| 视觉输入 | 448×448；统一 resize/letterbox 与处理器参数；记录实际 `image_grid_thw` |
| 共享模态 | 单张图像；不使用视频、多图及异构模型作为主实验 |
| 前缀语言 | 英文，避免跨语言混杂 |
| 训练 | 不训练 VLM；主实验仅统计与无训练近邻预测 |
| 随机性 | 数据、划分、采样、随机对照固定 seed（如 42）；随机预测另用 3 个 seed |

### 3.1 输入序列

使用同一个聊天模板和系统前缀，把变化文本放在图像之前；所有样本使用完全相同的图像后缀（如 `Describe the image.`）。示意：

```text
[固定 system / chat wrapper]
[可变 Agent 前缀 P_j]
[vision_start][visual tokens ...][vision_end]
[固定后缀 / question]
```

对不同图像、不同上下文，每次从空缓存进行完整 Prefill。仅提取视觉 placeholder 对应的 KV，禁止把相同文本 KV 混入统计。Vision Encoder 的输出（进入 LLM 之前、经过 merger/projector 的视觉 embedding）也保存一次，用于 RQ-C1；确认其在相同图像不同前缀下保持一致。

### 3.2 位置与长度控制（强制）

1. 主实验所有 $P_j$（包括 $P_0$）必须在**完整聊天模板序列化后**满足相同的图像前实际 token 数；检查图像索引、mRoPE 三轴坐标、视觉网格、attention mask 均一致。禁止简单用字符串长度代替 Token 长度。
2. 优先通过人工改写自然文本实现等长；例如将目标可变文本长度设为 32 Token，无法满足时从预先规定的 24/32/48 档选择一档作为主实验。不要通过插入大量无意义词语、可见 padding 或改变 attention mask 强行凑齐。
3. 相同图像不同前缀的视觉位置相同，因此主分析直接比较存储中的 post-RoPE K 即可；同一位置的旋转是共同变换。需要比较不同空间位置的 K 向量时，优先使用经过验证的 pre-RoPE K（或按模型实际 mRoPE 逆旋转），同位置分析与跨位置分析不得混合。
4. 可选长度诊断单独执行：对比相同语义的不同长度前缀，并分别记录原始 K 与去除直接位置旋转后的 K。逆旋转仅消除直接的 Key 坐标旋转，不能消除位置变化已经通过 Attention 造成的隐藏状态变化；V 也可能间接受影响。不能把剩余差异全部归因于语义。
5. 原图填充区域采用现有有效 Token mask，主指标排除填充网格；全 Token 指标另存。两图同位置比较取有效掩码交集；不同位置匹配仅使用各自有效 Token。统计样本数必须记录。

## 4. 数据集与上下文设计

### 4.1 图像集合

复用已有 COCO val2017 下载和 manifest 流程，不要求重新使用 E2 视频数据。本阶段不需要真实时序关系。

| 图像组 | Smoke | Full | 用途 |
|---|---:|---:|---|
| 独立自然图像 | 8 | 48 | 跨图像规律、独立测试 |
| 自然图像的受控变体 | 4 | 24 | 构造已知视觉相似度的正对照 |
| 合计 | 12 | 72 | 与全部前缀交叉 |

Full 建议从 12 个预定义场景/内容分层各取 4 张独立图像（可按 COCO 类别与场景条件构造分层，不要求类别互斥，但每张图只归入一个预定义层）。包含人物、车辆、室内、户外、物体丰富场景等。每层选 1 张原图，增加两个受控变体（轻微亮度变化、局部遮挡或小物体位移，强度复用 E1 的配置）；共 24 个变体。不同图像相似度不依赖这些变体定义，应同时评估自然图像之间的关系。

将每层 4 张原图按 2/1/1 分配到 train/val/test，合计 24/12/12 张原图；所有变体跟随来源原图分配。划分在运行前固定，禁止同源图像变体进入不同集合。Smoke 仅调试，不依据其现象修改 Full 的主要假设。

图像 manifest 记录：`image_id, source_id, coco_id, stratum, split, transform, image_sha256, valid_token_mask, grid_thw`。图片及变体保存在同一可复现数据目录。

### 4.2 前缀集合

Full 采用 8 个语义意图，每个意图 3 个自然表达（共 24 个变化前缀），再加 1 个中性参考前缀，共 25 个前缀。以四个任务维度的相反指令为骨架，具体语句先编写再经过 tokenizer 等长检查。

| 意图 ID | 语义意图（示例，非最终等长文本） | 对立意图 |
|---|---|---|
| H1 | 关注人物及其活动 | H2：忽略人物及其活动 |
| H3 | 关注车辆及其状态 | H4：忽略车辆及其状态 |
| H5 | 关注物体颜色与外观 | H6：忽略物体颜色与外观 |
| H7 | 关注物体空间位置及关系 | H8：忽略物体空间位置及关系 |
| P0 | 中性视觉分析指令，不指定关注对象 | 无 |

每个意图编写 3 个版本：常规表达、低词汇重叠改写、不同句式改写。跨意图的相反指令尽量保留主题词和句式，以构造高词汇重叠、不同语义的困难对照。另保留不涉及相同主题的不同意图对。示例：

```text
关注人物：Prioritize people and their actions when interpreting the scene. ...
同义改写：Focus your observations on human activity and behavior. ...
反向指令：Deprioritize people and their actions when interpreting the scene. ...
```

上例不保证等长，不能直接作为最终输入。正式 `contexts.jsonl` 需存储原文、模板版本、token IDs、token 数、意图组、对立组、改写编号及人工检查标签。中性 P0 是一个明确的参考上下文，并非无上下文真值；附加无前缀参考仅用于敏感性分析，不与主实验混合。

**语义标签定义在实验之前。** 同义、对立、不同主题为主关系；句向量相似度不是语义真值，尤其可能无法区分否定。建议由第二位标注者复核，若无人协助，至少执行独立的二次人工检查并记录分歧。另对每张自然图像预标注是否含有人、车辆等相关内容，用于分析上下文与视觉内容匹配程度（不使用目标 KV 或目标生成结果决定标签）。

Smoke 采用 4 个意图 × 2 种表达 + P0（9 个前缀）。Full 前冻结语料、划分和分析阈值。按意图内部留出第 3 个改写作未见改写测试；额外进行 4 折留一主题轴测试（每次同时留出一对相反意图，6 个前缀）。二者分别表示已见意图的新表达与未见意图，不可混称。

### 4.3 数据规模

| 阶段 | 图像 × 前缀 | 独立 Prefill 数 | 仅视觉 BF16 K/V 理论体积 |
|---|---:|---:|---:|
| Smoke | 12 × 9 | 108 | 0.95 GiB |
| Full | 72 × 25 | 1,800 | 15.82 GiB |

体积按单样本 9 MiB 计算，不含 embedding、元数据、日志、控制实验及中间结果。建议预留至少 35 GiB 磁盘空间；不永久保存所有两两偏移或所有逐 Head 配对张量，按需计算并汇总。不要将 1,800 个样本全部堆进 GPU。E0 的时延只是历史参考，实际吞吐在 Smoke 中测量，不预先承诺运行时长。

## 5. C0：缓存提取与上下文因果对照（必须先通过）

目的：确认测得的是前置文本诱导的视觉 KV 变化，而不是提取错误、位置变化或数值噪声。

| 编号 | 对照设计 | 预期或判定方式 |
|---|---|---|
| C0-A | 同图、同前缀独立重复 3 次 | K/V 误差接近数值噪声下限；报告最大值、P95、零误差比例 |
| C0-B | 图像前缀相同，只修改图像之后的问题 | 在因果注意力、共同视觉坐标及视觉 encoder 输入一致条件下，视觉 KV 应保持一致 |
| C0-C | 同图、等长不同前缀（同义/对立/不同主题） | 量化实际偏移及 K/V、逐层分布；不规定偏移必须很大 |
| C0-D | 相同图像，不同文本前缀，比较进入 LLM 的视觉 embedding | 应一致或处于重复噪声范围 |
| C0-E | 不同图像、同一前缀 | 验证图像敏感性及 mask/网格一致性 |
| C0-F | 仅在可选变长度诊断中测试 mRoPE 逆旋转 | 对人工向量验证旋转/逆旋转误差；不能用此项替代等长主实验 |

选择至少 4 张 Smoke 图像。C0-A/B/D 的归一化误差 P95 暂定 ≤1e-3，且不应出现系统性差异；如果现有 BF16/backend 数值噪声超出阈值，先调查、记录并冻结新的噪声判据再进行 Full，而非静默放宽。C0-C 偏移若接近噪声，则如实报告该条件未形成可测偏移。第一层 K/V 在视觉输入及坐标一致的架构下可能没有上下文偏移，不应因接近零而被视为提取失败。

输出：`c0_checks.json`、`c0_repeat_metrics.csv`、`fig_c0_layer_offset.png`、控制报告。验收后再运行 C1/C2。

## 6. 共用评价指标

以下向量或张量可按单 token/head、layer/head、全层进行计算，K/V 分开报告。整体 Frobenius 指标与逐向量均值是不同统计口径，均需标注。

### 6.1 偏移幅度

$$M_j(I)=\frac{\|\Delta_j(I)\|_F}{\|C(P_j,I)\|_F+\epsilon}$$

同时记录 $\|\Delta\|_F$、每 Token RMS 和非零偏移覆盖率，用来区分上下文影响的强弱。

### 6.2 两个偏移向量的相似性

$$s(\Delta_a,\Delta_b)=\frac{\langle\Delta_a,\Delta_b\rangle}{\|\Delta_a\|_2\|\Delta_b\|_2}$$

$$d(\Delta_a,\Delta_b)=\frac{\|\Delta_a-\Delta_b\|_2}{\sqrt{(\|\Delta_a\|_2^2+\|\Delta_b\|_2^2)/2}+\epsilon}$$

另记录幅度比或对数范数比。距离 $d$ 越小越好，余弦 $s$ 越大越好，两者共同反映方向与大小。上述距离对称，避免交换参考顺序改变结果。

近零偏移：以 C0 重复差值的 P99（相同层/head 的绝对范数或 RMS）与 1e-6 数值下限的较大值定义噪声底，低于该底的向量不计算方向相似度，记为 NA 并单独报告比例。对真实零偏移的预测仍保留绝对重构误差。禁止将 0/0 余弦强制设为 1，也不只报告删除近零向量后的漂亮结果。

### 6.3 偏移预测的重构指标

$$\hat C=C_{\mathrm{src}}+\hat\Delta$$

$$E_{\mathrm{offset}}=\frac{\|\hat\Delta-\Delta\|_F}{\|\Delta\|_F+\epsilon},\qquad E_{\mathrm{cache}}=\frac{\|\hat C-C_{\mathrm{target}}\|_F}{\|C_{\mathrm{target}}\|_F+\epsilon}$$

$$G=1-\frac{\sum\|\hat\Delta-\Delta\|_F^2}{\sum\|\Delta\|_F^2}$$

$G$ 表示相对于不修正（Zero Offset）的误差能量恢复比例，1 为完美恢复，0 为没有改善，负值为预测有害。按 test 集合求和后计算，避免极小偏移放大比率。使用 FP32 计算重构误差，另记录 BF16 写回后的误差。

---

## 7. C1：相同上下文变化对不同图像的影响（RQ-C1）

### 7.1 C1-A：跨图像偏移一致性

固定 $P_0\to P_j$，对于不同图像 $I_a,I_b$：

$$\Delta_a=C(P_j,I_a)-C(P_0,I_a),\quad\Delta_b=C(P_j,I_b)-C(P_0,I_b)$$

计算同位置有效视觉 Token 的偏移余弦、距离、幅度比，并汇总到 layer/head 与图像对；分析以下三种图像关系：

| 组别 | 图像关系 | 作用 |
|---|---|---|
| A0 | 相同图像（独立提取） | 偏移一致性上限 |
| A1 | 同源受控变体 | 强视觉相似性对照 |
| A2 | 自然图像，高视觉特征相似度 | 检验非同源内容的偏移规律 |
| A3 | 自然图像，低视觉特征相似度 / 跨场景 | 负对照 |
| A4 | 同一图像对但不同上下文转移 | 区分上下文效应与普遍公共方向 |

视觉相似度主指标使用模型进入 LLM 前的视觉 embedding：全图平均池化余弦及相同位置 patch embedding 距离；SSIM/RGB MAE 仅辅助。自然图像相似度按 train 集合分位点确定 high/low（例如上/下三分位），test 固定使用相同边界并报告样本数。若 test 分组过稀，以连续相关分析为主。

**核心问题不是**同源图像的偏移是否更接近，而是对不同来源的视觉内容，视觉相似度是否仍能解释偏移距离。对每个固定上下文转移分别计算 Spearman 相关，再汇总；报告不同上下文、K/V、层级间的异质性。

### 7.2 C1-B：视觉 Token 级 Offset Proximity

更贴近 KVCOMM 的 Token 级发现。对于相同转移 $P_0\to P_j$ 下两张不同图像中的视觉 Token $u,v$：

$$d_e=\|\bar e(I_a,u)-\bar e(I_b,v)\|_2,\qquad d_\Delta=d(\Delta_j(I_a,u),\Delta_j(I_b,v))$$

$\bar e$ 为 L2 归一化的输入视觉 embedding。主实验限定 $u=v$，跨图像同位置比较；额外实验允许跨位置近邻，K 必须使用验证过的 pre-RoPE 表示，且与同位置结果分开。

对每个自然图像和意图，从有效 Token 中固定抽样（如最多 32 个）；对每个查询 Token，在其他来源图像内选择视觉 embedding 最近、远距离、随机匹配的候选各若干（如 4 个），并做同位置随机对照。避免同一图像/变体作为自己的 Anchor。比较各组偏移距离，并画出 $d_e$ 与 $d_\Delta$ 的分箱趋势。记录匹配位置、距离及是否跨图像；不把数万 Token 对当作独立统计样本。

### 7.3 C1-C：跨图像偏移预测（无训练机制探针）

验证前两组发现能否产生实用的偏移估计，而非仅有相关性。固定上下文转移、只使用 train 来源图像的真实偏移作为 Anchor，val 选择超参数，test 图像及其同源变体完全未见。

| 方法 | 预测方式 |
|---|---|
| Zero | $\hat\Delta=0$，直接复用参考 KV |
| Random Anchor | 随机取其他来源图像的同位置偏移；3 seeds |
| Mean Anchor | 同一转移下训练图像同位置偏移的均值 |
| Image-NN | 用全图视觉 embedding 选近邻图像，迁移其同位置偏移 |
| Token-NN | 用同位置视觉 embedding 选近邻 Anchor Token（主实验）；跨位置版本可选 |
| Oracle | 真实目标偏移，仅作为数值重构上限，不作为可部署方法 |

近邻加权可用 $w_i\propto\exp(\mathrm{cos}(e,e_i)/\tau)$，val 从 $k\in\{1,3,5\}$、$\tau\in\{0.05,0.1,0.2\}$ 中选择，固定后评估 test。对于缺失有效位置的 Anchor，排除该 Anchor；无可用 Anchor 时回退 Zero，报告覆盖率。不得使用目标上下文视觉 KV 决定 Anchor 或权重。

以上首先使用中性参考 $C(P_0,I)$。为验证跨 Agent 实际意义，另选预先固定的 4 个非中性源—目标转移（同义与相反意图各 2 个），直接预测 $\Delta_{a\to b}$，参考缓存为发送 Agent A 的真实 KV；区分需要额外中性 Prefill 的诊断与真正跨 Agent 的估计。复用完整目标缓存仅用于最终评价。

### 7.4 C1 输出与判定

- Fig.C1-1：图像关系 vs 偏移余弦/距离分布（K/V 分面，同源与独立来源分别展示）。
- Fig.C1-2：视觉 embedding 距离 vs 偏移距离，逐层 Spearman 热力图及分箱散点图。
- Fig.C1-3：近邻/随机/远邻 Token 的配对偏移距离。
- Fig.C1-4：未见图像预测的 $G$、$E_{offset}$、$E_{cache}$，含 Zero/Mean/NN。

支持证据：自然图像中视觉距离与偏移距离具有稳定正关联，且视觉近邻在未见来源图像上比随机、均值更好。若仅同源变体有效，则结论限制在受控近似图像；若 Mean 与 NN 接近，则可能只有公共偏移成分，不能声称视觉近邻具备额外预测价值；若所有预测接近 Zero 或更差，应如实判定该路径缺乏当前证据。

## 8. C2：相同图像在不同上下文中的偏移规律（RQ-C2）

### 8.1 C2-A：上下文语义与偏移空间的几何关系

固定 $I$，比较 $P_j$ 与 $P_k$ 相对于同一中性参考的偏移：

$$\Delta_j(I),\quad\Delta_k(I)$$

构造四种前缀对关系：同意图改写（含低词汇重叠）、相反意图（高词汇重叠）、不同主题、完全相同前缀的重复对照。主分析排除重复对照以免人为拉高相关性；对立组和同义组不能仅靠句向量相似度区分。

上下文关系采用三类独立信息：

1. 人工预标注的语义意图关系（主指标）；
2. 冻结句向量模型（例如 `sentence-transformers/all-MiniLM-L6-v2`，记录 revision）的 cosine；
3. Token Jaccard/词汇重叠率、可选编辑距离，以及真实 Token 长度（主实验等长）。

对每张图像生成 24×24 上下文偏移距离矩阵（K/V、逐层），同时生成语义相似度和词汇相似度矩阵。比较同意图改写与对立意图的偏移距离；计算每图语义距离与偏移距离的 Spearman。使用图像内中心化或回归/分层比较控制词汇相似度，检验语义关系是否提供超越词汇重叠的解释力。尤其比较低词汇重叠同义对与高词汇重叠反义对。

由于所有偏移减去同一个 $C(P_0,I)$，共用参考可能造成表面相关。额外选择另一个预先指定的等长中性参考（可在 Full 后额外对 12 张 test 原图提取），重复关键对比，并直接计算 $\|C(P_j,I)-C(P_k,I)\|$ 与绝对 RMS；若规律依赖某个参考，应报告参考敏感性。

### 8.2 C2-B：上下文语义效应的条件与可重复性

分别分析：

- 同义改写的偏移一致性在不同图像上是否稳定；对立意图未必产生相反向量，不能将负余弦当作先验要求。
- 当关注对象存在与不存在时，偏移幅度、方向和层级分布是否不同（使用预先固定的内容标签）。
- 语义对比效应在 K/V、不同层是否一致，是否由极少数异常层或公共参考主导。
- 可选长度诊断（8 张图、4 个上下文意图、不同长度的语义近似表达）：比较等长结论与变长度条件，不将其解释为纯语义因果效应。

可选扩展：仅当主实验可辨识语义效应时，增加 6–12 条短 Agent 历史上下文（正确历史、无关历史、错误历史），复用同一等长原则，单独报告。角色指令不自动代表实际多轮 Agent 历史，主实验的结论不得直接推广到动态长上下文。

### 8.3 C2-C：未见上下文偏移预测

固定图像 $I$，将目标上下文 $P_*$ 隐藏，只允许访问该图像在已知前缀下的偏移和目标前缀文本。此处检验的是上下文迁移的规律，而非已经拥有完整目标视觉 KV 的离线修复。

| 方法 | 预测方式 |
|---|---|
| Zero | 不修正 |
| Mean Context | 已知上下文偏移均值 |
| Random Context | 随机选已知上下文偏移（3 seeds） |
| Lexical-NN | 根据 Token Jaccard 选择已知前缀 |
| Semantic-NN | 根据冻结句向量距离选择已知前缀 |
| Intent-Oracle | 知道人工意图标签时选择同意图 Anchor（仅已见意图的新改写场景可用；标签参照，不是数值上界） |
| True Offset | 真值修正，仅 sanity check |

评估两种划分：

- **C2-C1 未见改写：** 每个意图只使用前两个表达作为已知上下文，第三个表达只作目标。以 train/val 图像选择预测超参数，test 图像独立评估。
- **C2-C2 未见意图：** 留一主题轴（同时隐藏其两个相反意图）进行 4 折评估。相应目标上下文不得出现在 Anchor Pool；超参数只用该折非目标意图和 val 图像确定。报告每折与平均结果。

C2-C 的 test 图像允许预先拥有其他已知上下文的偏移（这是**同图跨上下文**场景定义），但不允许访问该图像的目标上下文视觉缓存。必须明确这一条件不同于 C1，也不是新图像与新上下文同时到来时的零样本预测。语义近邻须与词汇近邻、Mean、Zero 比较；目标文本的冻结 embedding 可计算，目标视觉 Prefill 不可用于预测。

### 8.4 C2 输出与判定

- Fig.C2-1：固定图像的上下文语义距离矩阵与 KV 偏移距离矩阵（代表性案例 + 跨图像汇总）。
- Fig.C2-2：同义、对立、不同主题组的偏移距离及幅度；匹配词汇相似度的对照图。
- Fig.C2-3：逐层语义相关性与词汇相关性，及关注对象存在/不存在的分组差异。
- Fig.C2-4：未见改写与未见意图下的偏移预测误差 / $G$，分开画图。

支持证据：在控制长度、词汇相似度及参考前缀后，同意图改写具有更接近的偏移；Semantic-NN 在 held-out 条件下优于 Lexical-NN、Mean、Zero。若仅已见意图的改写可迁移，则结论限定于改写鲁棒性，不能声称新 Agent 任意上下文可预测；若语义近邻不优于词汇近邻或均值，则不能宣称发现了可利用的语义结构。

## 9. 统计方法与预先约定的研究判断

### 9.1 主指标与不确定性

- C1 主指标：独立来源自然图像同位置 Token 的视觉 embedding 距离—偏移距离 Spearman；以及 held-out 图像的 $G$（最佳预选 NN 与 Mean 的差值）。
- C2 主指标：每图对立意图偏移距离减同义改写偏移距离（先匹配或分层控制词汇重叠）；以及未见改写、未见意图的 $G$（Semantic-NN 与 Lexical-NN/Mean 的差值）。
- 先按图像或图像对汇总 Token/Head，再按来源图像和上下文意图汇总；K/V 独立，报告每层、全层和总体分布，不使用大量 Token 数制造过小置信区间。
- 采用 1,000 次来源图像级 bootstrap（图像对统计需重采样源 ID 并重建配对/相应权重；上下文按意图或主题轴保留分组）。报告 95% CI；上下文主题轴仅 4 个时，直接列出逐轴结果，避免声称能稳定推断所有新意图。主推断条件为本次固定前缀集合，不对全部上下文做总体保证。
- 对同一图像的配对策略误差使用配对 bootstrap；可选意图标签分组置换，保持图像与改写结构。探索性逐层检验若报告 p 值，采用 BH-FDR；不依赖单一 p 值作方向决策。
- 不在 test 上挑选层、阈值、最好示例或超参数。包括零偏移层和负面结果，典型图像示例在实验前确定或按固定规则选取。

### 9.2 探索性 Go / No-go 标准

以下数值仅是预先设定的工程研究参考，不是文献标准、统计保证或预期结果。Smoke 仅用于实现验收，Full 执行后不修改阈值来制造成功。

| 情况 | 初步判断 |
|---|---|
| C1 相关性稳定为正（如中位 Spearman ≥0.3）且 NN 相比 Mean 的 $G$ 提升 ≥0.10，配对 CI 支持改善 | 支持视觉 Offset Proximity 及跨图像迁移，仍需区别于 KVCOMM/KVCMAS |
| C1 只有同源受控图像表现好 | 仅有局部视觉变化下的迁移证据，不宜泛化 |
| C2 同义偏移更近且控制词汇后仍成立，Semantic-NN 相比最强非语义基线 $G$ 提升 ≥0.10 | 支持上下文语义可用于偏移预测 |
| C2 未见改写有效、未见意图无效 | 仅有已知意图改写迁移，不足以支持动态新 Agent |
| C1/C2 中 Zero 或 Mean 已接近最佳方法 | 复杂预测可能没有必要；先分析为何公共偏移或参考缓存足够 |
| 大部分偏移低于噪声、两类对照无区分，或预测持续劣于基线 | 对该模型与实验条件缺乏规律证据；不急于设计学习算法 |

同时报告绝对 $G$ 和缓存误差；相对改善并不代表达到可用精度。即使通过上述判断，也不能证明实际生成性能或通信时延一定改善。

## 10. 可选最小功能验证（不作为 C1/C2 完成的前置条件）

若偏移预测存在正面证据，使用现有 E4 的缓存裁剪与后缀重算机制，在 12 张 test 原图上预先构造少量可标注 VQA 题（例如每图 2 道，包含对象、位置与颜色）。固定目标前缀、图像后问题及答案；对比 Full Prefill、Exact Split、源缓存直用、预测偏移修正、真实偏移修正。源/目标非视觉前置缓存应使用目标前缀独立计算；视觉结束后所有后缀必须重新计算，不能保留包含目标图像信息的后缀 KV。保留并验证 mRoPE/cache_position、attention mask。若模型版本不支持可靠缓存注入，应先修复验证流程，不能将不正确的注入结果解释为偏移失效。

报告准确率（含分母）、首 token 全词表 KL、预测开销及额外参考 Prefill 的计算成本。此项仅检查数值偏移规律是否可能有功能价值，不进行通信实验，不将合成任务视为真实 Agent 系统效果。

## 11. 工程实施计划（现有仓库增量开发）

保留已有 `results/rq1_v1/`、E0–E4 与原有配置，创建独立 RUN_ID `ctx_offset_v1`。以下为建议新增路径，不代表仓库已有文件或命令。复用现有提取、缓存校验、图像预处理与统计模块，先核查它们是否支持可变前缀。

```text
vlm-cache/
├── configs/context_offset_v1.yaml
├── scripts/
│   ├── c0_context_sanity.py
│   ├── c_collect_caches.py
│   ├── c1_cross_image.py
│   ├── c2_cross_context.py
│   ├── c_predict_offsets.py
│   └── c_report.py
├── src/vlm_cache/
│   ├── context_prompts.py
│   ├── context_offsets.py
│   └── offset_metrics.py
├── tests/test_context_offsets.py
└── results/ctx_offset_v1/
    ├── manifests/{images.csv,contexts.jsonl,splits.json}
    ├── c0/
    ├── smoke/
    ├── full/
    │   ├── metrics/
    │   ├── figures/
    │   └── report.md
    └── logs/
```

### 11.1 缓存提取伪代码

```python
# 伪代码：沿用现有 modeling/cache API，按 Transformers 4.53.3 调整
for image in images:
    vision_embedding = extract_llm_input_visual_embedding(image)
    save_embedding(image.id, vision_embedding)
    for prefix in prefixes:
        inputs = build_fixed_template(prefix, image, suffix=FIXED_SUFFIX)
        assert_equal_prefix_length_and_visual_positions(inputs)
        assert_expected_visual_grid(inputs)
        with torch.inference_mode():
            out = model(**inputs, use_cache=True, return_dict=True)
        K, V = extract_visual_kv(out.past_key_values, inputs)
        save_verified_cache(image.id, prefix.id, K, V, metadata=...)
        del out, K, V

# 分析阶段：按需从磁盘读取，不保存所有配对张量
K_delta = K_target.float() - K_reference.float()
V_delta = V_target.float() - V_reference.float()
```

缓存指纹应包含图像、完整输入 token IDs、位置坐标、有效掩码、模型 revision、模板、推理 backend、环境及提取代码 hash。断点恢复时逐项校验。Vision embedding 优先从同一次实际 Forward 的正确位置 hook 获得，并通过 C0-D 验证，而非使用不一致的二次预处理。

### 11.2 输出数据表

| 文件 | 最低必要字段 |
|---|---|
| `cache_manifest.csv` | image_id, source_id, context_id, prefix_len, visual_grid, cache_path, checksum, prefill_ms |
| `offset_norms.csv` | image_id, context_src, context_dst, K_or_V, layer, head, rms, relative_norm, valid_count, near_zero_count |
| `c1_pair_metrics.parquet` | context_src, context_dst, image_a, image_b, source_a, source_b, image_relation, visual_distance, offset_cos, offset_dist, norm_ratio, layer, split |
| `c1_token_summary.csv` | transfer_id, source_id, match_type, K_or_V, layer, distance_bin, count, offset_dist_mean |
| `c2_pair_metrics.parquet` | image_id, source_id, context_a, context_b, relation, lexical_sim, semantic_sim, offset_cos, offset_dist, layer, K_or_V |
| `prediction_metrics.csv` | experiment, split, fold, image_id, target_context, method, K_or_V, G numerator/denominator, offset_error, cache_error, coverage, fallback, anchor_count |
| `statistics.csv` | analysis_id, group, metric, mean, median, CI_low, CI_high, source_count, context_count |

所有表明确统计粒度；原始逐 Token 指标可选保留于远端，不上传巨大 KV 张量。报告自动从汇总 CSV/Parquet 生成，禁止手工抄写关键结果。记录失败样本、有效样本及剔除原因。

### 11.3 单元测试与验收

- 用人工张量验证偏移方向、对称距离、余弦、范数比及 $G$（Zero=0、真值=1、预测可能为负）；验证近零和无有效 Token 的行为。
- 验证图像前缀长度、视觉 mRoPE、空间索引和视觉 embedding 不变性；反例必须被拒绝。
- 验证 train/test 源 ID 不重叠、目标前缀不进入对应 Anchor Pool、所有预测仅在获准的输入上执行；相同意图改写与未见意图分别测试。
- 保存 Smoke 与 Full 共有样本的一致性结果；核对 1,800 个主样本是否齐全，补跑失败项时保留日志。

## 12. 执行顺序与最终报告结构

| 顺序 | 工作 | 完成标志 |
|---|---|---|
| 1 | 构造数据及等长上下文 manifest | 人工语义标签、token IDs、split 冻结 |
| 2 | C0 | 因果对照、重复性、位置验证通过 |
| 3 | Smoke 交叉提取 | 108 样本 + C0 对照完整，所有指标能正常计算 |
| 4 | Full 交叉提取 | 1,800 样本通过校验，缓存和 embedding 落盘 |
| 5 | C1-A/B、C2-A/B | 现象分析、图表、置信区间和反例 |
| 6 | C1-C、C2-C | held-out 预测与强基线对比，报告负结果 |
| 7 | 综合分析 | 分别回答两个 RQ，给出继续/调整/停止的理由 |

最终 `report.md` 应包含：实验环境与数据、C0 验收、C1 跨图像规律、C2 跨上下文规律、泛化验证、主要反例及与文献的区别、研究决策。可选功能验证独立附录，不与主结果混合。

**本阶段的核心交付不是一个新算法，而是两组可靠、可被证伪的研究结论：**（1）固定上下文转移时，视觉内容如何影响偏移的方向、幅度及迁移性；（2）固定视觉内容时，上下文语义是否提供超越词汇重叠的偏移预测能力。只有确认存在稳定且有实际意义的规律，再讨论问题三、模型设计和通信机制。

## 参考资料与实现链接

- KVCOMM, NeurIPS 2025: https://arxiv.org/abs/2510.12872 ; https://github.com/FastMAS/KVCOMM
- Visual Representations inside the Language Model, COLM 2025: https://arxiv.org/abs/2510.04819
- Kamera, arXiv: https://arxiv.org/html/2606.23581v1
- KVCMAS, arXiv: https://arxiv.org/html/2609.34060v2
- Qwen2.5-VL Transformers 文档: https://huggingface.co/docs/transformers/model_doc/qwen2_5_vl
- 当前实验仓库: https://github.com/mixkle/vlm-cache

说明：本文件为实验规划，未在 GPU 上执行；参数、样本数、阈值、脚本名称均为拟定配置，实际等长前缀及模型 API 需在 C0/Smoke 阶段验证。文献引用用于界定实验动机与已有工作边界，不是对全部后续研究的穷尽检索。
