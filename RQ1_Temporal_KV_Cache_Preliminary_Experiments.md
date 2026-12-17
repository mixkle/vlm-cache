# RQ1 预实验规划：连续视觉输入的时序相似性与 KV Cache 相似性

版本：v1.0 ｜ 日期：2026-12-17 ｜ 类型：毕业设计前期可行性验证

## 1. 研究背景与实验目标

### 1.1 问题场景

在带宽受限的端边协同视觉感知系统中，视觉终端 A 持续获取图像并进行 VLM 推理，边缘节点 B 需要对同一时刻的视觉观测执行进一步理解。假设两端使用同一模型、相同的视觉前缀，且 B 已保存上一时刻的视觉 KV Cache。若连续图像对应的缓存具有可利用的时序冗余，就可能通过复用历史缓存、仅传输必要更新信息，减少重复 Prefill 与缓存传输开销。

本阶段仅在单 GPU 上独立计算每帧的真实缓存，研究这种冗余是否存在、是否具有规律、是否值得用于后续缓存复用。无需搭建两个真实 Agent 或通信网络。

```mermaid
flowchart LR
    A[历史帧 I_t-1] --> C[相同 VLM 独立 Prefill]
    B[当前帧 I_t] --> D[相同 VLM 独立 Prefill]
    C --> E[历史视觉 KV Cache]
    D --> F[当前真实视觉 KV Cache]
    A --> G[图像与局部区域相似性]
    B --> G
    E --> H[逐层逐 Token 的 K/V 比较]
    F --> H
    G --> J[相关性与可预测性分析]
    H --> J
    E --> K[缓存替换与推理验证]
    F --> K
```

### 1.2 研究问题

**RQ1：视觉输入的时序相似性如何影响 KV Cache 相似性？**

进一步拆分为：

- H1：相同场景中时间间隔较小、画面变化较小的图像，通常具有更高的视觉 KV 相似度及更低的相对误差。
- H2：视觉变化区域与缓存变化区域存在统计相关性，但由于 ViT 与 LLM 的注意力传播，不一定一一对应；K/V、浅层/深层可能具有不同规律。
- H3：部分低变化缓存能够在一定比例下直接复用，并保持对当前画面的理解能力；数值相似性本身不足以证明此点。

以上均为待检验假设，不预设实验结论，也不将“相邻帧更相似”直接等同于“差分数据更容易压缩”。

### 1.3 本阶段不做什么

- 不训练或微调 VLM；不开发正式缓存压缩算法。
- 不使用多帧原生视频输入或持续增长的对话上下文；每一帧视为一个独立图像请求。时间关系来自数据序列，而不是模型的时间位置编码。
- 不考虑跨模型、跨视角、跨位置的 KV 对齐；不做真实通信部署。
- 不以推理加速或通信节省作为已经实现的结果。E4 为缓存复用可行性验证，E5（可选）为差分编码摸底。

## 2. 实验环境与变量控制

| 项目 | 初始设置 |
|---|---|
| GPU | 1 × RTX 3090（24 GB） |
| 主模型 | `Qwen/Qwen2.5-VL-3B-Instruct` |
| 框架 | PyTorch，Hugging Face Transformers |
| 建议起始版本 | Transformers 4.53.3；Python 3.10/3.11；PyTorch 使用已兼容 CUDA 的 2.x 版本 |
| 模型精度 | BF16（如环境不支持则统一使用 FP16），不量化权重 |
| 推理模式 | `model.eval()` + `torch.inference_mode()`；batch size = 1；固定 attention backend（建议先 SDPA） |
| 图像分辨率 | 主实验 448×448（保持长宽比后 letterbox）；扩展 336×336 / 672×672 |
| 文本模板 | 固定 system prompt，图像放在 user question 之前；固定问题、角色和 generation prompt |
| 缓存提取 | 独立 `forward(use_cache=True)`；比较 Prefill 的 LLM decoder 缓存，不比较 Decode 新增缓存 |
| 数据 | 合成可控图像、固定相机真实序列；DAVIS 2017 作为补充 |
| 随机种子 | 42；合成样本、随机负样本和随机掩码保存 seed |

版本是建议的起点，不代表已在目标服务器实际测试。模型下载后锁定 revision，保存 `pip freeze`、CUDA、驱动、GPU 型号、attention backend、processor 配置与实际缓存形状。若升级版本，应先重新通过 E0。

### 2.1 KV Cache 的确切定义

对单帧图像 $I_t$，使用固定模板 $P$，独立执行完整 Prefill：

$$
C_t = \mathcal{F}_{\theta}(I_t,P), \qquad C_t=\{K_t^{(l)},V_t^{(l)}\}_{l=1}^{L}.
$$

常见单层 KV 形状为 `[B, H_kv, S, D_h]`。其中 $S$ 包含文本和图像位置。定义 $J_{img}$ 为 `input_ids == model.config.image_token_id` 对应的索引，仅提取这些位置：

$$
C_{t,img}^{(l)}=\{K_t^{(l)}[:,:,J_{img},:], V_t^{(l)}[:,:,J_{img},:]\}.
$$

注意：这指 LLM 中视觉 Token 对应的 K/V，而不是视觉编码器的输出 embedding，也不是 ViT 的 attention KV。默认比较已应用 mRoPE 的实际缓存 K 和 V。分别记录视觉前文本、视觉位置、视觉后文本，后两类不要混入主相似性统计。视觉后文本可能依赖当前图像，不应当因为文字相同就直接复用。

按当前官方 3B 配置，LLM 有 36 层、16 个 query heads、2 个 KV heads、hidden size 2048，故 head dim 为 128；视觉 patch size 14、spatial merge size 2。448×448 单图预期为 16×16 = 256 个视觉 Token。实际数量和排列必须依据 processor 输出、`image_grid_thw` 和缓存形状检查。

对于 BF16 的 256 个视觉 Token，理论缓存大小：

$$
D_{KV}=2\times L\times H_{kv}\times N_{img}\times D_h\times b
=2\times36\times2\times256\times128\times2=9\ \mathrm{MiB}.
$$

这只是视觉 K/V 张量的理论大小，不含文本缓存、元数据、序列化开销或显存峰值。

### 2.2 必须控制的混杂因素

1. 两帧输入使用完全相同的 `input_ids`（图像占位符 ID 相同）、`attention_mask`、`image_grid_thw` 与 mRoPE position IDs；像素值是主要变化因素。每帧都从空缓存开始，不能把上一帧缓存传入真实缓存提取过程。
2. 固定图像处理方式、色彩空间、模型权重与精度。保存实际 resize/padding 的图像，区域误差在同一坐标系内计算。
3. 图像网格相同才进行按位置比较；不直接比较长度不同的序列，不插值缓存。letterbox padding 区域单独统计或从主要区域相关性中排除，避免人为抬高相似性。
4. 所有距离统计先把 K/V 转为 FP32，再作差或计算范数，避免 BF16 运算吞掉细小变化。
5. 主实验固定相机；相机移动和全局光照变化单独标记。跨视角与跨位置仅作为后续研究。

## 3. 统一评价指标

令 $X$ 表示 K 或 V；$x_{a,l,j,h}$ 和 $x_{b,l,j,h}$ 表示两帧在同层、同 Token、同 KV head 的向量。所有指标 K/V 分开报告。

### 3.1 图像相似度

| 指标 | 定义与用途 |
|---|---|
| SSIM | 全图结构相似性（使用相同灰度转换和 data_range）；反映全局相似性 |
| MAE / PSNR | 像素差异；RGB 归一化到 [0,1]；完全相同图像 PSNR 为 inf，单独记录 |
| Changed area ratio | 发生变化的像素比例；如 RGB 平均绝对差大于 10/255；补充 5/255、20/255 敏感性 |
| Patch MAE | 对每个约 28×28 的合并后视觉网格计算像素 MAE；letterbox 区域排除或分层 |
| Embedding cosine（可选） | 同位置投影后视觉 embedding 的余弦相似度；需 hook 正确的视觉输出并验证 Token 顺序 |

### 3.2 KV 相似度与误差

余弦相似度：

$$
s_{l,j,h}^{X}=\frac{x_{a,l,j,h}^{\top}x_{b,l,j,h}}{\|x_{a,l,j,h}\|_2\|x_{b,l,j,h}\|_2+\epsilon}.
$$

相对 L2 误差（以当前帧为参考）：

$$
e_{l,j,h}^{X}=\frac{\|x_{b,l,j,h}-x_{a,l,j,h}\|_2}{\|x_{b,l,j,h}\|_2+\epsilon}.
$$

使用 $\epsilon=10^{-8}$，对近零范数向量单独标记，不把无定义或不稳定的 cosine 当成高相似。另记录绝对 RMSE、向量范数比；对每层计算整体 Frobenius 相对误差：

$$
E_l^X=\frac{\|X_{b,l}-X_{a,l}\|_F}{\|X_{b,l}\|_F+\epsilon}.
$$

Token 级误差可取各 head 的平均，同时保留 P90/max head 作为诊断。报告均值、中位数、P10 cosine、P90/P95 error 和分布，而不是只展示全层平均 cosine。

定义候选可复用比例（非实际安全复用率）：对每个 layer-token 单元，要求 K 与 V 的所有 head 均满足 `cosine >= τ` 且 `relative L2 <= ε_r`。分母为有效 layer-token 单元数，主阈值组合 `(τ, ε_r)=(0.99, 0.10)`，同时扫描 τ∈{0.90,0.95,0.98,0.99,0.995}、ε_r∈{0.05,0.10,0.20,0.30}。另报告必须跨所有层同时满足条件的整 Token 比例，避免高估可复用量。这些阈值仅用于探索，安全性由 E4 验证。

### 3.3 统计方法

- 计算 Spearman ρ（主指标）和 Pearson r（辅助），例如 SSIM 与平均 KV cosine、Patch MAE 与 Token 相对误差。
- 先按每帧对/每序列汇总，再报告总体；相邻帧对有重叠，不把数十万个 Token 当作独立样本。真实序列用序列级 bootstrap（1000 次）报告 95% CI；合成数据以原始背景图为重采样单元。少量序列时以效应大小和分布为主。
- 对照同图重复、同序列远帧、不同场景随机帧。若随机图像 cosine 也很高，分析组间相对误差差异，并可用独立校准集估计公共均值后做中心化 cosine 作为诊断（不是实际缓存替换指标）。
- 不仅检查相关性，还检查同一图像相似度水平下缓存差异的离散程度及异常样本。

## 4. 实验总览

| 编号 | 实验 | 核心目的 | 优先级 |
|---|---|---|---|
| E0 | 缓存提取与一致性验证 | 确认取到正确 K/V、位置对齐、实验可重复 | 必做 |
| E1 | 受控视觉变化 | 建立视觉变化程度与缓存差异之间的关系 | 必做 |
| E2 | 真实序列与时间间隔 | 判断现实场景是否存在时序冗余 | 必做 |
| E3 | 空间、层级与 K/V 分析 | 定位哪些缓存更容易复用，变化能否被预测 | 必做（复用 E1/E2 数据） |
| E4 | 部分缓存替换与下游验证 | 判断数值相似能否转化为真实复用能力 | 建议必做，简化版即可 |
| E5 | 差分表示与传输量摸底 | 判断残差是否具有压缩优势 | 可选，属于 RQ2 的预探索 |

## 5. E0：缓存提取与一致性验证

### 5.1 步骤

选取两张内容明显不同的自然图像 A、B，构造 A/A（同图重复 3 次）与 A/B 配对。在固定输入模板下分别执行 Prefill；保存每层完整缓存的形状、dtype、视觉索引、位置 ID、模型输出 logits 的少量摘要与运行时间。

建议固定图像先于问题，例如：

```text
system: You are a helpful assistant.
user: [image] Describe the main objects in this image in one sentence.
assistant:
```

以下为 Transformers 4.53.x 风格的核心提取参考代码，不是已经运行的完整脚本。输入 `image` 为预处理到 448×448 的 RGB PIL Image；不同版本的 Cache API 必须通过 E0 验证。

```python
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = 'Qwen/Qwen2.5-VL-3B-Instruct'
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation='sdpa'
).to('cuda').eval()

@torch.inference_mode()
def extract_visual_kv(image, question='Describe the main objects in this image in one sentence.'):
    messages = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': question},
        ]},
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=False,
                       return_tensors='pt').to('cuda')
    visual_idx = torch.where(inputs.input_ids[0] == model.config.image_token_id)[0]
    assert visual_idx.numel() > 0
    pos_ids, rope_delta = model.model.get_rope_index(
        input_ids=inputs.input_ids,
        image_grid_thw=inputs.image_grid_thw,
        attention_mask=inputs.attention_mask)
    out = model(**inputs, position_ids=pos_ids, use_cache=True, return_dict=True)
    cache = out.past_key_values
    layers = cache.to_legacy_cache() if hasattr(cache, 'to_legacy_cache') else cache
    visual_kv = []
    for k, v in layers:
        assert k.shape == v.shape and k.shape[-2] == inputs.input_ids.shape[1]
        visual_kv.append((
            k.index_select(-2, visual_idx).detach().cpu().contiguous(),
            v.index_select(-2, visual_idx).detach().cpu().contiguous(),
        ))
    meta = {'input_ids': inputs.input_ids.cpu(),
            'attention_mask': inputs.attention_mask.cpu(),
            'image_grid_thw': inputs.image_grid_thw.cpu(),
            'position_ids': pos_ids.cpu(), 'rope_delta': rope_delta.cpu(),
            'visual_idx': visual_idx.cpu()}
    return visual_kv, meta
```

若实际 Cache 对象不支持上面的迭代方式，编写版本适配层（旧版 `key_cache/value_cache`，新版可能使用 `layers[i].keys/values`），不要静默跳过缓存校验。提取后检查层数与实际模型 config 一致。比较帧对前 assert 上述位置与 ID 元数据一致。

### 5.2 通过条件

- 层数、KV head 数、视觉 Token 数符合实际 config 和 processor 输出；所有值有限。
- A/A 的误差接近数值噪声底（同配置下预期非常小；记录实测 P95，初始容差可设 1e-3，超过则调查 backend、随机性及位置配置）。
- A/B 的误差分布与 A/A 有明显区别；如果没有，检查是否取到了共同文本前缀而非视觉 Token。
- 单卡运行不 OOM，并记录 Prefill 峰值显存、单帧提取耗时（预热后重复；GPU 计时前后同步，分开 GPU 推理与 CPU 保存时间）。

输出：`e0_cache_metadata.json`、`e0_pair_metrics.csv`、`e0_smoke.log`。

## 6. E1：受控视觉变化对 KV Cache 的影响

### 6.1 实验目的

在相机位置、画面尺寸、文本模板均固定的前提下，单独改变局部区域、全局光照或几何位置，验证视觉变化是否会反映到 KV Cache 中。避免真实视频中多个因素同时变化导致无法解释结果。

### 6.2 数据构造

选取 12 张不同背景图（室内/室外均有；至少若干真实场景）。背景图固定，统一为 448×448，保存无损 PNG。以每张原图或明确的初始帧为 anchor，只改变一种因素：

| 组别 | 变化方式 | 参数 |
|---|---|---|
| E1-A | 局部遮挡或物体替换 | 变化区域目标占比 1%、5%、10%、20%、40% |
| E1-B | 局部物体移动 | 固定物体面积约 10%，平移 7、14、28、56、112 px |
| E1-C | 全局亮度变化 | 亮度倍率 0.8、0.9、1.1、1.2 |
| E1-D | 相机平移（模拟） | 7、14、28、56 px；固定边缘填充策略 |
| E1-E | 负对照 | 相同原图、不同背景图 |

E1-B 使用有明确边界的合成物体叠加在背景上，anchor 已含该物体；改变位置后记录原位置和新位置的变化区域并取并集。E1-A 记录实际变化像素比例而不只使用设定面积；另存 ground-truth mask。E1-D 的填充边界单独标记。所有变换记录参数与 seed。可先用 3 张图跑通，再扩大到 12 张。主实验约 12×20=240 个帧对（A/B/C/D 共18个等级，外加正负对照）。

### 6.3 执行与分析

1. 为每个 anchor 与变体独立提取真实视觉 K/V。
2. 计算 SSIM、MAE、改变面积和所有层的 K/V 指标；对同一 anchor 复用已离线保存的真实缓存，而不是在 Prefill 时复用。
3. 按变化类型、强度绘制 cosine、relative L2、候选可复用比例的曲线。对每种类型单独计算相关性，不混合成一个整体相关系数作为唯一结论。
4. 观察静态背景区域是否也有 KV 变化；尤其检查物体位置变化与几何平移的区别（E3 深入分析）。

预期输出：图像变化程度—KV 相似性散点图、不同变化类型的误差曲线、K/V 对比图。若局部小变化引发全局明显缓存变化，需要量化其程度，而不是将其当作异常删掉。

## 7. E2：真实连续视频帧的时序相关性

### 7.1 数据集与抽样

第一选择：自行录制或使用公开的固定相机视频，优先监控、室内物体移动、仓库等场景。至少 6 段不同场景序列；可以先用个人拍摄的无隐私风险片段进行 smoke test。

补充数据：DAVIS 2017（480p，带分割标注），选取 4–6 段序列，按固定/轻微相机运动与明显相机运动分组。DAVIS 并非专门的固定摄像头监控数据，不将其全部当作固定相机。根据实际下载内容建立序列清单，记录来源、帧索引、相机运动和真实时间戳（如有）。

| 参数 | 建议值 |
|---|---|
| MVP | 6 个固定相机片段，每段 40 帧（从连续时间段等间隔抽样） |
| 扩展 | 10–12 个片段，每段 40–60 帧；包含移动相机作为困难组 |
| 帧间隔 Δ | 1、2、4、8、16 个已采样帧间隔 |
| 固定采样频率 | 自录片段建议 2 FPS；DAVIS 若无可信原始时间戳，则只报告帧索引差 |
| 对照 | Δ=0 同帧；同序列远距离帧；跨序列随机帧（固定 seed） |

MVP 共 240 帧。每段 40 帧使用所有合法帧对，5 个间隔产生 169 对/段，共 1014 个同序列帧对；另为每段抽取约 20 个远帧/随机负样本（远帧与随机帧分别统计）。仅需独立 Prefill 240 次，不需要为每个帧对重复跑模型。

### 7.2 实验方法

对时间间隔 Δ 的帧对 $(I_t,I_{t+\Delta})$，比较真实缓存 $(C_t,C_{t+\Delta})$；分别统计相机类别、图像相似度区间、K/V、层级。按序列聚合，避免长视频主导结果。

应回答的问题：

- Δ 增大时，图像相似度和 KV 相似度是否同步下降？是否存在静态场景长期保持高相似的情况？
- 相同 Δ 下，低运动与高运动序列是否具有不同的误差分布？
- 图像 SSIM 相近的帧对，KV 误差是否仍然差异很大？
- 相邻帧与随机帧的误差分布有多大区分度？有多少 layer-token 单元具有候选复用潜力？

预期输出：帧间隔—相似度/误差曲线（带序列级置信区间）、相邻帧/远帧/随机帧 CDF、按场景分组的箱线图、图像相似度与缓存误差散点图。

## 8. E3：Token、层级与 K/V 差异分析

本组主要使用 E1/E2 已提取的缓存，不需要重新大规模运行模型。

### 8.1 局部视觉变化与缓存变化

在 448×448 分辨率下，将图像差异聚合到 16×16 网格；按实际 `image_grid_thw` 与 mRoPE 空间坐标核验 Token 与网格顺序。对 E1 ground-truth 变化掩码统计每格变化像素比例；可将大于 10% 的格子作为 changed 区域、等于 0 的格子作为 static 区域，其余单独统计，并测试不同阈值。真实视频可用像素变化掩码，DAVIS 分割掩码只作辅助，不能直接等同于变化区域。

对每个 layer-token 分别计算 K/V 误差并绘制热力图。分析静态/变化区域的误差分布与变化传播，绘制以变化区域为起点的网格距离—误差曲线。视觉编码器存在全局注意力，LLM 中后续 Token 还依赖先前 Token，故图像未变化的位置也可能有明显缓存变化。

### 8.2 层级与 K/V 分析

- 报告全部 36 层；可额外按 0–11、12–23、24–35 分组（0-based）。不假设浅层一定更稳定。
- 逐层计算 K/V 的相对误差、cosine、候选可复用比例；比较两个 KV head 的差异。
- 绘制 `layer × token` 热力图及 K/V 独立的层级曲线，分析是否存在少数高敏感层。

### 8.3 视觉信息是否可以预测缓存变化

如果后续发送端要避免大量计算，最好能仅凭图像或轻量视觉特征预测哪些缓存需要更新。以 Patch MAE、全图 SSIM、层号作为简单预测信号，用 E1/E2 的真实 KV 误差作为标签。

- 基线：按 Patch MAE 排序、随机选择、按 layer 固定比例、真实 KV 误差排序（oracle，需当前真实缓存，不能当低计算成本方法）。
- 对固定更新比例（10%、25%、50%）计算实际高误差单元的召回率；定义高误差为 K 或 V 任一 head 相对误差超过 0.10，并做阈值敏感性分析。
- 以完整背景图或完整视频为单位划分校准/测试集（如约 2:1，固定划分）；不能把同一序列的邻近帧随机拆到两侧。阈值和排序规则只在校准集选择；测试集仅用于最终评估。
- 输出 Spearman ρ、PR-AUC（有正负样本时）、高误差召回率与静态区域误复用率。若像素差不能预测 KV 差异，可比较视觉 embedding 差异或层级统计，但不急于训练复杂预测网络。

## 9. E4：相似缓存是否真的可复用？

### 9.1 实验设计

这是从 RQ1 到 RQ2 的桥接实验。选取 30–60 个帧对，包含静态、轻微变化及明显变化场景，且至少一半问题的正确答案在前后帧发生变化（例如物体颜色、数量、存在性、位置）。可以先用 E1 的合成物体或手工标注的自然帧构造简单可客观评分的 VQA。冻结题目与答案，不根据复用输出事后修改。合成样本用于验证机制，自然样本用于避免过度依赖人工图形。

定义当前真实视觉缓存为 $C_b$，历史缓存为 $C_a$，选择复用掩码 $M$（1 为复用）：

$$
\widetilde C_b = M\odot C_a + (1-M)\odot C_b.
$$

主要以 **layer-token 为选择单元，K/V 及所有 head 一起替换**。从简单的全层统一 Token 掩码开始，再扩展 layer-token 独立选择；两种方法分别报告。保留实际替换比例，不将 layer-token 比例误写成跨全部层的 Token 比例。

| 方法 | 缓存构造 |
|---|---|
| Full Prefill | 当前帧完全重新计算，不替换（质量基准） |
| Exact Split | 当前帧真实视觉前缀缓存 + 正确重算后缀（实现一致性基准） |
| Stale Cache | 100% 历史视觉 KV 替换（负对照） |
| Random Reuse | 固定比例随机复用，3 个掩码种子 |
| Pixel-based Reuse | 低 Patch MAE 优先复用 |
| Oracle Reuse | 按真实 KV 误差由小到大复用（参考方法，并非保证任务最优的数学上界） |

复用比例 r∈{0,0.25,0.50,0.75,0.90,1.00}；MVP 可先跑 {0,0.50,0.90,1.00}。Oracle 可用 K/V 最大 head 相对误差的较大者作为排序分数；全层统一 Token 掩码时对各层取平均或最大值并固定规则。

### 9.2 正确的缓存注入流程（关键）

**不能**先完成当前问题的完整 Prefill，再直接替换其中视觉 KV 并沿用该 Prefill 的 logits 来评估。这样视觉后的文本缓存和首 Token logits 仍然含有真实当前图像的信息，可能虚高复用效果。

正确流程：

1. 对当前帧和历史帧分别获得真实完整缓存，确定视觉 block 结束处的序列切分点 `p = last_image_token_index + 1`。前缀为 `[0,p)`，后缀从视觉结束标记开始，含问题及 assistant 提示。
2. 从当前帧的真实缓存裁剪出前缀，每层 clone 一份，只有图像位置按掩码替换为历史缓存；视觉前文本不替换。使用适配的 `DynamicCache` 构造函数或逐层 `update` 建立长度恰为 p 的独立 cache 对象，确保内部长度元数据正确。
3. 将当前请求完整输入的 `position_ids[..., p:]` 作为后缀位置；`cache_position = arange(p, S)` 表示绝对序列索引（它不等于 mRoPE position ID）。`attention_mask` 覆盖前缀和后缀完整长度 S。后缀没有图像占位符，因此不再传 `pixel_values`；只计算后缀文本并生成新的 logits。
4. 首 token 直接从重新计算的后缀 logits 得到；如需后续 decode，显式维护完整请求对应的 rope delta、位置 ID、attention mask、cache_position，或先只做 teacher-forced 选项打分，避免错误调用 `generate`。每次试验独立创建缓存，防止 in-place 更新污染对照组。
5. 验证 Exact Split 与 Full Prefill 的 logits/选项答案一致性（记录实际数值容差）；如果差异明显，先解决位置编码、cache 更新和 mask 问题，不继续评价近似复用。

注：混合真实当前缓存与历史缓存是有意构造的近似缓存，其跨层状态未必等同于一次正常前向。E4 是缓存可替换性的离线测量，不代表实现了跳过当前帧视觉编码或部分 Prefill 的实际加速算法。

### 9.3 评价指标

- VQA Accuracy：基于标注答案的正确率（选择题使用选项 token log-likelihood，确保单 Token 或对多 Token 选项采用统一规则；或固定短答案解析）。
- Changed-event Accuracy：仅在前后帧答案发生变化的子集上统计当前答案准确率，额外统计模型误答为历史答案的比例。
- Answer Agreement：与 Full Prefill 答案的一致率（不能代替真实准确率）。
- Logit divergence：首 Token 分布的 KL divergence，方向固定为 `KL(p_full || p_reuse)`，FP32 log-softmax；另记录选项概率变化。
- Accuracy Drop：`Acc_full - Acc_reuse`，用百分点（pp）表示；报告配对结果、样本数与置信区间。

若原始 VLM 对任务本身准确率很低（建议低于 80% 时重新审查任务难度与标注），不能用高答案一致率宣称复用有效。可以报告 Full Prefill 正确子集上的保持率，但整体准确率仍需报告。

输出：复用比例—准确率曲线，复用比例—KL 曲线，变化事件子集准确率表，以及失败案例（历史帧、当前帧、真实答案、原始答案、复用答案、误差热图）。

## 10. E5（可选）：残差是否具备通信价值？

仅在 E1–E4 显示一定潜力后进行。对于已在 B 保存的历史缓存，计算残差 $\Delta C=C_b-C_a$。分析归一化残差分布、接近零的比例、奇异值谱（可选，明确矩阵 reshape），并比较实际编码字节数与重构误差。

- 基线 1：完整 BF16 KV；基线 2：直接 KV INT8/INT4 量化（统一按层或分组）；基线 3：残差 INT8/INT4 量化（相同分组大小和量化方式）。
- 可选：在固定误差或固定准确率预算下使用稀疏更新，必须包含索引、bitmask、量化 scale、缓存 ID 等必要元数据。INT4 必须真实打包才能以 4 bit 计费。
- 残差在 FP32 中计算；重构时按双方约定 dtype 恢复。当前真实缓存仅用于发送端离线生成残差；不宣称减少发送端计算。
- 记录实际编码/解码时间、重构相对误差、E4 的准确率和 payload 字节数；并比较原始 JPEG/真实视频编码流字节数作为通信参考。若对比 H.264，计入关键帧及历史解码状态，并按每帧平均摊销，不将原始 RGB 数组大小作为唯一基线。
- 单步实验默认 B 持有精确的上一帧缓存；如使用连续有损更新，A 应基于 B 的已重构状态计算残差，额外检查误差累积与定期刷新（可留给 RQ2）。

**关键判断：** 相似度高或残差幅值小不代表字节数自然变小。相同形状的 BF16 残差与 BF16 原始 KV 大小完全一样；只有实际编码后在相同误差/任务准确率条件下更省字节，才有差分通信依据。

## 11. 工程组织与结果保存

建议建立独立仓库 `vlm-temporal-kv-study`。以下为规划结构，尚未创建这些脚本。

```text
vlm-temporal-kv-study/
├── README.md
├── requirements.txt
├── configs/
│   └── rq1_qwen25vl3b.yaml
├── data/
│   ├── raw/
│   ├── synthetic/
│   ├── frames/
│   └── manifests/            # frame_id, sequence_id, timestamp, split, transform, mask
├── src/
│   ├── modeling.py          # model & processor, cache version adapter
│   ├── cache.py             # extraction, clone, crop, replacement
│   ├── image_metrics.py
│   ├── kv_metrics.py
│   ├── dataset.py
│   └── stats.py
├── scripts/
│   ├── e0_smoke.py
│   ├── prepare_e1.py
│   ├── prepare_e2.py
│   ├── extract_cache.py
│   ├── e1_controlled.py
│   ├── e2_temporal.py
│   ├── e3_token_layer.py
│   ├── e4_cache_reuse.py
│   └── e5_delta_probe.py
└── runs/
    └── rq1_v1/
        ├── config.yaml
        ├── environment.json
        ├── cache/           # 按 frame_id 保存，不重复保存帧对缓存
        ├── metrics/
        ├── figures/
        └── report.md
```

结果表建议：

| 文件 | 主要字段 |
|---|---|
| `frames.csv` | frame_id, sequence_id, source, frame_index, timestamp, transform, split, image_grid_thw, n_img_tokens |
| `pairs.csv` | pair_id, frame_a, frame_b, delta_frames, delta_seconds, camera_motion, condition, ssim, mae, changed_ratio |
| `kv_layer_metrics.csv` | pair_id, layer, kv_type, cosine_mean, cosine_p10, rel_l2_mean, rel_l2_p95, frobenius_rel_error |
| `kv_token_metrics.parquet` | pair_id, layer, token_idx, row, col, kv_type, head, cosine, relative_l2, patch_mae, changed_fraction |
| `reuse_metrics.csv` | pair_id, question_id, method, ratio_target, ratio_actual, seed, gt_answer, full_answer, reuse_answer, correct, kl, changed_event |
| `encoding_metrics.csv` | pair_id, codec, bitwidth, payload_bytes, metadata_bytes, encode_ms, decode_ms, reconstruction_error |

显存/磁盘策略：每个图像 Prefill 完立即将视觉缓存转到 CPU，释放 GPU 上完整 cache 与 logits；只保留所需 GPU 张量。按 9 MiB/帧估算，240 帧约 2.1 GiB 原始视觉缓存，500 帧约 4.4 GiB（不含文件额外开销）。逐对/逐层加载并 FP32 计算，避免一次性堆叠所有帧。必要时仅保存 layer 级汇总与抽样 Token 级数据；详细数据使用 Parquet 等列式格式，确保分位数统计可复现。

## 12. 最终应得到哪些图表？

| 图号 | 图表 | 主要来源 |
|---|---|---|
| Fig.1 | 图像变化程度 vs. K/V cosine、relative L2 散点及趋势 | E1 |
| Fig.2 | 不同帧间隔下的 K/V 相似度和误差 | E2 |
| Fig.3 | 相邻帧、远帧、随机帧误差 CDF | E2 |
| Fig.4 | 原始帧对、图像变化 mask、浅/中/深层 K/V 误差热图 | E3 |
| Fig.5 | 逐层 K/V 误差及候选复用比例 | E3 |
| Fig.6 | 复用比例 vs. 高误差 Token 召回率 / 预测性能 | E3 |
| Fig.7 | 复用比例 vs. 整体 VQA 与变化事件准确率 | E4 |
| Fig.8（可选） | 编码字节数 vs. 重构误差 / 准确率 | E5 |

Fig.1–5 用于回答缓存冗余是否存在及其结构，Fig.6–7 用于判断该冗余是否可利用，Fig.8 才开始接触实际通信收益。所有实验图应标注模型、分辨率、样本数及误差聚合方式。

## 13. 决策标准：是否值得继续做毕业设计？

以下为预实验工程性参考阈值，不是已有论文的结论，也不是证明创新性的硬性统计标准。应在运行测试集前冻结，并报告阈值敏感性。

| 观察结果 | 建议决策 |
|---|---|
| 相邻帧相比随机帧有稳定、明显的相对误差下降；真实序列中大量 layer-token 存在低误差 | 继续研究时序缓存冗余 |
| 多数固定相机序列的中位候选复用比例达到约 50%（cos≥0.99、相对误差≤0.10） | 值得进行 E4；仅是数值筛选，不是复用成功 |
| 在 50% 实际替换比例下，测试集整体准确率下降约不超过 5 pp，变化事件子集下降约不超过 10 pp，并且未出现明显历史答案偏置 | 具备继续 RQ2 的初步依据；需扩大样本量验证置信区间 |
| Oracle 可复用，但像素规则效果差 | 冗余存在，重点转向缓存变化预测或层级自适应更新 |
| cosine 高但相对误差大，或替换后新事件识别明显退化 | 不宜直接复用；考虑保护关键 Token、残差重构或转向其他场景 |
| 视觉残差编码在相同准确率下显著优于直接 KV 编码 | 支持进一步研究差分缓存通信 |
| 完整/残差 KV 通信量仍远大于 JPEG/H.264 且不能抵消计算开销 | 不宜宣称网络收益；分析计算受限端的 break-even 条件或调整应用场景 |

补充：5 pp/10 pp 是 MVP 决策阈值，30–60 题的统计不确定性较高，不能证明非劣效；如果结果接近边界，扩大独立场景与题目后再下结论。即使局部或整体复用失败，E1–E3 的负结果仍能帮助定位失败原因。若 Oracle 和残差重构都无优势，应及时考虑同图跨任务复用等其他方向。

## 14. 执行顺序与工作量

| 阶段 | 建议安排 | 验收产物 |
|---|---|---|
| M0 | 第 1–2 天：环境、下载模型、E0 | 缓存提取与一致性检查通过 |
| M1 | 第 3–4 天：3 张图 smoke test，扩展 E1 | 受控变化结果与首批热图 |
| M2 | 第 5–7 天：E2 真实序列 | 时间间隔分析、真实/随机对照 |
| M3 | 第 8–9 天：E3 | 层级/局部规律与预测效果 |
| M4 | 第 10–12 天：E4 简化验证 | 复用比例—质量曲线、失败案例 |
| M5 | 可选：E5 | 实际编码字节数与准确率对比 |

这是供研究者安排工作的估计，并非已测得的运行时间。建议先只实现 `e0_smoke.py` 和 `kv_metrics.py`，确认提取路径后再逐步扩展。M0–M3 已能回答主要 RQ1；M4 决定是否真正进入缓存复用研究；不必等 E5 才进行研究方向评估。

## 15. 参考资料

1. Qwen2.5-VL-3B-Instruct 模型主页：https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
2. 官方模型配置（层数、KV heads、视觉网格参数）：https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/config.json
3. Transformers v4.53.3 Qwen2.5-VL 源码（mRoPE、cache position、forward）：https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
4. Hugging Face KV Cache 说明：https://huggingface.co/docs/transformers/v4.53.1/en/kv_cache
5. VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching, NeurIPS 2025. 已有工作采用跨帧静态视觉 Token 的自适应缓存复用，提供本预实验的相关研究依据，但不能证明 Qwen2.5-VL 的缓存规律相同。 https://proceedings.neurips.cc/paper_files/paper/2025/hash/f062da1973ac9ac61fc6d44dd7fa309f-Abstract-Conference.html
6. DAVIS 2017 数据集与标注：https://davischallenge.org/davis2017/code.html

---

**当前阶段的最终目标：** 不追求证明所有视觉 KV Cache 都能复用，而是获得可靠证据，回答哪些场景、哪些视觉区域、哪些层的历史缓存可以复用，以及复用对新视觉信息理解的影响。只有这些现象足够明确，才进入 RQ2 的增量更新、差分压缩与通信计算权衡设计。
