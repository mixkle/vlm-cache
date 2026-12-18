# 连续视觉输入的 KV Cache 预实验

在本地维护代码，通过 SSH 在一张空闲 RTX 3090 上执行 E0 和 E1。模型为 Qwen2.5-VL-3B-Instruct。每张图片从空缓存独立 Prefill，全程无训练。实验设计见 [指导文档](RQ1_Temporal_KV_Cache_Preliminary_Experiments.md)。

## 查看本次实验

- [C1 跨图像与 C2 跨上下文偏移实验报告](results/ctx_offset_v1/full/report.md) · [C0 因果对照](results/ctx_offset_v1/c0/report.md) · [Smoke 验收](results/ctx_offset_v1/smoke/report.md) · [统计表](results/ctx_offset_v1/full/metrics/statistics.csv)
- [E0 缓存一致性检查](results/rq1_v1/e0/e0_report.md)
- [3 张背景的小规模验证](results/rq1_v1/smoke/report.md)
- [12 张背景的受控实验](results/rq1_v1/full/report.md)
- [实验配置](configs/rq1_qwen25vl3b.yaml) 和 [图片来源、许可与校验值](configs/coco.json)

## 运行

在项目根目录下使用 Bash。需要本地可通过 SSH 连接服务器，双方均有 rsync，服务器安装 uv、curl、flock 和 NVIDIA 驱动。首次连接请通过可信方式核对主机密钥。脚本使用系统 SSH 认证及连接复用，不保存密码。请在本地设置环境变量，或在项目根目录创建仅供自己使用的 `.env.local` 文件。将下面的主机和目录换成实际值。远端 Python 默认使用 3.11.16，也可用 `VLM_PYTHON` 指定远端解释器的绝对路径。

```bash
export VLM_HOST=user@gpu.example.org
export VLM_ROOT=/path/to/vlm-cache
```

仓库收录了实验报告、图表、汇总数据及运行日志。公开记录已隐去机器标识与绝对路径，依赖列表中的本地 wheel 路径已改为对应的版本号。

每组实验使用独立的 RUN_ID。默认值为 rq1_v1，重复使用同一 ID 将更新该组的报告和统计。要保留本次结果并重做实验，先选择新 ID，再运行以下命令。

```bash
export RUN_ID=rq1_v2
bash ops/run_pipeline.sh all
```

分阶段运行时，在同一终端按顺序执行。每步自动上传代码、保留日志并拉回轻量产物。任一步失败会中止后续步骤。GPU 任务打印所有卡状态，检查空闲显存至少 20480 MiB、利用率至多 5% 且无计算进程。启动前加本项目文件锁并复查。全忙时退出码为 75，不轮询。项目锁无法阻止其他用户同时启动作业。

```bash
bash ops/run_pipeline.sh setup
bash ops/run_pipeline.sh e0
bash ops/run_pipeline.sh e1-smoke
bash ops/run_pipeline.sh e1-full
```

- `bash ops/run_pipeline.sh gpu` 仅查看卡状态和可用性。
- `bash ops/run_pipeline.sh test` 运行服务器 CPU 测试。
- `bash ops/run_pipeline.sh verify` 从逐 head 明细独立复算所有帧对的候选比例和平均误差，检查两阶段的共有样本。
- `bash ops/run_pipeline.sh report` 从现有统计和 Parquet 重新绘图并生成报告，优先选择 full。
- `bash ops/pull_results.sh` 只回传结果。完整缓存和逐 Token Parquet 留在远端。
- 在已具备依赖的本地环境用 `PYTHONPATH=src python3 -m pytest -q` 测试，核心用例可单独运行 `tests/test_core.py`。

## 复现和断点恢复

远端使用项目内 .venv、Python 3.11.16、PyTorch 2.5.1+cu121 与 Transformers 4.53.3。依赖见 [requirements.txt](requirements.txt)。下载脚本固定 [ModelScope 模型](https://www.modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct) revision 与各文件 SHA256，按清单从 COCO 的 S3 存储桶下载 12 张 [COCO val2017](https://cocodataset.org/#download) 图像。原图和合成图使用时请遵循各图的许可条款。

每个样本使用独立 frame_id。缓存的文件摘要、输入 PNG 摘要、配置、环境和提取代码指纹均参与校验。中断后用相同 RUN_ID 重跑相应阶段，校验有效的帧无需重新推理。E0 始终重新推理。修改提取条件后从 E0 重新开始。小规模与完整实验共用相同图像的缓存，跨场景配对会随背景集合重新生成。

远程 `runs/<RUN_ID>/cache` 下保存每帧的 safetensors 和位置元数据。K/V 各一个张量，轴顺序为层、KV head、视觉位置、head 内维度。图像掩码和渲染后的输入在 `data/synthetic/<RUN_ID>`。E0 独立保存六份缓存，预热两次，测量五次 A 并比较其中前三次，另测一次 B。通过条件为 K/V 同图 P95 均不超过 0.001，跨图中位数同时高于 0.001 和对应同图 P95 的十倍。

## 读表

每组结果目录下有 manifests、metrics、figures 和 report.md。用 pair_id 关联图像、缓存和区域统计。

| 文件 | 口径 |
|---|---|
| image_metrics.csv | 有效画面交集的 SSIM、MAE、PSNR、三档变化面积及几何掩码覆盖率 |
| kv_pair_metrics.csv | valid 仅含完整有效网格，all 包括填充。各帧对 K/V 独立，联合候选比例在两行中相同 |
| kv_layer_metrics.csv | 逐层有效网格的分位数、相对误差与候选比例 |
| kv_token_metrics.parquet | 每帧对 36 × 2 × 256 × 2 条记录，保留原始 head 级指标和空间索引 |
| region_metrics.csv | 静态、混合、变化格及平移边界统计。边界分组与前三类可重叠 |
| reuse_threshold_scan.csv | 每对图像 20 种阈值组合，K/V 所有 head 共同通过 |
| bootstrap_summary.csv | 先按背景汇总，1000 次按背景重采样的均值和 95% 区间 |
| correlation_summary.csv | 各背景内按强度点求相关，再等权汇总。常数序列无相关系数 |

相对 L2 以当前帧为分母，范数比为历史帧除以当前帧。计算前转 FP32，近零范数会排除在可复用候选之外。E1 的固定色块和整数平移属于受控变化，不能推导真实视频冗余、问答准确率、加速比或通信节省。

## E2–E4 时序、预测和替换实验

[查看 E2–E4 综合结果与选题建议](results/rq1_v1/temporal_summary.md)

在完成同一 RUN_ID 的 E0 与完整 E1 后，运行以下命令。复用现有结果时保持 RUN_ID=rq1_v1，勿重新执行 setup 来更换依赖版本。

```bash
bash ops/run_pipeline.sh e2
bash ops/run_pipeline.sh e3
bash ops/run_pipeline.sh e4
bash ops/run_pipeline.sh verify-temporal
```

也可用 `bash ops/run_pipeline.sh temporal` 顺序执行以上四步。E2 的帧缓存支持断点续跑，`e2-analyze` 可从现有缓存仅重算统计。E3 只读 E1、E2 的 Parquet 明细。E4 在模型和 E0 指纹相同、E1 背景就绪时可独立运行，每个 GPU 作业都会重新检查空闲状态。使用 [实验协议](configs/temporal.yaml) 和 [CDnet 归档校验值](configs/cdnet.json) 复现本次参数。

- [E2 真实序列](results/rq1_v1/e2/report.md) 使用 [CDnet 2014](https://changedetection.net/dataset2014) baseline 和 shadow 中 6 个不同机位。各段从 temporalROI 中部取连续 40 帧，Δ 为原始帧差。没有使用分割标注来筛选画面或代替变化掩码。数据集引用为 Wang 等，CDnet 2014: An Expanded Change Detection Benchmark Dataset，CVPR Workshops 2014。
- [E3 更新预测](results/rq1_v1/e3/report.md) 为 12 张背景和 6 段序列分别固定 2:1 的校准/测试划分，独立报告合成与真实数据。测试集只评估预设策略。更新预算越低，复用比例越高。预测指标统计以无填充的有效网格为准。
- [E4 离线替换](results/rq1_v1/e4/report.md) 对 48 道冻结的合成问答比较完整推理、精确切分、历史缓存、随机、像素和真实误差排序。问题使用单 Token 的 A/B 选项。所有近似方案均重算视觉结束标记之后的文本，且包括结束标记本身。实际替换分母包含填充位置，和 E3 有效单元口径不同。
- [复核日志](results/rq1_v1/logs/verify-temporal.log) 保存独立读回明细后的检查结果。测试命令会核对配对、联合阈值、数据集隔离、固定预算下的召回上限、问答标签与概率、端点以及报告链接。

新实验的完整输出位于远端 `runs/<RUN_ID>/e2`、`e3`、`e4`。实验归档和问答输入图像保存在远端 data 子目录。同步回本地的结果包括报告、PDF、PNG、清单、日志和 CSV，逐 head 明细及模型缓存不回传。仅做本地结果查看时无需安装 GPU 依赖。

## 上下文诱导的视觉 KV 偏移实验

[正式实验](results/ctx_offset_v1/full/report.md) 包含 72 张图像与 25 条前缀的 1,800 次独立预填充，另用 12 张测试原图检查中性参考的影响。视觉距离与偏移距离高度相关，但视觉近邻预测未优于均值。语义近邻在未见主题上的平均增益为 K 0.0267、V 0.0185，均未达到预设的 0.10。上述结果仅衡量缓存重构，未检验问答质量或端到端加速。

[冻结清单](results/ctx_offset_v1/manifests/frozen_manifest.json) 中的 `approval.labels` 是实际分析使用的人工复核标签，`images.csv` 保留 COCO 初始标签。[验收记录](results/ctx_offset_v1/full/verification.json) 列出服务器端检查的文件，其中完整配对表和逐来源明细保留在服务器。可用[逐样本预测表](results/ctx_offset_v1/full/metrics/prediction_metrics.csv) 的 `error_sq` 和 `truth_sq` 复算各方法的 G。

本轮使用独立运行目录 `ctx_offset_v1`，详细假设见 [实验指导文档](Context_Induced_Visual_KV_Offset_Preliminary_Plan.md)。需要已安装的项目环境、固定版本的 Qwen2.5-VL-3B-Instruct 和可用的 SSH 配置。以下命令在项目根目录执行，自动部署并拉回结果。

1. 运行 `bash ops/run_pipeline.sh ctx-prepare`。脚本下载 COCO 2017 实例标注和入选图像，生成 72 张输入，验证 26 条指令，下载和校验冻结的 MiniLM 句向量模型。准备阶段使用 CPU。
2. 用浏览器打开 `results/ctx_offset_v1/review/review.html`。逐张确认分层和内容，核对同义与对立指令。可以修改人物和交通工具标签。导出 `approved.json` 并放入同目录。需要调整文字或分层时先修订配置并重新准备，旧的复核文件会因清单变更失效。
3. 运行 `bash ops/run_pipeline.sh ctx-freeze` 验证复核文件、图片和实验清单，冻结后禁止覆盖。复核前不得执行实际推理。
4. 运行 `bash ops/run_pipeline.sh ctx-all`。依次执行 C0、Smoke、Full、C1、C2、报告及验收。每个推理阶段选一张空闲 GPU，若无可用卡则打印状态并以 75 退出。可用 `ctx-c0`、`ctx-smoke`、`ctx-full`、`ctx-c1`、`ctx-c2`、`ctx-report` 和 `ctx-verify` 单独执行。重跑采集会重新核对指纹与校验和，仅重建缺失、损坏或不匹配的缓存。
5. 本地查看 `results/ctx_offset_v1/full/report.md`。单独拉回可运行 `RUN_ID=ctx_offset_v1 bash ops/pull_results.sh`。缓存、嵌入、Parquet 配对表、逐图逐头幅度及逐来源 Token 明细保留在服务器。图像来源、许可和 SHA256 记录在 manifests 下。

Smoke 仅从训练来源中取样，内部临时按 4/2/2 划分。两张测试原图只有一个独立图像对，Spearman 记为 NA。只有两个主题轴时无法进行留一主题的嵌套调参，流程测试使用固定 k=1 和 τ=0.05。Full 首先比较有效视觉位置，另存全位置结果。A2 和 A3 分组由训练原图的视觉相似度三分位数确定，A4 采用下一主题同版本作为对照。C2 按主题和词汇重叠度分层。图像内容标签仅用于原图。未见改写与留一主题的预测分开报告。

测试可执行 `PYTHONPATH=src MPLBACKEND=Agg python -m pytest -q`。合成测试在临时目录内验证两种实验规模的控制逻辑和报告路径，不写入真实结果目录。

### 后台等待 GPU

完成复核与冻结后，在本地项目根目录运行 `bash ops/ctx_watch.sh start`，服务器会使用已经部署的代码。用 `bash ops/ctx_watch.sh status` 查看会话、最近一次选卡快照和进度日志。启动前需要已部署的项目以及本地与服务器两端的 tmux。

远程会话 `vlm-ctx-offset-v1` 每 5 秒检查所有 GPU。只选无计算进程、空闲显存至少 20480 MiB、利用率至多 5% 的卡，在获取设备锁后再次核实。C0、Smoke、Full 分别选卡，进入 CPU 分析时释放设备。实验出错或验收未通过时终止，退出码记录在 `runs/ctx_offset_v1/logs/ctx-watch.log`。直接运行 `ctx-all` 时仍会在无卡时立即返回 75。

远程任务独立于本地终端，在服务器重启后需要重新启动。自动回传由本地 tmux 会话 `vlm-ctx-offset-v1-pull` 执行，需要本地 WSL 保持运行并能通过 SSH 访问服务器。若本地会话中断，重新连接后执行 `bash ops/ctx_watch.sh follow` 即可恢复回传，无需重启服务器实验。
