# 连续视觉输入的 KV Cache 预实验

在本地维护代码，通过 SSH 在一张空闲 RTX 3090 上执行 E0 和 E1。模型为 Qwen2.5-VL-3B-Instruct。每张图片从空缓存独立 Prefill，全程无训练。实验设计见 [指导文档](RQ1_Temporal_KV_Cache_Preliminary_Experiments.md)。

## 查看本次实验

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
