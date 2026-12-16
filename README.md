# 双臂叠毛巾 π0.5 续训

**[打开本轮训练 SOP](SOP.md)**　·　[查看数据划分](checked_split.json)　·　[上一轮训练报告](https://huggingface.co/hw-arm-towel/pi05-encos-fold-towel-93/blob/main/training-reports/towel-fold-edited-301-50k/README.md)

本轮用 [Edited 301 完成 50,000 步后发布的 EMA 权重](https://huggingface.co/hw-arm-towel/pi05-encos-fold-towel-93/tree/9ee61a6e02da8d26c28180a619a12baca313d73f/towel-fold-edited-301-from-pi05-base-step-50000) 初始化，在 [merged_gripper10](https://huggingface.co/datasets/hw-arm-towel/merged_gripper10/tree/2f87dad2deeedd2475846247a849006fc7763f7a) 上继续全参数微调。只读该合并库。起点权重和数据都由 `fetch.py` 下载校验。

| 场景 | 入口 | 预期结果 |
| --- | --- | --- |
| 安装并验证环境 | `environment/rebuild.sh` 和 `environment/check.sh` | Python 3.11、JAX、PyTorch 和 AV1 检查通过 |
| 下载和准备 | `fetch.py` 和 `run.py prepare` | 锁定两份 HF 提交，核验轨迹、视频和两个输入批次 |
| 本轮首次启动 | `run.py train` | 加载 50K 模型与原归一化，重建 AdamW，新增步数从 0 计 |
| 本轮意外中断 | `run.py resume` | 从本阶段已保存的完整断点恢复优化器和步号 |

请按 [SOP](SOP.md) 从仓库根目录操作。`stage.py` 负责加载父模型、注入本轮数据读取和划分逻辑。直接调用 `code/scripts/train.py` 会绕过这些设置。

## 数据与训练设定

[来源清单](https://huggingface.co/datasets/hw-arm-towel/merged_gripper10/blob/2f87dad2deeedd2475846247a849006fc7763f7a/meta/merge_sources.json)包含 301 条常规演示和 290 条干预片段。夹爪仍为 0/1，勿除以 10。过滤文件记录 `post_gripper_frames=10`。由于删除了部分原始帧，文件标注的 30 Hz 不保证相邻保留帧相隔 1/30 秒。评估动作速度和开闭时序时要参考原始帧索引。

| 来源 | 轨迹数 | 帧数 | 训练 | 验证 | 测试 | 本轮暂不采样 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| final_gripper10 | 301 | 401,042 | 241 | 30 | 30 | 0 |
| interventions_gripper10 | 290 | 68,364 | 228 | 29 | 29 | 4 |
| 合计 | 591 | 469,406 | 469 | 59 | 59 | 4 |

以上划分是本包建议的实验设置。原始 HF 仓库只有一个 train 分区，原文件不动。干预片段只占所有帧的 14.6%。训练按轨迹等概率抽取，让干预片段约占 48.6% 的训练样本。零基编号 333、341、363、369 分别只有 47、46、36、2 帧，无法提供完整 50 帧目标。默认跳过这 4 条，避免大量末帧复制。

前 301 条与父模型数据很可能同源，缺少逐条原始 ID 对照。为降低重复风险，暂按原编号沿用上轮分组，常规组结果仅供辅助参考。干预片段按 seed 42 单独划分。`checked_split.json` 内的 `interventions_gripper10.validation` 有 29 条，可比较父模型与本轮不同断点。选定断点后再用独立的 29 条测试片段。训练脚本不会自动计算验证集误差或机器人成功率。

| 参数 | 本次默认值 |
| --- | --- |
| 输入 | 三路 640×480 AV1，头部、左腕、右腕。指令 `fold a towel with both arms` |
| 状态与动作 | 16 维，双臂各 7 关节加 1 夹爪。动作沿用绝对关节目标，夹爪为第 7、15 列（从 0 计） |
| 模型 | π0.5，全参数微调，BF16，同机双卡 FSDP，沿用父模型归一化 |
| 采样 | 先均匀抽训练轨迹，再抽有完整 50 帧动作的起点。全局 batch 16，4 个加载进程 |
| 优化 | AdamW，β₁ 0.9，β₂ 0.95，梯度范数上限 1，EMA 0.99 |
| 学习率 | 前 500 步预热到 5e-6，再余弦衰减至 5e-7 |
| 本阶段计划 | 默认建议追加 10,000 步，每 100 步记标量，每 2,000 步存完整断点 |

训练损失是流匹配均方误差。令归一化动作是 a，噪声是 ε，条件观测为 o，输入 xₜ=(1−t)a+tε。损失为 mean[(vθ(xₜ,t,o)−(ε−a))²]。验收时将训练 Loss 和离线回放、真机成功率分别报告。

## 版本与验证范围

- [数据清单](dataset_files.json) 和 [父模型清单](parent_files.json) 记录每个文件的大小与哈希。仅下载所需 19 个模型文件。`parent_fingerprints.json` 仅含上轮摘要和分组标记，仓库不含训练数据、权重或登录信息。
- 基于上一轮 OpenPI 源码快照 `12f0a525e4c0b348d575c9582fda665142cd988c`，沿用双卡修复和离线标量记录。依赖见 [requirements.txt](environment/requirements.txt)。LeRobot 提交 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`。依赖安装使用带预编译包的 PyAV 14.2.0。
- 交接前检查了新数据全部 Parquet、轨迹边界、376,645 个采样起点和父模型归一化。实读第 589、590 条的三路首中末图像共 18 帧。完整依赖、全视频核验、权重加载、GPU 训练和断点恢复仍须在目标机验证。
- 保留源代码的 [LICENSE](LICENSE) 和 [Gemma 许可说明](LICENSE_GEMMA.txt)。使用模型时遵守对应模型的许可条件。
