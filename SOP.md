# 叠毛巾 π0.5 续训 SOP

**目标**　从 [Edited 301 · 50K 的 EMA 参数](https://huggingface.co/hw-arm-towel/pi05-encos-fold-towel-93/tree/9ee61a6e02da8d26c28180a619a12baca313d73f/towel-fold-edited-301-from-pi05-base-step-50000) 出发，仅使用 [merged_gripper10 · 591 条](https://huggingface.co/datasets/hw-arm-towel/merged_gripper10/tree/2f87dad2deeedd2475846247a849006fc7763f7a) 继续全参数微调。建议先追加 10,000 步，保留五个断点和真实训练曲线。

**首次运行用 `train`。** 上次导出的模型包含 EMA 权重、归一化参数，未发布优化器。本轮重建 AdamW，新增步数从 0 开始。`resume` 只用于本轮训练中断后。全程使用仓库根目录的 `run.py`，不要单独执行 `code/scripts/train.py`。

## 1　准备目录和代码

建议同机 2 张 80 GB GPU，例如 H800、H100、A100 或 A800，主机内存 128 GB 以上，Linux x86_64，Python 3.11 带 venv、ensurepip，安装 Git 和 tar。以下以可写的独立数据盘 `/data` 为例。建议预留 500 GB。数据约 12.22 GB，权重约 12.44 GB，另需环境、缓存与训练断点。训练启动前脚本要求至少 300 GiB 可用。

代码仓库、训练数据和初始模型均可免登录下载。推荐用下方命令克隆代码。也可以[下载代码 ZIP](https://github.com/robygx/pi05-towel-training/archive/refs/heads/main.zip)，解压后将目录名从 `pi05-towel-training-main` 改为 `pi05-towel-training`，放到 `/data` 下并跳过 git clone。两种方式都应能找到 `/data/pi05-towel-training/run.py`。数据和模型由第 3 节的脚本自动下载。

```bash
cd /data
git clone https://github.com/robygx/pi05-towel-training.git pi05-towel-training
```

后续命令在同一个 Bash 终端依次执行。每个步骤成功后再继续。远程长任务建议先进入 tmux。每次重新登录，先恢复下面的工作目录和变量，已有环境直接激活。

```bash
umask 077
export CODE=/data/pi05-towel-training
export ROOT=/data/gripper10_job
export JOB=stage2
export GPUS=0,1
cd "$CODE"
mkdir -p "$ROOT"
df -h "$ROOT"
python3.11 run.py verify
```

看到 `PACKAGE_OK` 后继续。`ROOT` 须位于仓库外。代码目录只放代码和独立环境。`GPUS` 填本机分给自己的实际编号，示例为 0 和 1。

## 2　建立环境

首次创建环境执行第一条。若已有本套环境，跳过重建。

```bash
bash environment/rebuild.sh
source "$CODE/.venv/bin/activate"
bash environment/check.sh
python -B test_split.py
```

应看到 `Import check passed`，并且单元测试显示 `OK`。环境脚本固定 LeRobot、JAX 0.5.3、Torch 2.7.1 CUDA 12.6 和 PyAV 14.2.0 等依赖。需能访问 GitHub 与 Python 包源。已有其他兼容环境可先设置 `TOWEL_VENV`，激活相应目录后运行检查。不要覆盖共享环境。

## 3　拉取固定版本并检查输入

先看本机是否有同版本缓存。可将可复用资产按 `$ROOT/dataset/`、`$ROOT/parent/params/`、`$ROOT/parent/assets/encos_edited301_train/` 和 `$ROOT/cache/big_vision/` 的结构放好。脚本按清单复核，缺什么下载什么。Hugging Face 资产当前可匿名下载，分词器来自 Google Storage。无需传递账号或令牌。

```bash
python fetch.py --root "$ROOT" --inspect
python fetch.py --root "$ROOT"
python run.py prepare --root "$ROOT"
```

| 检查点 | 应看到的结果 |
| --- | --- |
| `METADATA_OK` | `merged_gripper10`，提交 `2f87dad2…`，591 条、469,406 帧，LeRobot v3.0 |
| `ASSETS_OK` | 数据与父模型均校验完成，父模型提交 `9ee61a6e…`，目录 `towel-fold-edited-301-from-pi05-base-step-50000` |
| `DATA_OK` | 训练 469、验证 59、测试 59。另 4 条短于 50 帧，编号 333、341、363、369，保留原文件并跳过采样 |
| `INPUT_READY` 两次和 `PREPARE_OK` | 三路视频抽帧通过，两个输入批次的动作形状均为 `(16, 50, 32)`，16 维实际动作已按模型要求补维 |

夹爪字段已经是 0/1。`gripper10` 指过滤时保留夹爪动作后的 10 帧，**不要将数值除以 10**。沿用原 50K 的 `norm_stats.json`。无需再下载或混入之前的 301、1123、93 数据集。详细划分见 [README](README.md) 与 [checked_split.json](checked_split.json)。

## 4　开始本轮微调

先用 `nvidia-smi` 核对卡号、显存和已有进程。仅在获得使用权且空闲的卡上操作。确认检查通过后再执行最后一行。

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES="$GPUS" bash environment/check.sh --gpu
python run.py train --root "$ROOT" --job "$JOB" --gpus "$GPUS" --steps 10000
```

默认全局 batch 16，预测 50 帧，EMA 0.99，学习率预热 500 步至 5e-6 后衰减到 5e-7。首次启动时可调整 `--steps`，要求至少 1,000 且为 500 的整数倍，按总步数的五分之一保存。单卡可设置 `GPUS=0`，需实测显存是否足够。双卡会额外检查通信和分片计算。

## 5　确认确实在训练

另开终端。若变更过目录或任务名，请同步修改下方变量。

```bash
export ROOT=/data/gripper10_job
export JOB=stage2
RUN="$ROOT/$JOB"
ls -lt "$RUN/evidence/"
tail -n 15 "$RUN"/evidence/*/train.log
```

- 首次启动先看 `SOURCE`，应有父模型 `9ee61a6e…`、数据 `2f87dad2…` 和 `resume False`。`RESTORED_OPTIMIZER_STEP=0 target=10000` 表示本轮从新优化器开始。首次 JAX 编译可能耗时。
- 确认有 `Step 0` 和 `Step 100`，loss、grad_norm、param_norm 是有限值，之后步号持续增加。只看到权重加载或显存占用，尚不能确认已经更新。
- 标量每 100 步记录一次，约每 5 分钟及训练退出时导出到分段证据目录。W&B 仅记离线标量，不自动上传权重。
- 默认断点目录名为 `1999`、`3999`、`5999`、`7999`、`9999`，分别对应新增 2k、4k、6k、8k、10k 次更新。

## 6　中断后恢复

只有确认旧进程已退出才进行恢复。若重新登录，先执行第 1 节设置变量的代码块，激活 `source "$CODE/.venv/bin/activate"`。使用相同的代码版本、工作目录、任务名和 GPU 数量。

| 情况 | 操作 |
| --- | --- |
| 下载超时 | 保留目录，重跑 `python fetch.py --root "$ROOT"`。完整性离线复查可加 `--check` |
| 输入检查失败 | 查首个异常及 `validation.json`（如已生成），修复后重跑 `prepare`。未见 `PREPARE_OK` 不启动训练 |
| 已启动但首个完整断点前失败 | 保留日志，设 `export JOB=stage2_retry`，重跑第 4 节的 `train`。后续查看和恢复均使用新任务名 |
| 已有本轮完整断点 | 执行下方 `resume`，程序沿用原训练目标和优化器状态 |
| GPU 忙或通信检查失败 | 核对设备分配和首个报错，保留日志，不结束其他人的作业 |

```bash
python run.py resume --root "$ROOT" --job "$JOB" --gpus "$GPUS"
```

如果恢复的是 `1999`，应看到 `RESTORED_OPTIMIZER_STEP=2000`。恢复后数据读取顺序可能与不中断时存在差异。

## 7　完训验收与交回文件

训练终端须看到 `STAGE2_COMPLETED`。默认目标为新增 10,000 次更新，最后一个常规标量标签是 9900。请用完成记录和已提交的断点确认最终步数。

```bash
RUN="$ROOT/$JOB"
cat "$RUN/completion.json"
ls -lh "$RUN"/evidence/*/
python - "$RUN" <<'PY'
import json, pathlib, sys
run = pathlib.Path(sys.argv[1])
done = json.loads((run / "completion.json").read_text())
cfg = json.loads((run / "recipe.json").read_text())
ck = pathlib.Path(done["checkpoint"])
assert done["updates"] == cfg["steps"] == int(ck.name) + 1
assert done["parent"] == cfg["parent_revision"] and done["dataset"] == cfg["dataset_revision"]
assert json.loads((ck / "_CHECKPOINT_METADATA").read_text())["commit_timestamp_nsecs"] > 0
for rel in ("params/_METADATA", "train_state/_METADATA", "assets/encos_edited301_train/norm_stats.json"):
    assert (ck / rel).is_file(), rel
print("CHECKPOINT_OK", done["updates"], ck)
PY
```

**交回验收材料**　保留 `$ROOT` 下的 `dataset_lock.json`、`split.json`、`overlap.json`、`validation.json`，以及 `$RUN` 下的 `recipe.json`、`completion.json` 和各段 `evidence/`。每段检查 `train.log`、`scalars.csv`、`summary.json`、`training.svg` 和可用时的 `training.png`。训练过程展示使用实际曲线，中断前后各段都保留。

**保留模型**　默认输出在 `$RUN/checkpoints/pi05_encos_gripper10/edited301_50k_to_merged_gripper10/`。推理须配套保存同一断点的 `params/` 与 `assets/`。后续恢复还需要 `train_state/`、原配置、W&B 运行 ID 与完整工作目录。将模型及数据留在训练存储，不提交到代码仓库。
