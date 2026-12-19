# 题目五 · GSM8K 上的 DPO 与 GRPO 比较

从 Qwen2.5-0.5B Base 训练一次 SFT 并合并 LoRA。DPO 和 GRPO 共享该模型、对齐题池和[答案验证器](src/common.py)。比较三种方法的通过率、格式有效率、pass@1、pass@4 和 GPU 成本。[执行计划](执行计划.md) 记录研究设计，运行参数以 [configs/main.json](configs/main.json) 为准。

## 1. 环境

本机为 Ubuntu 20.04、Python 3.12、4 张 RTX 3080 10 GB、驱动 535.183.01、PyTorch 2.7.1+cu118、TRL 0.19.1。支持单卡及单机多卡。使用现有环境时，从仓库根目录开始执行。

```sh
cd ~/course/NLP
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate DPO_GRPO
nvidia-smi
python -m pip check
python -m src check-verifier
```

仅在新机器上创建环境时安装依赖。须使用支持目标 GPU 的 PyTorch 构建。以下命令对应本机已测试的版本。

```sh
conda create -n DPO_GRPO python=3.12 -y
conda activate DPO_GRPO
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip check
```

可用 `python -m scripts.smoke_test --gpus 0,1,2,3` 离线检查训练、生成、合并和评测。该脚本创建临时微型模型和合成数据，使用手工偏好对，结束时自动清理。测试输出不用于课程实验。

## 2. 准备数据和运行主实验

```sh
# 首次运行需要访问 Hugging Face
sh scripts/prepare.sh
cat data/gsm8k/manifest.json
head -n 3 data/gsm8k/sft_review.jsonl
```

检查划分数量、金标解析率、最长题干和解答，抽查 50 道 SFT 题。下载位置、许可、去重、版本锁定和手写样例见 [data/README.md](data/README.md)。原始数据和权重过大，默认不随代码分发。首次准备会解析 Hub 的 main 分支，严格复现时使用原 manifest 中的提交哈希和新的数据目录。

默认运行名为 `main`。需更换实验时设置新的 `RUN` 并在各步骤保持一致。项目拒绝覆盖同名输出和日志。以下命令依次训练 SFT、生成偏好对、训练 DPO 和 GRPO，再评测和汇总。先确认所选 GPU 可用。

```sh
export RUN=main
export GPUS=0,1,2,3
mkdir -p "logs/$RUN"
python -m pip freeze > "logs/$RUN/pip-freeze.txt"
nvidia-smi > "logs/$RUN/gpu.txt"
sh scripts/train.sh --gpus "$GPUS"
sh scripts/evaluate.sh --gpus "$GPUS"
sh scripts/score.sh validation
```

验证结果表在 `outputs/main/validation-report/results.csv`。用 `sh scripts/score.sh validation outputs/main/validation-recheck` 可以只重算评分，不重新推理。若已有数据和模型，只执行所需的阶段。以下为独立命令示例，与上面的整套训练二选一。

```sh
# 先训练共享 SFT，然后用对齐池前 64 题预跑
r=outputs/pilot
python -m src sft --gpus 0,1,2,3 --out "$r/sft"
python -m src pairs --gpus 0,1,2,3 --sft "$r/sft/model" --limit 64 --out "$r/pairs"
python -m src dpo --gpus 0,1,2,3 --sft "$r/sft/model" --pairs "$r/pairs" --limit 64 --out "$r/dpo"
python -m src grpo --gpus 0,1,2,3 --sft "$r/sft/model" --limit 64 --out "$r/grpo"
# 下方统一用不连续的两张卡评测。只选一张时，三条命令都可以改为 --gpus 3
python -m src evaluate --gpus 0,2 --method sft --sft "$r/sft/model" --out "$r/validation-sft"
python -m src evaluate --gpus 0,2 --method dpo --sft "$r/sft/model" --adapter "$r/dpo/adapter" --out "$r/validation-dpo"
python -m src evaluate --gpus 0,2 --method grpo --sft "$r/sft/model" --adapter "$r/grpo/adapter" --out "$r/validation-grpo"
RUN=pilot sh scripts/score.sh validation
```

若预跑未形成有效偏好对，查看 `pairs/candidates.jsonl` 和 `pairs/metrics.json`，在新目录使用更长的固定前缀重新采样。三条对齐命令的 `--limit` 必须一致。正式主实验省略 `--limit`。DPO 重用偏好对，GRPO 每轮重新生成。同一张对照表的各组评测建议使用相同显卡列表、推理批量和采样种子。

### 六轮 DPO 等预算对照

完成主实验的验证集评测后，运行以下命令。脚本复用 `outputs/main` 的 SFT 权重、SFT 与 GRPO 验证结果及 GRPO 成本，只新增 DPO 采样、训练、验证和汇总。需要更换目录时设置 `BASE_RUN` 和 `BUDGET_RUN`，例如 `BUDGET_RUN=budget_dpo_v2`。

```sh
sh scripts/budget_dpo.sh --gpus 0,1,2,3
cat outputs/budget_dpo/validation-report/dpo_validation.csv
cat outputs/budget_dpo/validation-report/results.csv
cat outputs/budget_dpo/validation-report/comparison.json
```

- 固定训练和采样种子 42，各进程沿用种子加进程编号的方式初始化一次，六轮之间不重置随机数。每轮遍历同一批 2500 题，每题生成 4 个回答，共 60000 个回答。只在同题同轮内配对，每个混合组保留一对。跨轮相同的偏好对保留，`pairs/metrics.json` 记录各轮数量和按题目及回答文本去重后的数量。
- 全部偏好对合并训练 1 个 epoch。按优化器总步数的 1/3 和 2/3 四舍五入，在对应步保存适配器并立即验证，结果位于 `dpo/validation-step-*/`。训练结束后再验证一次。三次都使用主实验验证集、评测种子 43、贪心解码和每题 4 次采样。脚本不会访问官方测试集。
- `dpo_validation.csv` 列出三个时间点的验证指标及评测秒数。`results.csv` 的 DPO 成本取自 `pairs/metrics.json` 与 `dpo/metrics.json` 的阶段计时之和，排除中途验证、对应适配器保存及最终评测。Trainer 自带的 `train_runtime` 包含中途回调时间，不能直接用作预算。六轮是预算估计，实际差距见 `comparison.json` 的 `relative_gpu_hour_gap`。

### 单轮采样、六个 epoch 的 DPO 对照

从对应种子的 SFT 重新初始化 DPO，复用主实验的单轮偏好对。固定同一份数据训练 6 个 epoch，整个过程使用一条余弦退火曲线。与六轮采样、训练 1 个 epoch 的实验比较时，优化步数接近，采样成本和偏好数据覆盖率不同。

```sh
# 默认只跑 42。下面两条命令任选一条
bash scripts/dpo_6epochs.sh --gpus 0,1,2,3
bash scripts/dpo_6epochs.sh --gpus 0,1,2,3 42 43 44
```

42 对应 `outputs/main`，43、44 对应 `outputs/main_seed43`、`outputs/main_seed44`。若已跑完 42，可在命令末尾只写 `43 44`。脚本按种子顺序运行，仅评测验证集。结果保存在 `outputs/dpo_6epochs_seed<种子>/validation-report/`。查看 `dpo_validation.csv` 比较第 2、4、6 个 epoch 的表现。`results.csv` 中的 DPO 成本计入原单轮采样一次和本次六个 epoch 的训练，排除验证耗时。只统计新增训练成本时请查看对应的 `dpo/metrics.json`。

### GRPO 训练批量与策略更新频率消融

在仓库根目录运行。默认从 `outputs/main/grpo/run.json` 读取 Seed 42 的原始配置，复用主实验 A 的 SFT 权重和验证结果。每组都从同一 SFT 重新初始化 LoRA，遍历 2500 道题一次，每题采样 4 个回答。训练微批量为每卡 2 条回答。每批生成的回答在一次参数更新前全部用完，最后不足一批的题目也参与训练。

| 组别 | 四卡时每卡生成题数 | 全局回答数/更新 | 四卡梯度累积 | 更新次数 |
|---|---:|---:|---:|---:|
| A（已有） | 8 | 128 | 16 | 79 |
| B | 4 | 64 | 8 | 157 |
| C | 2 | 32 | 4 | 313 |
| D | 1 | 16 | 2 | 625 |

```sh
# 在四张卡上依次训练 B、C、D，只评测验证集
python -m scripts.grpo_ablation --seed 42 --gpus 0,1,2,3
# 也可以指定子集。43 和 44 会复用对应的 main_seed43 和 main_seed44
python -m scripts.grpo_ablation --seed 43 --variants B C --gpus 0,1,2,3
# 只从已完成的结果重建对照表
python -m scripts.grpo_ablation --seed 42 --report-only
```

每组按实际更新步数的 1/3、2/3 保存适配器并验证，结束后再验证。训练阶段计时排除验证及中途适配器保存。脚本跳过已完成汇总的组，保留未完成的目录，不自动覆盖或续训。为保持与主实验相同的并行方式，建议使用四卡。

- `outputs/grpo_ablation_seed42/comparison.csv` 汇总 A 和已经完成的各组最终验证指标、训练成本及零优势更新次数。
- `B_updates.csv` 等文件按更新步记录全对、全错、混合组数量、平均奖励、KL、梯度范数和学习率。零优势更新指该步没有混合组，KL 正则项仍可能提供梯度。
- `B/config.json` 保存实际配置，`B/validation-report/grpo_validation.csv` 列出三次验证结果。C、D 目录结构相同。

## 3. 多卡与显存

`--gpus` 是逗号分隔的物理编号列表，可放在 GPU 子命令之前或之后。显式传参会设置 CUDA_VISIBLE_DEVICES，请只传获分配的卡。不传时使用当前可见列表的第一张卡，未设置列表时使用 0。多卡命令内部自动调用 torchrun，无需再套一层启动器。

| 阶段 | 每卡微批 | 单卡 / 双卡 / 四卡梯度累积 | 目标全局批量 |
| --- | ---: | ---: | ---: |
| SFT | 2 条 | 8 / 4 / 2 | 16 条 |
| DPO | 2 对 | 8 / 4 / 2 | 16 对 |
| GRPO | 2 条回答 | 64 / 32 / 16 | 128 条回答，共 32 题 |

- SFT、DPO 和 GRPO 分别从 `configs/main.json` 中设定的学习率开始，在各自的全部更新步内按余弦退火（`cosine`）衰减至 0，无预热、无重启。
- 训练由 TRL 和 Accelerate 使用 NCCL DDP 同步梯度。每卡保存完整模型副本，使用 LoRA、SDPA、梯度检查点和 BF16，设备不支持 BF16 时回退至 FP16。
- GRPO 题数须能被所选卡数整除。各阶段在 `configs/main.json` 中分别设置 `target_global_batch_size`。要保持表中的全局批量，请使用 1、2 或 4 卡，均可直接训练 2,500 题。三卡对齐实验可统一传 `--limit 2499`，此时 GRPO 全局批量为 132 条，SFT 和 DPO 为 18。非整批的 SFT 和 DPO 在分布式采样时可能补齐少量样本。
- `metrics.json` 记录实际全局批量、步数、训练 token 等。阶段墙钟取各进程最大耗时，GPU 小时按墙钟小时乘卡数，显存取单卡峰值的最大值。DPO 成本包含离线采样和训练。用 `comparison.json` 的 `relative_gpu_hour_gap` 核对预算差距，`relative_wall_time_gap` 单列耗时差距。

生成按题分卡，最后一批按剩余题数生成。以下配置均以每卡每批的题目数为单位。

| 阶段 | 配置项 | 每卡题数 | 每卡最多生成的回答数 |
| --- | --- | ---: | ---: |
| DPO 离线采样 | `dpo_generation_questions_per_batch` | 64 | 256 |
| GRPO 在线采样 | `grpo_generation_questions_per_batch` | 8 | 32 |
| 验证和测试 | `eval_generation_questions_per_batch` | 64 | 贪心 64，随机采样 256 |

四卡 GRPO 每个完整批次生成 32 题共 128 条回答，每卡累积 16 个微批后更新一次，再用新策略采样。2,500 题共 78 个完整批次和 1 个 4 题尾批，合计 79 次更新。尾批按实际累积的 2 个微批取平均。`groups.jsonl` 的 `step` 记录生成时的更新步。单卡和双卡会在同一次更新前生成多个批次。改变生成批量可能影响随机采样序列。训练默认种子为 42，评测为 43。

## 4. 冻结后评测与重建最终表

仅在数据、验证器、超参、解码和检查点冻结后使用官方测试集，`--allow-test` 放在脚本第一个参数。评分读取原始预测和训练记录，无须 GPU。

```sh
export RUN=main
sh scripts/evaluate.sh --allow-test --gpus 0,1,2,3
sh scripts/score.sh test
# 已有结果时使用新目录独立复算
sh scripts/score.sh test outputs/main/test-recheck
```

最终表为 [scripts/score.sh](scripts/score.sh) 调用 [src/report.py](src/report.py) 生成的 `outputs/main/test-report/results.csv`。同目录包含三组重评分 JSONL、配对 bootstrap 置信区间和成本比较。单个种子的区间只反映题目抽样波动。

```sh
r=outputs/main
python -m src audit-export --sft-eval "$r/test-sft" --dpo-eval "$r/test-dpo" --grpo-eval "$r/test-grpo" --out "$r/audit-sample"
# 独立完成 blind.csv 标注并另存为 annotations.csv 后执行
python -m src audit-score --key "$r/audit-sample/private_key.jsonl" --annotations "$r/audit-sample/annotations.csv" --out "$r/audit-report"
```

每种方法随机抽 60 条贪心回答。盲审者独立解题后用 0 或 1 标注数学正确性、推理是否支持结论、格式有效性，并在 notes 说明原因。保留原始标注、映射和 `cases.jsonl`，不要提前向评审展示映射。

## 5. 按任务书第六节提交

仓库根目录对应 `组号_题目编号_项目简称/`，打包时改用实际组号或个人姓名，题目编号为 5。另有任务书 PDF 和执行计划作为工作参考。

| 路径 | 内容 |
| --- | --- |
| README.md、requirements.txt、[CONTRIBUTION.md](CONTRIBUTION.md) | 复现说明、依赖和实际成员分工 |
| configs/、src/、scripts/ | 配置、源代码、数据处理与训练评测脚本 |
| data/ | 数据说明、格式样例、划分与校验清单 |
| [outputs/](outputs/README.md) | 原始预测、偏好对、GRPO 组记录、结果表和评分文件 |
| [logs/](logs/README.md) | 各阶段运行摘要、训练日志、失败记录和环境清单 |
| report.pdf、slides.pdf | 最终报告和汇报材料，完成后放在根目录，汇报材料还需单独提交 |

生成的数据、输出与日志默认由 Git 忽略。提交压缩包时应另行纳入所需清单、原始预测、评分和日志。报告附录需说明工具使用情况。项目依赖 TRL 0.19.1 的 GRPO 采样实现，不保证跨版本或跨硬件逐 token 一致。

## 来源

- [GSM8K 数据卡（MIT）](https://huggingface.co/datasets/openai/gsm8k)
- [Qwen2.5-0.5B 模型卡（Apache-2.0）](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- [grade-school-math](https://github.com/towardtype1/grade-school-math) 提供共享答案解析和 q/v 投影 LoRA 的参考。
- [dpo-verifiable-rewards-slm](https://github.com/jaydeepraijada/dpo-verifiable-rewards-slm) 提供同题采样配对和成本对照的参考。
- [qwen-math-rl](https://github.com/victormedinaa/qwen-math-rl) 提供 TRL GRPO 配置和格式／正确性诊断的参考。
