# 题目五 · GSM8K 上的 DPO 与 GRPO 比较

从 Qwen2.5-0.5B Base 训练一次 SFT 并合并 LoRA。DPO 和 GRPO 共享该模型、对齐题池和[答案验证器](src/common.py)。比较三种方法的通过率、格式有效率、pass@1、pass@4 和 GPU 成本。[实验梳理](实验梳理.md) 汇总全部 5 组 3 种子实验配置与结果，[验证器误判率及奖励一致性分析](验证器误判率及奖励一致性分析.md) 汇总主实验验证器复算、抽样审阅、GRPO 全对/全错信号与 26 个代表性案例，运行参数以 [configs/main.json](configs/main.json) 为准。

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

- 默认使用种子 42（运行 `seed=43/44` 时传 `--config configs/main_seed43.json` 或 `configs/main_seed44.json` 并配合对应 `BASE_RUN`、`BUDGET_RUN`），各进程沿用种子加进程编号的方式初始化一次，六轮之间不重置随机数。每轮遍历同一批 2500 题，每题生成 4 个回答，共 60000 个回答。只在同题同轮内配对，每个混合组保留一对。跨轮相同的偏好对保留，`pairs/metrics.json` 记录各轮数量和按题目及回答文本去重后的数量。
- 全部偏好对合并训练 1 个 epoch。按优化器总步数的 1/3 和 2/3 四舍五入，在对应步保存适配器并立即验证，结果位于 `dpo/validation-step-*/`。训练结束后再验证一次。三次都使用主实验验证集、评测种子 43、贪心解码和每题 4 次采样。脚本不会访问官方测试集。
- `dpo_validation.csv` 列出三个时间点的验证指标及评测秒数。`results.csv` 的 DPO 成本取自 `pairs/metrics.json` 与 `dpo/metrics.json` 的阶段计时之和，排除中途验证、对应适配器保存及最终评测。Trainer 自带的 `train_runtime` 包含中途回调时间，不能直接用作预算。六轮是预算估计，实际差距见 `comparison.json` 的 `relative_gpu_hour_gap`。

### 主实验 DPO 学习率扫描（Seeds 42 / 43 / 44）

复用对应种子的主实验 `sft/model` 与单轮偏好对 `pairs`（1 epoch、全局批量 16），对比 `1e-5`、`2e-5`、`5e-5`、`1e-4` 四个学习率（对应配置 `configs/dpo_lr*.json`）与主实验 `5e-6` 基线：

```sh
python -m scripts.dpo_lr_sweep --seeds 42 43 44 --gpus 0,1,2,3
# 冻结后补充官方测试集评测（已完成阶段自动跳过）
python -m scripts.dpo_lr_sweep --seeds 42 43 44 --gpus 0,1,2,3 --allow-test
```

结果保存在 `outputs/dpo_lr_sweep_seed<种子>/`，汇总表为 `comparison_validation.csv` 和 `comparison_test.csv`，各学习率逐更新步指标保存在 `<lr>_updates.csv`。

### 主实验 GRPO 学习率扫描（Seeds 42 / 43 / 44，解耦 128/16）

复用对应种子的主实验 `sft/model` 与解耦采样-训练设置（四卡单次采样批量 128、训练全局批量 16、79 次 rollout / 625 步更新），对比 `1e-5`、`2e-5`、`5e-5`、`1e-4` 四个学习率（对应配置 `configs/grpo_lr*.json`）与主实验 `5e-6` 基线：

```sh
python -m scripts.grpo_lr_sweep --seeds 42 43 44 --gpus 0,1,2,3
# 冻结后补充官方测试集评测（已完成阶段自动跳过）
python -m scripts.grpo_lr_sweep --seeds 42 43 44 --gpus 0,1,2,3 --allow-test
```

结果保存在 `outputs/grpo_lr_sweep_seed<种子>/`，汇总表为 `comparison_validation.csv` 和 `comparison_test.csv`，各学习率逐更新步指标（含 `is_off_policy`、`kl`、`clip_ratio`、`grad_norm`）保存在 `<lr>_updates.csv`。

### GRPO 同题采样数消融（Seeds 42 / 43 / 44，G = 2 / 4 / 8 / 16）

复用对应种子的主实验 `sft/model`、`lr=5e-6` 与 `G=4` 基线（`outputs/main*`），通过配置项 `grpo.num_generations` 扫描 `G ∈ {2, 8, 16}`（对应配置 `configs/grpo_g{2,8,16}*.json`），同时保持顶层 `num_generations=4` 使所有组在验证/测试集上按统一的 `Pass@4` 口径评测。四卡下固定单次全局采样批量 `128` 条回答（每卡 32 条，`grpo_generation_questions_per_batch` 分别为 `16 / 8 / 4 / 2`）、每步更新 `4` 道题（`target_global_batch_size` 分别为 `8 / 16 / 32 / 64`）与 `625` 步优化，使显存开销持平且变量唯一受控：

```sh
python -m scripts.grpo_group_sweep --seeds 42 43 44 --gpus 0,1,2,3
# 冻结后补充官方测试集评测（已完成阶段自动跳过）
python -m scripts.grpo_group_sweep --seeds 42 43 44 --gpus 0,1,2,3 --allow-test
```

结果保存在 `outputs/grpo_group_sweep_seed<种子>/`，汇总表为 `comparison_validation.csv` 和 `comparison_test.csv`（自动并入复用的 `g4` 基线，含全错/全对/零方差率、有效题利用率 `mixed_group_rate`、组内奖励标准差均值 `mean_group_reward_std` 及全零优化步数 `zero_advantage_updates`），各组逐更新步记录保存在 `g{2,4,8,16}_updates.csv`。

## 3. 多卡与显存

`--gpus` 是逗号分隔的物理编号列表，可放在 GPU 子命令之前或之后。显式传参会设置 CUDA_VISIBLE_DEVICES，请只传获分配的卡。不传时使用当前可见列表的第一张卡，未设置列表时使用 0。多卡命令内部自动调用 torchrun，无需再套一层启动器。

| 阶段 | 每卡微批 | 单卡 / 双卡 / 四卡梯度累积 | 目标全局训练批量 |
| --- | ---: | ---: | ---: |
| SFT | 2 条 | 8 / 4 / 2 | 16 条 |
| DPO | 2 对 | 8 / 4 / 2 | 16 对 |
| GRPO（采样-训练解耦） | 2 条回答 | 8 / 4 / 2 | 16 条回答，共 4 题（四卡单次采样 128 条） |

- SFT、DPO 和 GRPO 分别从 `configs/main.json` 中设定的学习率开始，在各自的全部更新步内按余弦退火（`cosine`）衰减至 0，无预热、无重启。
- 训练由 TRL 和 Accelerate 使用 NCCL DDP 同步梯度。每卡保存完整模型副本，使用 LoRA、SDPA、梯度检查点和 BF16，设备不支持 BF16 时回退至 FP16。
- GRPO 题数须能被所选卡数整除。各阶段在 `configs/main.json` 中分别设置 `target_global_batch_size`（三者统一为 16）。要保持表中的全局批量与整除关系，请使用 1、2 或 4 卡，均可直接训练 2,500 题。非整批的 SFT 和 DPO 在分布式采样时可能补齐少量样本。
- `metrics.json` 记录实际全局批量、采样批量、rollout 次数、步数、训练 token 等。阶段墙钟取各进程最大耗时，GPU 小时按墙钟小时乘卡数，显存取单卡峰值的最大值。DPO 成本包含离线采样和训练。用 `comparison.json` 的 `relative_gpu_hour_gap` 核对预算差距，`relative_wall_time_gap` 单列耗时差距。

生成按题分卡，最后一批按剩余题数生成。以下配置均以每卡每批的题目数为单位。

| 阶段 | 配置项 | 每卡题数 | 每卡最多生成的回答数 |
| --- | --- | ---: | ---: |
| DPO 离线采样 | `dpo_generation_questions_per_batch` | 64 | 256 |
| GRPO 在线采样 | `grpo_generation_questions_per_batch` | 8 | 32 |
| 验证和测试 | `eval_generation_questions_per_batch` | 64 | 贪心 64，随机采样 256 |

四卡 GRPO 采用采样-训练解耦：每个完整 rollout 批量生成 32 题共 128 条回答，保存采样策略下的 `old_per_token_logps`，再拆分为 8 次连续策略更新（每次全局批量 16 条回答 / 4 题，每卡累积 2 个微批，借助 PPO 裁剪约束离策略偏移）。2,500 题共 78 个完整 rollout 与 1 个 4 题尾批（合计 79 次 rollout、625 次参数更新）。`groups.jsonl` 的 `step` 记录对应更新步，`rollout_step` 记录采样时的全局步。改变生成批量可能影响随机采样序列。训练默认种子为 42，评测为 43。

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

仓库根目录对应 `组号_题目编号_项目简称/`，打包时改用实际组号或个人姓名，题目编号为 5。另有任务书 PDF、[实验梳理](实验梳理.md) 和 [验证器误判率及奖励一致性分析](验证器误判率及奖励一致性分析.md) 作为分析与复现参考。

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
