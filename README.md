# GSM8K 上的 SFT、DPO 与 GRPO

使用 Qwen2.5-0.5B Base、TRL 0.19.1 和单张 RTX 3090。主配置采用训练种子 42、500 道验证题、2,500 道共同对齐题、4,000 道 SFT 题。SFT 训练一次并合并 LoRA，从同一个 SFT 检查点开启 DPO 和 GRPO。两个分支都用 `5e-6`、每题采样 4 条以及 256 个新 token 的上限。[执行计划](./执行计划.md)

## 1. 环境和数据

在能访问 GPU 的节点进入项目根目录。示例选择 cuda 12.6 的 PyTorch wheel，按节点驱动选择可用的官方 wheel。将 `CUDA_VISIBLE_DEVICES` 设为已分配的 GPU。命令块中的输出目录对应一次运行，重跑时使用新的目录名以保留记录。

```sh
cd /home/new_disk/huangjinhong/course/NLP
. /home/new_disk/huangjinhong/miniconda3/etc/profile.d/conda.sh
conda activate DPO_GRPO
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch, trl; from trl import SFTTrainer, DPOTrainer, GRPOTrainer; print(torch.__version__, trl.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'
mkdir -p outputs
python -m pip freeze > outputs/pip-freeze.txt
conda env export > outputs/conda-env.yml
nvidia-smi > outputs/gpu.txt

python -m src check-verifier
python -m src prepare
```

`prepare` 解析并固定模型、数据的 Hub revision，保存文件哈希、拆分清单、去重和长度统计到 `data/gsm8k/`。复现已有拆分时，可以传 `--model-revision`、`--dataset-revision` 和新 `--data` 路径。先看 `manifest.json` 中的金标解析覆盖率、各集实际大小和 token 长度，再抽查 `sft_review.jsonl` 的 50 道题。若训练题超过计划长度，调整配置文件后再训练。测试生成保留完整题干。依赖锁定基于 [TRL 0.19.1](https://huggingface.co/docs/trl/v0.19.1/index) 的接口。[PyTorch wheel 版本表](https://pytorch.org/get-started/previous-versions/)

## 2. 训练和验证

以下命令按顺序执行。SFT 完整训练一个 epoch，作为两条分支的共同起点。随后先用对齐题池的固定前 64 题测生成和训练成本。若预跑没有形成偏好对，检查 `outputs/pilot/pairs/` 中的候选和统计。偏好对过少时，DPO 预跑可能只有一个更新步，需据实际数量估计训练时间。

```sh
python -m src sft --out outputs/main/sft
SFT=outputs/main/sft/model
python -m src evaluate --method sft --sft "$SFT" --out outputs/main/val-sft

python -m src pairs --sft "$SFT" --limit 64 --out outputs/pilot/pairs
python -m src dpo --sft "$SFT" --limit 64 --pairs outputs/pilot/pairs --out outputs/pilot/dpo
python -m src grpo --sft "$SFT" --limit 64 --out outputs/pilot/grpo

python -m src pairs --sft "$SFT" --out outputs/main/pairs
python -m src dpo --sft "$SFT" --pairs outputs/main/pairs --out outputs/main/dpo
python -m src grpo --sft "$SFT" --out outputs/main/grpo

python -m src evaluate --method dpo --sft "$SFT" --adapter outputs/main/dpo/adapter --out outputs/main/val-dpo
python -m src evaluate --method grpo --sft "$SFT" --adapter outputs/main/grpo/adapter --out outputs/main/val-grpo

python -m src aggregate --pairs outputs/main/pairs \
  --sft-run outputs/main/sft --dpo-run outputs/main/dpo --grpo-run outputs/main/grpo \
  --sft-eval outputs/main/val-sft --dpo-eval outputs/main/val-dpo --grpo-eval outputs/main/val-grpo \
  --out outputs/main/validation-report
```

`metrics.json` 记录 GPU 小时、显存峰值、训练 token 和优化步。DPO 的总成本为离线采样与配对加 DPO 优化，GRPO 的总成本覆盖在线生成、奖励、参考模型打分和优化。数据预处理、权重保存、共享 SFT 及评测各自单列或计为独立阶段。训练 token 指策略进入损失计算的非填充 token，参考模型前向开销计入墙钟时间；生成 token 按实际采样统计。另看 `train.jsonl`、`groups.jsonl`、`candidates.jsonl` 和 `pair_review.jsonl` 核对损失、KL、混合组率、优势值、截断和偏好标签。完整验证跑贪心一次和采样四次。

### 等预算对照

查看验证汇总的 `comparison.json` 里的 `relative_wall_time_gap`，计算方式为较慢成本减去较快成本，再除以较快成本。差距在 10% 内时复用结果。否则用预跑的 `wall_seconds` 估计共同上限 T 和两种方法都能完成的固定前缀。以下展示如何指定同题前缀和轮数。示例的 1,024 题和轮数需要换成实际估算的值。GRPO 每多一轮都会重新采样，DPO 每多一轮会复用离线偏好对。实际成本超出目标时，保留各档测量值，在报告中给出最近两档和差距。

```sh
N=1024
DPO_EPOCHS=1
GRPO_EPOCHS=1
python -m src pairs --sft "$SFT" --limit "$N" --out outputs/budget/pairs
python -m src dpo --sft "$SFT" --limit "$N" --epochs "$DPO_EPOCHS" --pairs outputs/budget/pairs --out outputs/budget/dpo
python -m src grpo --sft "$SFT" --limit "$N" --epochs "$GRPO_EPOCHS" --out outputs/budget/grpo

python -m src evaluate --method dpo --sft "$SFT" --adapter outputs/budget/dpo/adapter --out outputs/budget/val-dpo
python -m src evaluate --method grpo --sft "$SFT" --adapter outputs/budget/grpo/adapter --out outputs/budget/val-grpo
python -m src aggregate --pairs outputs/budget/pairs \
  --sft-run outputs/main/sft --dpo-run outputs/budget/dpo --grpo-run outputs/budget/grpo \
  --sft-eval outputs/main/val-sft --dpo-eval outputs/budget/val-dpo --grpo-eval outputs/budget/val-grpo \
  --out outputs/budget/validation-report
```

## 3. 冻结后跑官方测试并导出盲审

在数据划分、验证器、超参数、解码设置与所有待比较检查点冻结后再执行。预算对照若有独立检查点，同批评测，复用 SFT 的逐题输出。

```sh
python -m src evaluate --split test --allow-test --method sft --sft "$SFT" --out outputs/main/test-sft
python -m src evaluate --split test --allow-test --method dpo --sft "$SFT" --adapter outputs/main/dpo/adapter --out outputs/main/test-dpo
python -m src evaluate --split test --allow-test --method grpo --sft "$SFT" --adapter outputs/main/grpo/adapter --out outputs/main/test-grpo

python -m src aggregate --pairs outputs/main/pairs \
  --sft-run outputs/main/sft --dpo-run outputs/main/dpo --grpo-run outputs/main/grpo \
  --sft-eval outputs/main/test-sft --dpo-eval outputs/main/test-dpo --grpo-eval outputs/main/test-grpo \
  --out outputs/main/test-report

python -m src audit-export \
  --sft-eval outputs/main/test-sft --dpo-eval outputs/main/test-dpo --grpo-eval outputs/main/test-grpo \
  --out outputs/main/audit-sample
```

评审用 `blind.csv`，先独立解题，再用 0 或 1 填写 `math_correct`、`reasoning_supports_answer` 和 `format_valid`，在 `notes` 记录原因。提交填完的副本为 `annotations.csv`。模型映射在 `private_key.jsonl`，用于复核后汇总。代表性成功和失败案例可在逐题输出及自动筛出的 `cases.jsonl` 中人工选取。

```sh
python -m src audit-score --key outputs/main/audit-sample/private_key.jsonl \
  --annotations outputs/main/audit-sample/annotations.csv --out outputs/main/audit-report
```

`aggregate` 从原始回答重新评分，生成 `results.csv`、`paired_bootstrap.json`、分模型重评分 JSONL 和计算成本摘要。置信区间反映这次训练结果对测试题抽样的敏感性。正式提交可保留原始输出、运行配置和环境文件，模型和数据需记录 revision、哈希和获取方式。TRL 版本固定是为了复现 GRPO 的分组采样与日志接口。

## 来源

- [GSM8K 数据卡（MIT）](https://huggingface.co/datasets/openai/gsm8k)
- [Qwen2.5-0.5B 模型卡（Apache-2.0）](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- [grade-school-math](https://github.com/towardtype1/grade-school-math) 提供共享答案解析和 q/v 投影 LoRA 的参考。
- [dpo-verifiable-rewards-slm](https://github.com/jaydeepraijada/dpo-verifiable-rewards-slm) 提供同题采样配对和成本对照的参考。
- [qwen-math-rl](https://github.com/victormedinaa/qwen-math-rl) 提供 TRL GRPO 配置和格式／正确性诊断的参考。
