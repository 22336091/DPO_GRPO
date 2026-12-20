# 1. DPO 学习率扫描 seed=43, 44（8 组，约 25-30 分钟）
python -m scripts.dpo_lr_sweep --seeds 43 44 --gpus 0,1,2,3 --allow-test

# 2. GRPO 解耦学习率扫描 seed=43, 44（8 组，约 4 小时）
python -m scripts.grpo_lr_sweep --seeds 43 44 --gpus 0,1,2,3 --allow-test
