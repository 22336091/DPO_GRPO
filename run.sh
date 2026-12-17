# 首次运行时准备数据
if [ ! -f data/gsm8k/manifest.json ]; then
    bash scripts/prepare.sh
fi

# 四卡训练
bash scripts/train.sh --gpus 0,1,2,3

# 四卡评测
bash scripts/evaluate.sh --gpus 0,1,2,3

# 汇总结果
bash scripts/score.sh validation

# 官方测试集评测
bash scripts/evaluate.sh --allow-test --gpus 0,1,2,3

# 汇总官方测试结果
bash scripts/score.sh test