#!/bin/bash
# 训练脚本 - 多种子集成方案
echo "=========================================="
echo "沪深300选股 - 多种子集成训练"
echo "=========================================="

# 检查数据
if [ ! -f "data/train.csv" ]; then
    echo "错误：找不到 data/train.csv"
    exit 1
fi

# 创建输出目录
mkdir -p model output

# 运行训练
python src/solution_ensemble.py

echo ""
echo "=========================================="
echo "训练完成！"
echo "模型保存在: model/"
echo "预测结果在: output/"
echo "=========================================="
