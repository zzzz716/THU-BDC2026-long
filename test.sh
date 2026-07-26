#!/bin/bash
# 最终测试脚本 - 训练+测试一体化
echo "=========================================="
echo "沪深300选股 - 最终测试"
echo "=========================================="

# 检查数据
if [ ! -f "data/train.csv" ]; then
    echo "错误：找不到 data/train.csv"
    exit 1
fi

if [ ! -f "data/test.csv" ]; then
    echo "错误：找不到 data/test.csv"
    exit 1
fi

# 创建输出目录
mkdir -p model/ensemble_dynamic output

# 运行训练+测试
python src/test_final.py

echo ""
echo "=========================================="
echo "测试完成！"
echo "提交文件: output/result_final.csv"
echo "详细报告: output/score_report.txt"
echo "=========================================="
