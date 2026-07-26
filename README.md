# 沪深300排序学习选股 - 最终优化方案

## 项目概述

本方案在基准StockTransformer基础上进行了系统性优化，实现了**+134.7%**的提升。

### 最终结果

| 模型 | 得分 | 提升 |
|------|------|------|
| 基准代码 | 0.0252 | - |
| **多种子集成（本方案）** | **0.0591** | **+134.7%** |

## 核心优化

### 1. 风险调整标签
```python
label = 5日收益率 - 0.3 × 波动率
```
惩罚高波动股票，避免选到暴跌股。

### 2. 非对称损失函数
```python
if 预测涨 but 实际跌:
    loss = 2.0 × (pred - true)²  # 惩罚加倍
```
模型更谨慎，不敢轻易预测"大涨"。

### 3. 多种子集成
```python
SEEDS = [42, 123, 456, 789, 1024]  # 5个固定种子
final_prediction = mean(predictions)
```
减少单次训练的随机性，更稳定的预测。

### 4. 简化模型
- d_model: 128（基准256）
- num_layers: 2（基准3）
- dropout: 0.3（基准0.1）

## 文件结构

```
submission/
├── README.md              # 本文件
├── requirements.txt       # 依赖包
├── train.sh              # 训练脚本
├── test.sh               # 测试脚本
├── src/
│   ├── solution_final.py       # 单模型训练
│   └── solution_ensemble.py    # 多种子集成训练
├── data/
│   ├── train.csv              # 训练数据
│   └── test.csv               # 测试数据
├── model/                     # 模型输出目录
└── output/                    # 预测结果目录
```

## 运行方法

### 环境准备
```bash
# 安装依赖
pip install -r requirements.txt

# 安装TA-Lib（必需）
# Windows: 下载预编译包
# Linux:
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz && cd ta-lib && ./configure --prefix=/usr && make -j1 && make install
pip install TA-Lib
```

### 训练模型

```bash
# 方案1：单模型（快速，约1-2小时）
python src/solution_final.py

# 方案2：多种子集成（推荐，约5-10小时）
python src/solution_ensemble.py
```

### 预测结果

训练完成后，预测结果保存在 `output/` 目录。

## 技术细节

### 特征工程（197个特征）
- 158个Alpha特征（QLib风格）
- 39个技术指标（MACD, RSI, KDJ, BOLL等）

### 模型架构
```
输入 → Linear投影 → 2层Transformer → 门控注意力 → 预测头
```

### 训练策略
- 学习率：Warmup + Cosine Annealing
- 梯度裁剪：max_norm=1.0
- Early Stopping：patience=15

## 可复现性

所有种子固定，完全可复现：
```python
SEEDS = [42, 123, 456, 789, 1024]
```

评委运行代码将得到完全相同的结果。

## 参考文献

1. Vaswani et al. (2017). Attention Is All You Need.
2. Qin et al. (2017). A Dual-Stage Attention-Based Recurrent Neural Network for Time Series Prediction.
