"""
最终测试脚本 - 测试优化模型在测试集上的表现
支持测试基准模型和优化模型，计算比赛得分
"""

import pandas as pd
import numpy as np
import torch
import joblib
import os
import json
import multiprocessing as mp
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from solution_final import (
    get_config, set_seed, StockPredictor,
    engineer_features_158plus39,
    _preprocess_common, split_train_val_by_last_month,
    create_ranking_dataset_vectorized,
    StockDataset, collate_fn,
    AsymmetricLoss, train_epoch, evaluate
)
from torch.utils.data import DataLoader
from sklearn.preprocessing import RobustScaler

# 固定种子列表
ENSEMBLE_SEEDS = [42, 123, 456, 789, 1024]


def softmax_conservative(scores, temperature=1.0, min_weight=0.10):
    """保守的Softmax权重分配"""
    scores = np.array(scores)
    exp_scores = np.exp(scores / temperature)
    weights = exp_scores / exp_scores.sum()
    weights = np.maximum(weights, min_weight)
    weights = weights / weights.sum()
    return weights


def preprocess_test(test_df, train_df, stockid2idx):
    """测试数据预处理（使用训练数据提供历史）"""
    combined = pd.concat([train_df, test_df], ignore_index=True).drop_duplicates(subset=['股票代码', '日期'])
    combined = combined.sort_values(['股票代码', '日期']).reset_index(drop=True)
    
    def _preprocess(df, stockid2idx):
        df = df.copy().sort_values(['股票代码', '日期']).reset_index(drop=True)
        groups = [g for _, g in df.groupby('股票代码', sort=False)]
        with mp.Pool(min(10, mp.cpu_count())) as pool:
            processed_list = list(tqdm(pool.map(engineer_features_158plus39, groups), total=len(groups), desc="特征工程"))
        processed = pd.concat(processed_list).reset_index(drop=True)
        processed['instrument'] = processed['股票代码'].map(stockid2idx)
        processed = processed.dropna(subset=['instrument']).copy()
        processed['instrument'] = processed['instrument'].astype(np.int64)
        return processed
    
    return _preprocess(combined, stockid2idx)


def ensemble_predict(models, data, features, seq_len, device):
    """多个模型的平均预测"""
    all_scores = {}
    for stock_code in data['股票代码'].unique():
        stock_data = data[data['股票代码'] == stock_code].sort_values('日期')
        if len(stock_data) >= seq_len:
            seq = stock_data.tail(seq_len)[features].values
            if not np.isnan(seq).any():
                seq_tensor = torch.FloatTensor(seq).unsqueeze(0).unsqueeze(0).to(device)
                scores = []
                for model in models:
                    model.eval()
                    with torch.no_grad():
                        scores.append(model(seq_tensor).item())
                all_scores[stock_code] = np.mean(scores)
    return all_scores


def calculate_score(predictions, test_df):
    """计算比赛得分"""
    test_df_copy = test_df.copy()
    test_df_copy['股票代码'] = test_df_copy['股票代码'].astype(str)
    
    total_score = 0
    details = []
    
    for stock_code, weight in predictions:
        stock_data = test_df_copy[test_df_copy['股票代码'] == str(stock_code)].sort_values('日期')
        ret = (stock_data.iloc[-1]['开盘'] - stock_data.iloc[0]['开盘']) / stock_data.iloc[0]['开盘'] if len(stock_data) >= 2 else 0
        contribution = weight * ret
        total_score += contribution
        details.append({'code': stock_code, 'weight': weight, 'return': ret, 'contribution': contribution})
    
    return total_score, details


def main():
    # 配置
    config = get_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 路径
    TRAIN_PATH = os.path.join('data', 'train.csv')
    TEST_PATH = os.path.join('data', 'test.csv')
    MODEL_DIR = os.path.join('model', 'ensemble_dynamic')
    OUTPUT_DIR = 'output'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 动态权重参数
    TEMPERATURE = 0.5
    MIN_WEIGHT = 0.10
    print(f"动态权重: 温度={TEMPERATURE}, 最低权重={MIN_WEIGHT:.0%}")
    print(f"集成种子: {ENSEMBLE_SEEDS}")
    
    # ============================================================
    # 1. 加载数据
    # ============================================================
    print("\n[1/5] 加载数据...")
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    print(f"训练数据: {len(train_df)} 行, {train_df['股票代码'].nunique()} 只股票")
    print(f"测试数据: {len(test_df)} 行, {test_df['股票代码'].nunique()} 只股票")
    
    # 创建股票ID映射
    stockid2idx = {sid: idx for idx, sid in enumerate(sorted(train_df['股票代码'].unique()))}
    
    # ============================================================
    # 2. 训练数据特征工程
    # ============================================================
    print("\n[2/5] 训练数据特征工程...")
    train_processed = _preprocess_common(train_df, stockid2idx, "训练集特征工程")
    
    # 获取特征列
    exclude_cols = ['股票代码', '日期', '开盘', '收盘', '最高', '最低', '成交量', '成交额',
                    '振幅', '涨跌额', '换手率', '涨跌幅', 'label', 'instrument']
    features = [c for c in train_processed.columns if c not in exclude_cols and train_processed[c].dtype in ['int64', 'float64']]
    print(f"特征数: {len(features)}")
    
    # 标准化
    scaler = RobustScaler()
    train_processed[features] = train_processed[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    train_processed[features] = scaler.fit_transform(train_processed[features])
    
    # 保存scaler和特征
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(features, os.path.join(MODEL_DIR, 'features.pkl'))
    
    # ============================================================
    # 3. 训练验证划分
    # ============================================================
    print("\n[3/5] 划分训练验证集...")
    train_df_split, val_df, val_start = split_train_val_by_last_month(train_df, config['sequence_length'])
    
    train_data = train_processed[train_processed['股票代码'].isin(train_df_split['股票代码'].unique())]
    val_data = train_processed[train_processed['股票代码'].isin(val_df['股票代码'].unique())]
    
    train_seq, train_tgt, train_idx = create_ranking_dataset_vectorized(train_data, features, config['sequence_length'])
    val_seq, val_tgt, val_idx = create_ranking_dataset_vectorized(val_data, features, config['sequence_length'], min_window_end_date=val_start.strftime('%Y-%m-%d'))

    train_loader = DataLoader(StockDataset(train_seq, train_tgt, train_idx), config['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(StockDataset(val_seq, val_tgt, val_idx), config['batch_size'], shuffle=False, collate_fn=collate_fn)
    
    # ============================================================
    # 4. 多种子训练
    # ============================================================
    print("\n[4/5] 多种子集成训练...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    val_scores = []
    for seed in ENSEMBLE_SEEDS:
        set_seed(seed)
        print(f"\n{'='*50}")
        print(f"训练模型 - 种子: {seed}")
        print(f"{'='*50}")
        
        model = StockPredictor(len(features), config, 0).to(device)
        criterion = AsymmetricLoss(negative_penalty=config['negative_penalty'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        
        import math
        warmup_epochs = config['warmup_epochs']
        total_epochs = config['num_epochs']
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return config['min_lr'] / config['learning_rate'] + 0.5 * (1 - config['min_lr'] / config['learning_rate']) * (1 + math.cos(math.pi * progress))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        best_score, best_epoch, patience, patience_counter = -float('inf'), -1, 15, 0
        
        for epoch in range(total_epochs):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device, config)
            eval_loss, eval_metrics = evaluate(model, val_loader, criterion, device)
            scheduler.step()
            
            current_score = eval_metrics.get('final_score', 0)
            if current_score > best_score:
                best_score, best_epoch, patience_counter = current_score, epoch + 1, 0
                torch.save(model.state_dict(), os.path.join(MODEL_DIR, f'model_seed{seed}.pth'))
                print(f"  Epoch {epoch+1}: score={current_score:.4f} *** 最佳 ***")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
                if (epoch + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1}: score={current_score:.4f}")
        
        print(f"  最佳: epoch={best_epoch}, score={best_score:.4f}")
        val_scores.append(best_score)
    
    print(f"\n各模型验证分数: {[f'{s:.4f}' for s in val_scores]}")
    print(f"平均验证分数: {np.mean(val_scores):.4f}")
    
    # ============================================================
    # 5. 测试集预测
    # ============================================================
    print("\n[5/5] 测试集预测...")
    
    # 测试数据特征工程
    test_processed = preprocess_test(test_df, train_df, stockid2idx)
    
    # 标准化
    test_processed[features] = test_processed[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    test_processed[features] = scaler.transform(test_processed[features])
    
    # 加载所有模型
    models = []
    for seed in ENSEMBLE_SEEDS:
        model = StockPredictor(len(features), config, 0).to(device)
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'model_seed{seed}.pth'), map_location=device))
        models.append(model)
    
    # 集成预测
    all_scores = ensemble_predict(models, test_processed, features, config['sequence_length'], device)
    sorted_stocks = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    
    # 计算保守动态权重
    stock_codes = [s[0] for s in sorted_stocks]
    stock_scores = [s[1] for s in sorted_stocks]
    weights = softmax_conservative(stock_scores, temperature=TEMPERATURE, min_weight=MIN_WEIGHT)
    
    # 计算比赛得分
    predictions = list(zip(stock_codes, weights))
    total_score, details = calculate_score(predictions, test_df)
    
    # 输出结果
    print("\n" + "="*70)
    print("最终测试结果")
    print("="*70)
    print(f"{'股票代码':<12} {'集成分数':<12} {'权重':<10} {'实际收益':<12} {'贡献':<12}")
    print("-"*60)
    
    for i, d in enumerate(details):
        print(f"{d['code']:<12} {stock_scores[i]:<12.4f} {d['weight']:<10.4f} {d['return']:<12.4f} {d['contribution']:<12.4f}")
    
    print("-"*60)
    print(f"{'总分':.<12} {'':.<12} {'':.<10} {'':.<12} {total_score:<12.4f}")
    print(f"权重之和: {sum(weights):.4f}")
    
    # 保存结果
    result = pd.DataFrame([{'stock_id': d['code'], 'weight': round(d['weight'], 4)} for d in details])
    result.to_csv(os.path.join(OUTPUT_DIR, 'result_final.csv'), index=False)
    print(f"\n提交文件: {os.path.join(OUTPUT_DIR, 'result_final.csv')}")
    print(result.to_string(index=False))
    
    # 保存详细结果
    with open(os.path.join(OUTPUT_DIR, 'score_report.txt'), 'w', encoding='utf-8') as f:
        f.write("沪深300选股 - 最终测试报告\n")
        f.write("="*50 + "\n\n")
        f.write(f"测试集: {TEST_PATH}\n")
        f.write(f"集成种子: {ENSEMBLE_SEEDS}\n")
        f.write(f"动态权重: 温度={TEMPERATURE}, 最低权重={MIN_WEIGHT:.0%}\n\n")
        f.write("各模型验证分数:\n")
        for i, score in enumerate(val_scores):
            f.write(f"  种子{ENSEMBLE_SEEDS[i]}: {score:.4f}\n")
        f.write(f"  平均: {np.mean(val_scores):.4f}\n\n")
        f.write("测试结果:\n")
        f.write(f"{'股票代码':<12} {'权重':<10} {'收益':<12} {'贡献':<12}\n")
        f.write("-"*50 + "\n")
        for d in details:
            f.write(f"{d['code']:<12} {d['weight']:<10.4f} {d['return']:<12.4f} {d['contribution']:<12.4f}\n")
        f.write("-"*50 + "\n")
        f.write(f"总分: {total_score:.4f}\n")
    
    print(f"\n详细报告: {os.path.join(OUTPUT_DIR, 'score_report.txt')}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
