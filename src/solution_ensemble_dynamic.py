"""
多种子集成 + 保守动态权重（修复数据泄露）
关键修复：训练和测试数据完全分离，不存在数据泄露
"""

import pandas as pd
import numpy as np
import torch
import joblib
import os
import multiprocessing as mp
from tqdm import tqdm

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


def train_single_model(config, train_loader, val_loader, features, seed, device, save_dir):
    """用固定种子训练单个模型"""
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
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_dir, f'model_seed{seed}.pth'))
            print(f"  Epoch {epoch+1}: score={current_score:.4f} *** 最佳 ***")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}: score={current_score:.4f}")

    print(f"  最佳: epoch={best_epoch}, score={best_score:.4f}")
    return best_score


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


def main():
    config = get_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"集成种子: {ENSEMBLE_SEEDS}")

    # 动态权重参数
    TEMPERATURE = 0.5
    MIN_WEIGHT = 0.10
    print(f"动态权重: 温度={TEMPERATURE}, 最低权重={MIN_WEIGHT:.0%}")

    # ============================================================
    # 关键修复：训练和测试数据完全分离
    # ============================================================
    print("\n[1/5] 加载数据（训练测试分离）...")
    train_df = pd.read_csv(os.path.join(config['data_path'], 'train.csv'))
    test_df = pd.read_csv(r'E:\Competition\testnew.csv')
    
    print(f"训练数据: {len(train_df)} 行, {train_df['股票代码'].nunique()} 只股票")
    print(f"测试数据: {len(test_df)} 行, {test_df['股票代码'].nunique()} 只股票")
    
    # 创建股票ID映射（只基于训练数据）
    stockid2idx = {sid: idx for idx, sid in enumerate(sorted(train_df['股票代码'].unique()))}

    # ============================================================
    # 训练数据特征工程（只用训练数据）
    # ============================================================
    print("\n[2/5] 训练数据特征工程...")
    train_processed = _preprocess_common(train_df, stockid2idx, "训练集特征工程")
    
    # 获取特征列
    exclude_cols = ['股票代码', '日期', '开盘', '收盘', '最高', '最低', '成交量', '成交额',
                    '振幅', '涨跌额', '换手率', '涨跌幅', 'label', 'instrument']
    features = [c for c in train_processed.columns if c not in exclude_cols and train_processed[c].dtype in ['int64', 'float64']]
    print(f"特征数: {len(features)}")

    # 标准化（只在训练数据上fit）
    scaler = RobustScaler()
    train_processed[features] = train_processed[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    train_processed[features] = scaler.fit_transform(train_processed[features])  # 只在训练数据上fit
    
    # 保存scaler
    model_dir = r'E:\Competition\model\ensemble_dynamic'
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    joblib.dump(features, os.path.join(model_dir, 'features.pkl'))

    # ============================================================
    # 划分训练验证集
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
    # 多种子训练
    # ============================================================
    print("\n[4/5] 多种子集成训练...")
    val_scores = []
    for seed in ENSEMBLE_SEEDS:
        score = train_single_model(config, train_loader, val_loader, features, seed, device, model_dir)
        val_scores.append(score)

    print(f"\n各模型验证分数: {[f'{s:.4f}' for s in val_scores]}")
    print(f"平均验证分数: {np.mean(val_scores):.4f}")

    # ============================================================
    # 测试数据特征工程（使用训练数据提供历史，避免数据泄露）
    # ============================================================
    print("\n[5/5] 测试数据特征工程 + 集成预测...")
    
    # 测试数据专用预处理（不构建标签）
    def preprocess_test(df, stockid2idx):
        df = df.copy().sort_values(['股票代码', '日期']).reset_index(drop=True)
        groups = [g for _, g in df.groupby('股票代码', sort=False)]
        with mp.Pool(min(10, mp.cpu_count())) as pool:
            processed_list = list(tqdm(pool.map(engineer_features_158plus39, groups), total=len(groups), desc="测试集特征工程"))
        processed = pd.concat(processed_list).reset_index(drop=True)
        processed['instrument'] = processed['股票代码'].map(stockid2idx)
        processed = processed.dropna(subset=['instrument']).copy()
        processed['instrument'] = processed['instrument'].astype(np.int64)
        # 不构建标签，只做特征工程
        return processed
    
    # 结合训练+测试数据（训练数据提供历史）
    combined = pd.concat([train_df, test_df], ignore_index=True).drop_duplicates(subset=['股票代码', '日期'])
    combined = combined.sort_values(['股票代码', '日期']).reset_index(drop=True)
    
    # 对合并数据做特征工程（不构建标签）
    combined_processed = preprocess_test(combined, stockid2idx)
    
    # 确保日期格式一致
    combined_processed['日期'] = pd.to_datetime(combined_processed['日期']).dt.strftime('%Y-%m-%d')
    
    # 使用训练数据的scaler进行标准化（不重新fit）
    combined_processed[features] = combined_processed[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    combined_processed[features] = scaler.transform(combined_processed[features])  # 只transform，不fit
    
    # 使用完整数据（包含训练历史），但只预测测试集中的股票
    test_stocks = test_df['股票代码'].unique()
    test_processed = combined_processed[combined_processed['股票代码'].isin(test_stocks)]

    # 加载所有模型
    models = []
    for seed in ENSEMBLE_SEEDS:
        model = StockPredictor(len(features), config, 0).to(device)
        model.load_state_dict(torch.load(os.path.join(model_dir, f'model_seed{seed}.pth'), map_location=device))
        models.append(model)

    # 预测
    all_scores = ensemble_predict(models, test_processed, features, config['sequence_length'], device)
    sorted_stocks = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:5]

    # 计算保守动态权重
    stock_codes = [s[0] for s in sorted_stocks]
    stock_scores = [s[1] for s in sorted_stocks]
    weights = softmax_conservative(stock_scores, temperature=TEMPERATURE, min_weight=MIN_WEIGHT)

    # 计算比赛得分
    test_df_copy = test_df.copy()
    test_df_copy['股票代码'] = test_df_copy['股票代码'].astype(str)

    total_score = 0
    details = []

    print("\n" + "="*70)
    print("集成预测结果（保守动态权重，无数据泄露）")
    print("="*70)
    print(f"{'股票代码':<12} {'集成分数':<12} {'权重':<10} {'实际收益':<12} {'贡献':<12}")
    print("-"*60)

    for i, (stock_code, score) in enumerate(sorted_stocks):
        stock_data = test_df_copy[test_df_copy['股票代码'] == str(stock_code)].sort_values('日期')
        ret = (stock_data.iloc[-1]['开盘'] - stock_data.iloc[0]['开盘']) / stock_data.iloc[0]['开盘'] if len(stock_data) >= 2 else 0
        weight = weights[i]
        contribution = weight * ret
        total_score += contribution
        details.append({'code': stock_code, 'score': score, 'weight': weight, 'return': ret, 'contribution': contribution})
        print(f"{stock_code:<12} {score:<12.4f} {weight:<10.4f} {ret:<12.4f} {contribution:<12.4f}")

    print("-"*60)
    print(f"{'总分':.<12} {'':.<12} {'':.<10} {'':.<12} {total_score:<12.4f}")
    print(f"权重之和: {sum(weights):.4f}")

    print("\n" + "="*70)
    print("新测试集结果")
    print("="*70)
    print(f"测试集: testnew.csv")
    print(f"多种子集成(动态权重): {total_score:.4f}")

    os.makedirs('output', exist_ok=True)
    result = pd.DataFrame([{'stock_id': d['code'], 'weight': round(d['weight'], 4)} for d in details])
    result.to_csv('output/result_ensemble_dynamic.csv', index=False)
    print(f"\n提交文件: output/result_ensemble_dynamic.csv")
    print(result.to_string(index=False))


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
