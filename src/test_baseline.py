"""
基准代码测试脚本 - 使用testnew.csv
"""

import os
import multiprocessing as mp
import joblib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import sys
sys.path.insert(0, r'E:\Competition\baseline\code\src')

from config import config
from model import StockTransformer
from utils import engineer_features_158plus39

def main():
    # 配置
    MODEL_DIR = r'E:\Competition\baseline\model\60_158+39'
    TEST_PATH = r'E:\Competition\testnew.csv'
    TRAIN_PATH = r'E:\Competition\data\train.csv'
    OUTPUT_PATH = r'E:\Competition\output\result_baseline_newtest.csv'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"模型: {MODEL_DIR}")
    print(f"测试集: {TEST_PATH}")
    
    # 加载数据
    print("\n[1/4] 加载数据...")
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    print(f"训练数据: {len(train_df)} 行")
    print(f"测试数据: {len(test_df)} 行, {test_df['股票代码'].nunique()} 只股票")
    
    # 加载模型和scaler
    print("\n[2/4] 加载模型...")
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    
    # 获取股票映射
    all_stock_ids = train_df['股票代码'].unique()
    stockid2idx = {sid: idx for idx, sid in enumerate(sorted(all_stock_ids))}
    num_stocks = len(stockid2idx)
    
    # 加载模型
    model = StockTransformer(input_dim=197, config=config, num_stocks=num_stocks)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'best_model.pth'), map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    # 特征工程
    print("\n[3/4] 特征工程...")
    combined = pd.concat([train_df, test_df], ignore_index=True).drop_duplicates(subset=['股票代码', '日期'])
    combined = combined.sort_values(['股票代码', '日期']).reset_index(drop=True)
    
    groups = [g for _, g in combined.groupby('股票代码', sort=False)]
    with mp.Pool(min(10, mp.cpu_count())) as pool:
        processed_list = list(tqdm(pool.map(engineer_features_158plus39, groups), total=len(groups), desc="特征工程"))
    processed = pd.concat(processed_list).reset_index(drop=True)
    
    # 添加instrument列（股票索引）
    processed['instrument'] = processed['股票代码'].map(stockid2idx)
    processed = processed.dropna(subset=['instrument'])
    processed['instrument'] = processed['instrument'].astype(int)
    
    # 标准化（使用训练时的特征列）
    # 从基准代码的feature_columns_map获取
    feature_cols = [
        'instrument', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌额', '换手率', '涨跌幅',
        'KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2',
        'OPEN0', 'HIGH0', 'LOW0', 'VWAP0',
        'ROC5', 'ROC10', 'ROC20', 'ROC30', 'ROC60',
        'MA5', 'MA10', 'MA20', 'MA30', 'MA60',
        'STD5', 'STD10', 'STD20', 'STD30', 'STD60',
        'BETA5', 'BETA10', 'BETA20', 'BETA30', 'BETA60',
        'RSQR5', 'RSQR10', 'RSQR20', 'RSQR30', 'RSQR60',
        'RESI5', 'RESI10', 'RESI20', 'RESI30', 'RESI60',
        'MAX5', 'MAX10', 'MAX20', 'MAX30', 'MAX60',
        'MIN5', 'MIN10', 'MIN20', 'MIN30', 'MIN60',
        'QTLU5', 'QTLU10', 'QTLU20', 'QTLU30', 'QTLU60',
        'QTLD5', 'QTLD10', 'QTLD20', 'QTLD30', 'QTLD60',
        'RANK5', 'RANK10', 'RANK20', 'RANK30', 'RANK60',
        'RSV5', 'RSV10', 'RSV20', 'RSV30', 'RSV60',
        'IMAX5', 'IMAX10', 'IMAX20', 'IMAX30', 'IMAX60',
        'IMIN5', 'IMIN10', 'IMIN20', 'IMIN30', 'IMIN60',
        'IMXD5', 'IMXD10', 'IMXD20', 'IMXD30', 'IMXD60',
        'CORR5', 'CORR10', 'CORR20', 'CORR30', 'CORR60',
        'CORD5', 'CORD10', 'CORD20', 'CORD30', 'CORD60',
        'CNTP5', 'CNTP10', 'CNTP20', 'CNTP30', 'CNTP60',
        'CNTN5', 'CNTN10', 'CNTN20', 'CNTN30', 'CNTN60',
        'CNTD5', 'CNTD10', 'CNTD20', 'CNTD30', 'CNTD60',
        'SUMP5', 'SUMP10', 'SUMP20', 'SUMP30', 'SUMP60',
        'SUMN5', 'SUMN10', 'SUMN20', 'SUMN30', 'SUMN60',
        'SUMD5', 'SUMD10', 'SUMD20', 'SUMD30', 'SUMD60',
        'VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60',
        'VSTD5', 'VSTD10', 'VSTD20', 'VSTD30', 'VSTD60',
        'WVMA5', 'WVMA10', 'WVMA20', 'WVMA30', 'WVMA60',
        'VSUMP5', 'VSUMP10', 'VSUMP20', 'VSUMP30', 'VSUMP60',
        'VSUMN5', 'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN60',
        'VSUMD5', 'VSUMD10', 'VSUMD20', 'VSUMD30', 'VSUMD60',
        'sma_5', 'sma_20', 'ema_12', 'ema_26', 'rsi', 'macd', 'macd_signal',
        'volume_change', 'obv', 'volume_ma_5', 'volume_ma_20', 'volume_ratio',
        'kdj_k', 'kdj_d', 'kdj_j', 'boll_mid', 'boll_std', 'atr_14', 'ema_60',
        'volatility_10', 'volatility_20', 'return_1', 'return_5', 'return_10',
        'high_low_spread', 'open_close_spread', 'high_close_spread', 'low_close_spread'
    ]
    processed[feature_cols] = processed[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    processed[feature_cols] = scaler.transform(processed[feature_cols])
    
    # 预测
    print("\n[4/4] 预测...")
    test_stocks = test_df['股票代码'].unique()
    sequence_length = config['sequence_length']
    
    # 为每只股票预测分数
    stock_scores = {}
    for stock_code in tqdm(test_stocks, desc="预测"):
        stock_data = processed[processed['股票代码'] == stock_code].sort_values('日期')
        if len(stock_data) >= sequence_length:
            seq = stock_data.tail(sequence_length)[feature_cols].values
            if not np.isnan(seq).any():
                seq_tensor = torch.FloatTensor(seq).unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    score = model(seq_tensor).item()
                stock_scores[stock_code] = score
    
    # 选Top5
    sorted_stocks = sorted(stock_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    
    # 计算比赛得分
    test_df_copy = test_df.copy()
    test_df_copy['股票代码'] = test_df_copy['股票代码'].astype(str)
    
    total_score = 0
    details = []
    
    print("\n" + "="*60)
    print("基准代码预测结果（testnew.csv）")
    print("="*60)
    print(f"{'股票代码':<12} {'预测分数':<12} {'实际收益':<12} {'贡献':<12}")
    print("-"*50)
    
    for stock_code, score in sorted_stocks:
        stock_data = test_df_copy[test_df_copy['股票代码'] == str(stock_code)].sort_values('日期')
        ret = (stock_data.iloc[-1]['开盘'] - stock_data.iloc[0]['开盘']) / stock_data.iloc[0]['开盘'] if len(stock_data) >= 2 else 0
        weight = 0.2
        contribution = weight * ret
        total_score += contribution
        details.append({'code': stock_code, 'score': score, 'return': ret, 'weight': weight, 'contribution': contribution})
        print(f"{stock_code:<12} {score:<12.4f} {ret:<12.4f} {contribution:<12.4f}")
    
    print("-"*50)
    print(f"{'总分':.<12} {'':.<12} {'':.<12} {total_score:<12.4f}")
    
    # 保存结果
    os.makedirs('output', exist_ok=True)
    result = pd.DataFrame([{'stock_id': d['code'], 'weight': d['weight']} for d in details])
    result.to_csv(OUTPUT_PATH, index=False)
    print(f"\n提交文件: {OUTPUT_PATH}")
    print(result.to_string(index=False))
    
    return total_score


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
