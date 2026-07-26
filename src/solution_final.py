"""
沪深300选股 - 最终优化版
核心改进：
1. 标签：使用风险调整收益（Sharpe-like）
2. 损失函数：对负收益施加更大惩罚
3. 特征：减少噪声特征，保留核心特征
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler
from tqdm import tqdm
import os
import json
import joblib
import random
import math
import multiprocessing as mp
from typing import Dict, Optional, Tuple, List

try:
    import talib
except ImportError:
    print("请安装TA-Lib: pip install TA-Lib")
    raise


# ============================================================
# 配置
# ============================================================
def get_config(debug=False):
    sequence_length = 60
    feature_num = '158+39_final'
    config = {
        'sequence_length': sequence_length,
        'd_model': 128,
        'nhead': 4,
        'num_layers': 2,
        'dim_feedforward': 256,
        'batch_size': 8,
        'num_epochs': 80,
        'learning_rate': 1e-4,
        'weight_decay': 1e-3,
        'dropout': 0.3,
        'feature_num': feature_num,
        'max_grad_norm': 1.0,
        'warmup_epochs': 5,
        'min_lr': 1e-6,
        'output_dir': f'./model/{sequence_length}_{feature_num}',
        'data_path': './data',
        # 新增：负收益惩罚系数
        'negative_penalty': 2.0,
    }
    if debug:
        print("=== 调试模式 ===")
        config.update({
            'num_epochs': 3,
            'd_model': 64,
            'num_layers': 1,
            'dim_feedforward': 128,
        })
    return config


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


# ============================================================
# 特征工程（只保留核心特征，去掉可能引入噪声的增强特征）
# ============================================================
def engineer_features_39(df):
    """计算39个技术指标特征"""
    df = df.copy()
    open_ = df['开盘'].astype(float)
    high = df['最高'].astype(float)
    low = df['最低'].astype(float)
    close = df['收盘'].astype(float)
    volume = df['成交量'].astype(float)

    df['sma_5'] = talib.SMA(close, timeperiod=5)
    df['sma_20'] = talib.SMA(close, timeperiod=20)
    df['ema_12'] = talib.EMA(close, timeperiod=12)
    df['ema_26'] = talib.EMA(close, timeperiod=26)
    df['ema_60'] = talib.EMA(close, timeperiod=60)

    macd_line, macd_signal_line, _ = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    df['macd'] = macd_line
    df['macd_signal'] = macd_signal_line
    df['rsi'] = talib.RSI(close, timeperiod=14)
    df['kdj_k'], df['kdj_d'] = talib.STOCH(high, low, close, fastk_period=9, slowk_period=3, slowd_period=3)
    df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']

    df['boll_mid'], df['boll_upper'], df['boll_lower'] = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0)
    df['boll_std'] = (df['boll_upper'] - df['boll_mid']) / 2
    df.drop(columns=['boll_upper', 'boll_lower'], inplace=True)

    df['atr_14'] = talib.ATR(high, low, close, timeperiod=14)
    df['obv'] = talib.OBV(close, volume)
    df['volume_change'] = volume.pct_change()
    df['volume_ma_5'] = talib.SMA(volume, timeperiod=5)
    df['volume_ma_20'] = talib.SMA(volume, timeperiod=20)
    df['volume_ratio'] = df['volume_ma_5'] / (df['volume_ma_20'] + 1e-12)

    df['return_1'] = close.pct_change(1)
    df['return_5'] = close.pct_change(5)
    df['return_10'] = close.pct_change(10)
    df['volatility_10'] = df['return_1'].rolling(10).std()
    df['volatility_20'] = df['return_1'].rolling(20).std()

    df['high_low_spread'] = high - low
    df['open_close_spread'] = open_ - close
    df['high_close_spread'] = high - close
    df['low_close_spread'] = low - close

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df


def engineer_features_158(df):
    """计算158个Alpha特征"""
    df = df.copy()
    open_ = df['开盘'].astype(float)
    high = df['最高'].astype(float)
    low = df['最低'].astype(float)
    close = df['收盘'].astype(float)
    volume = df['成交量'].astype(float)
    vwap = df['成交额'] / (volume + 1e-12)

    features = []
    feature_names = []

    features.extend([
        (close - open_) / (open_ + 1e-12),
        (high - low) / (open_ + 1e-12),
        (close - open_) / (high - low + 1e-12),
        (high - pd.concat([open_, close], axis=1).max(axis=1)) / (open_ + 1e-12),
        (high - pd.concat([open_, close], axis=1).max(axis=1)) / (high - low + 1e-12),
        (pd.concat([open_, close], axis=1).min(axis=1) - low) / (open_ + 1e-12),
        (pd.concat([open_, close], axis=1).min(axis=1) - low) / (high - low + 1e-12),
        (2 * close - high - low) / (open_ + 1e-12),
        (2 * close - high - low) / (high - low + 1e-12)
    ])
    feature_names.extend(['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2'])

    features.extend([open_ / (close + 1e-12), high / (close + 1e-12), low / (close + 1e-12), vwap / (close + 1e-12)])
    feature_names.extend(['OPEN0', 'HIGH0', 'LOW0', 'VWAP0'])

    windows = [5, 10, 20, 30, 60]
    for w in windows:
        features.append(close.shift(w) / (close + 1e-12))
        feature_names.append(f'ROC{w}')

    for w in windows:
        features.append(talib.SMA(close, timeperiod=w) / (close + 1e-12))
        feature_names.append(f'MA{w}')

    for w in windows:
        features.append(talib.STDDEV(close, timeperiod=w) / (close + 1e-12))
        feature_names.append(f'STD{w}')

    for w in windows:
        slope = talib.LINEARREG_SLOPE(close, timeperiod=w)
        features.append(slope / (close + 1e-12))
        feature_names.append(f'BETA{w}')
        time_period_series = pd.Series(range(w), index=close.index[:w])
        rolling_corr = close.rolling(w).corr(time_period_series)
        features.append(rolling_corr**2)
        feature_names.append(f'RSQR{w}')
        intercept = talib.LINEARREG_INTERCEPT(close, timeperiod=w)
        predicted = slope * (w - 1) + intercept
        features.append((close - predicted) / (close + 1e-12))
        feature_names.append(f'RESI{w}')

    for w in windows:
        features.append(talib.MAX(high, timeperiod=w) / (close + 1e-12))
        feature_names.append(f'MAX{w}')
    for w in windows:
        features.append(talib.MIN(low, timeperiod=w) / (close + 1e-12))
        feature_names.append(f'MIN{w}')

    for w in windows:
        features.append(close.rolling(w).quantile(0.8) / (close + 1e-12))
        feature_names.append(f'QTLU{w}')
    for w in windows:
        features.append(close.rolling(w).quantile(0.2) / (close + 1e-12))
        feature_names.append(f'QTLD{w}')

    for w in windows:
        features.append(close.rolling(w).rank(pct=True))
        feature_names.append(f'RANK{w}')

    for w in windows:
        min_low = low.rolling(w).min()
        max_high = high.rolling(w).max()
        features.append((close - min_low) / (max_high - min_low + 1e-12))
        feature_names.append(f'RSV{w}')

    for w in windows:
        features.append(high.rolling(w).apply(np.argmax, raw=True) / w)
        feature_names.append(f'IMAX{w}')
    for w in windows:
        features.append(low.rolling(w).apply(np.argmin, raw=True) / w)
        feature_names.append(f'IMIN{w}')
    for w in windows:
        imax = high.rolling(w).apply(np.argmax, raw=True)
        imin = low.rolling(w).apply(np.argmin, raw=True)
        features.append((imax - imin) / w)
        feature_names.append(f'IMXD{w}')

    log_volume = np.log(volume + 1)
    for w in windows:
        features.append(talib.CORREL(close, log_volume, timeperiod=w))
        feature_names.append(f'CORR{w}')

    close_ret = close / close.shift(1)
    volume_ret = volume / (volume.shift(1) + 1e-12)
    log_volume_ret = np.log(volume_ret + 1)
    for w in windows:
        corr_df = pd.concat([close_ret, log_volume_ret], axis=1).fillna(0)
        features.append(talib.CORREL(corr_df.iloc[:, 0], corr_df.iloc[:, 1], timeperiod=w))
        feature_names.append(f'CORD{w}')

    close_diff_pos = (close > close.shift(1))
    close_diff_neg = (close < close.shift(1))
    for w in windows:
        features.append(close_diff_pos.rolling(w).mean())
        feature_names.append(f'CNTP{w}')
    for w in windows:
        features.append(close_diff_neg.rolling(w).mean())
        feature_names.append(f'CNTN{w}')
    for w in windows:
        features.append(close_diff_pos.rolling(w).mean() - close_diff_neg.rolling(w).mean())
        feature_names.append(f'CNTD{w}')

    close_diff_abs = (close - close.shift(1)).abs()
    close_diff_up = (close - close.shift(1)).clip(lower=0)
    close_diff_down = -(close - close.shift(1)).clip(upper=0)
    for w in windows:
        features.append(close_diff_up.rolling(w).sum() / (close_diff_abs.rolling(w).sum() + 1e-12))
        feature_names.append(f'SUMP{w}')
    for w in windows:
        features.append(close_diff_down.rolling(w).sum() / (close_diff_abs.rolling(w).sum() + 1e-12))
        feature_names.append(f'SUMN{w}')
    for w in windows:
        features.append((close_diff_up.rolling(w).sum() - close_diff_down.rolling(w).sum()) / (close_diff_abs.rolling(w).sum() + 1e-12))
        feature_names.append(f'SUMD{w}')

    for w in windows:
        features.append(talib.SMA(volume, timeperiod=w) / (volume + 1e-12))
        feature_names.append(f'VMA{w}')
    for w in windows:
        features.append(talib.STDDEV(volume, timeperiod=w) / (volume + 1e-12))
        feature_names.append(f'VSTD{w}')

    vol_weighted_ret = (close / close.shift(1) - 1).abs() * volume
    for w in windows:
        features.append(vol_weighted_ret.rolling(w).std() / (vol_weighted_ret.rolling(w).mean() + 1e-12))
        feature_names.append(f'WVMA{w}')

    volume_diff_abs = (volume - volume.shift(1)).abs()
    volume_diff_up = (volume - volume.shift(1)).clip(lower=0)
    volume_diff_down = -(volume - volume.shift(1)).clip(upper=0)
    for w in windows:
        features.append(volume_diff_up.rolling(w).sum() / (volume_diff_abs.rolling(w).sum() + 1e-12))
        feature_names.append(f'VSUMP{w}')
    for w in windows:
        features.append(volume_diff_down.rolling(w).sum() / (volume_diff_abs.rolling(w).sum() + 1e-12))
        feature_names.append(f'VSUMN{w}')
    for w in windows:
        features.append((volume_diff_up.rolling(w).sum() - volume_diff_down.rolling(w).sum()) / (volume_diff_abs.rolling(w).sum() + 1e-12))
        feature_names.append(f'VSUMD{w}')

    feature_df = pd.concat(features, axis=1)
    feature_df.columns = feature_names
    df = pd.concat([df, feature_df], axis=1)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df


def engineer_features_158plus39(df):
    """合并158+39特征"""
    df_158 = engineer_features_158(df)
    df_39 = engineer_features_39(df)
    feature_cols_39 = [
        'sma_5', 'sma_20', 'ema_12', 'ema_26', 'rsi', 'macd', 'macd_signal',
        'volume_change', 'obv', 'volume_ma_5', 'volume_ma_20', 'volume_ratio',
        'kdj_k', 'kdj_d', 'kdj_j', 'boll_mid', 'boll_std', 'atr_14', 'ema_60',
        'volatility_10', 'volatility_20', 'return_1', 'return_5', 'return_10',
        'high_low_spread', 'open_close_spread', 'high_close_spread', 'low_close_spread'
    ]
    feature_cols_39_exist = [c for c in feature_cols_39 if c in df_39.columns]
    df_final = pd.concat([df_158, df_39[feature_cols_39_exist]], axis=1)
    df_final = df_final.loc[:, ~df_final.columns.duplicated()]
    df_final.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_final.fillna(0, inplace=True)
    return df_final


# ============================================================
# 数据集构建（新标签：风险调整收益）
# ============================================================
def _build_risk_adjusted_label(processed):
    """
    构建风险调整收益标签
    标签 = 5日收益率 - λ × 波动率
    这样模型会倾向于选择收益稳定、波动小的股票
    """
    processed = processed.copy()
    
    # 计算5日收益率
    processed['open_t1'] = processed.groupby('股票代码')['开盘'].shift(-1)
    processed['open_t5'] = processed.groupby('股票代码')['开盘'].shift(-5)
    processed = processed[processed['open_t1'] > 1e-4]
    processed['return_5d'] = (processed['open_t5'] - processed['open_t1']) / (processed['open_t1'] + 1e-12)
    
    # 计算历史波动率（20日）
    processed['vol_20d'] = processed.groupby('股票代码')['涨跌幅'].transform(lambda x: x.rolling(20).std())
    
    # 风险调整收益 = 收益 - 0.5 × 波动率
    # 惩罚高波动率股票
    processed['label'] = processed['return_5d'] - 0.5 * processed['vol_20d'].fillna(0) / 100
    
    processed = processed.dropna(subset=['label'])
    processed.drop(columns=['open_t1', 'open_t5', 'return_5d', 'vol_20d'], inplace=True, errors='ignore')
    return processed


def _preprocess_common(df, stockid2idx, desc):
    df = df.copy()
    df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
    print(f"正在使用多进程进行{desc}...")
    groups = [group for _, group in df.groupby('股票代码', sort=False)]
    num_processes = min(10, mp.cpu_count())
    with mp.Pool(processes=num_processes) as pool:
        processed_list = list(tqdm(pool.map(engineer_features_158plus39, groups), total=len(groups), desc=desc))
    processed = pd.concat(processed_list).reset_index(drop=True)
    processed['instrument'] = processed['股票代码'].map(stockid2idx)
    processed = processed.dropna(subset=['instrument']).copy()
    processed['instrument'] = processed['instrument'].astype(np.int64)
    processed = _build_risk_adjusted_label(processed)
    return processed


def split_train_val_by_last_month(df, sequence_length):
    df = df.copy()
    df['日期'] = pd.to_datetime(df['日期'])
    df = df.sort_values(['日期', '股票代码']).reset_index(drop=True)
    last_date = df['日期'].max()
    val_start = (last_date - pd.DateOffset(months=2)).normalize()
    val_context_start = val_start - pd.tseries.offsets.BDay(sequence_length - 1)
    train_df = df[df['日期'] < val_start].copy()
    val_df = df[df['日期'] >= val_context_start].copy()
    train_df['日期'] = train_df['日期'].dt.strftime('%Y-%m-%d')
    val_df['日期'] = val_df['日期'].dt.strftime('%Y-%m-%d')
    return train_df, val_df, val_start


def create_ranking_dataset_vectorized(data, features, sequence_length, min_window_end_date=None):
    print("正在创建数据集...")
    data = data.copy()
    data.rename(columns={'日期': 'datetime'}, inplace=True)
    data['datetime'] = pd.to_datetime(data['datetime'])
    data = data.sort_values(['instrument', 'datetime']).reset_index(drop=True)
    data = data.dropna(subset=['label'])

    all_windows = []
    print("Step 1: 为每只股票生成滑动窗口...")
    for stock_code, group in tqdm(data.groupby('instrument'), desc="Processing stocks"):
        if len(group) < sequence_length:
            continue
        feature_values = group[features].values.astype(np.float32)
        labels = group['label'].values.astype(np.float32)
        dates = group['datetime'].values
        dates_day = group['datetime'].values.astype('datetime64[D]')
        n = len(group)
        for i in range(n - sequence_length + 1):
            end_idx = i + sequence_length - 1
            if end_idx + 5 >= n:
                continue
            future_dates = dates_day[end_idx + 1:end_idx + 6]
            future_diffs = np.diff(future_dates).astype(np.int64)
            if not np.all(future_diffs == 1):
                continue
            seq = feature_values[i:i + sequence_length]
            target = labels[end_idx]
            end_date = dates[end_idx]
            all_windows.append((end_date, stock_code, seq, target))

    print("Step 2: 按日期聚合窗口...")
    window_df = pd.DataFrame(all_windows, columns=['date', 'stock_code', 'seq', 'target'])
    sequences, targets, stock_indices = [], [], []

    if min_window_end_date is not None:
        min_window_end_date = pd.to_datetime(min_window_end_date)

    print("Step 3: 构建每日样本...")
    for date, group in tqdm(window_df.groupby('date'), desc="Aggregating"):
        if min_window_end_date is not None and pd.to_datetime(date) < min_window_end_date:
            continue
        if len(group) < 10:
            continue
        day_seqs = np.stack(group['seq'].values)
        day_targets = group['target'].values
        day_stocks = group['stock_code'].tolist()
        sequences.append(day_seqs)
        targets.append(day_targets)
        stock_indices.append(day_stocks)

    print(f"成功创建 {len(sequences)} 个样本")
    return sequences, targets, stock_indices


# ============================================================
# 数据集类
# ============================================================
class StockDataset(Dataset):
    def __init__(self, sequences, targets, stock_indices):
        self.sequences = sequences
        self.targets = targets
        self.stock_indices = stock_indices

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {
            'sequences': torch.FloatTensor(np.array(self.sequences[idx], copy=True)),
            'targets': torch.FloatTensor(np.array(self.targets[idx], copy=True)),
            'stock_indices': torch.LongTensor(np.array(self.stock_indices[idx], copy=True))
        }


def collate_fn(batch):
    sequences = [item['sequences'] for item in batch]
    targets = [item['targets'] for item in batch]
    stock_indices = [item['stock_indices'] for item in batch]
    max_stocks = max(seq.size(0) for seq in sequences)
    padded_sequences, padded_targets, padded_stock_indices, masks = [], [], [], []

    for seq, tgt, stock_idx in zip(sequences, targets, stock_indices):
        num_stocks = seq.size(0)
        if num_stocks < max_stocks:
            pad_size = max_stocks - num_stocks
            seq = torch.cat([seq, torch.zeros(pad_size, seq.size(1), seq.size(2))], dim=0)
            tgt = torch.cat([tgt, torch.zeros(pad_size)], dim=0)
            stock_idx = torch.cat([stock_idx, torch.zeros(pad_size, dtype=torch.long)], dim=0)
        mask = torch.ones(max_stocks)
        mask[num_stocks:] = 0
        padded_sequences.append(seq)
        padded_targets.append(tgt)
        padded_stock_indices.append(stock_idx)
        masks.append(mask)

    return {
        'sequences': torch.stack(padded_sequences),
        'targets': torch.stack(padded_targets),
        'stock_indices': torch.stack(padded_stock_indices),
        'masks': torch.stack(masks)
    }


# ============================================================
# 模型
# ============================================================
class StockPredictor(nn.Module):
    def __init__(self, input_dim, config, num_stocks):
        super().__init__()
        self.config = config
        
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, config['d_model']),
            nn.LayerNorm(config['d_model']),
            nn.GELU(),
            nn.Dropout(config['dropout'])
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['d_model'],
            nhead=config['nhead'],
            dim_feedforward=config['dim_feedforward'],
            dropout=config['dropout'],
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])
        
        self.feature_attention = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            nn.Tanh(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'], 1)
        )
        
        self.gate = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            nn.Sigmoid()
        )
        
        self.predictor = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.LayerNorm(config['d_model'] // 2),
            nn.GELU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'] // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, src):
        batch_size, num_stocks, seq_len, feature_dim = src.size()
        x = src.view(batch_size * num_stocks, seq_len, feature_dim)
        x = self.input_proj(x)
        x = self.transformer(x)
        
        attn_weights = F.softmax(self.feature_attention(x), dim=1)
        context = torch.sum(x * attn_weights, dim=1)
        gate = self.gate(context)
        x = context * gate
        
        predictions = self.predictor(x).squeeze(-1)
        return predictions.view(batch_size, num_stocks)


# ============================================================
# 自定义损失函数：对负收益施加更大惩罚
# ============================================================
class AsymmetricLoss(nn.Module):
    """
    非对称损失函数
    - 对正预测正确：正常惩罚
    - 对负预测错误（预测涨实际跌）：施加更大惩罚
    """
    def __init__(self, negative_penalty=2.0):
        super().__init__()
        self.negative_penalty = negative_penalty
    
    def forward(self, y_pred, y_true, masks):
        # 计算逐元素损失
        diff = y_pred - y_true
        
        # 对于实际为负收益的样本，施加更大惩罚
        # 如果预测为正但实际为负，惩罚更大
        penalty = torch.where(
            (y_pred > 0) & (y_true < 0),  # 预测涨但实际跌
            self.negative_penalty,
            1.0
        )
        
        # 加权MSE
        loss = (penalty * diff ** 2 * masks).sum() / masks.sum().clamp(min=1)
        return loss


# ============================================================
# 评估指标
# ============================================================
def calculate_metrics(y_pred, y_true, masks, k=5):
    batch_size = y_pred.size(0)
    pred_sums, max_sums, random_sums = [], [], []

    for i in range(batch_size):
        mask = masks[i]
        valid_indices = mask.nonzero().squeeze()
        if valid_indices.numel() < k:
            continue
        valid_pred = y_pred[i][valid_indices]
        valid_true = y_true[i][valid_indices]
        _, pred_idx = torch.topk(valid_pred, k)
        _, true_idx = torch.topk(valid_true, k)
        pred_sums.append(valid_true[pred_idx].sum().item())
        max_sums.append(valid_true[true_idx].sum().item())
        random_sums.append(k * valid_true.mean().item())

    metrics = {
        'pred_return_sum': np.mean(pred_sums) if pred_sums else 0,
        'max_return_sum': np.mean(max_sums) if max_sums else 0,
        'random_return_sum': np.mean(random_sums) if random_sums else 0,
    }
    if max_sums:
        denom = np.mean(max_sums) - np.mean(random_sums)
        metrics['final_score'] = (np.mean(pred_sums) - np.mean(random_sums)) / (denom + 1e-12) if abs(denom) > 1e-6 else 0
    else:
        metrics['final_score'] = 0
    return metrics


# ============================================================
# 训练
# ============================================================
def train_epoch(model, dataloader, criterion, optimizer, device, config):
    model.train()
    total_loss, num_batches = 0, 0
    optimizer.zero_grad()

    for batch in tqdm(dataloader, desc="Training"):
        sequences = batch['sequences'].to(device)
        targets = batch['targets'].to(device)
        masks = batch['masks'].to(device)
        outputs = model(sequences)
        masked_outputs = outputs * masks
        masked_targets = targets * masks

        loss = criterion(masked_outputs, masked_targets, masks)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, total_metrics, num_batches = 0, {}, 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        sequences = batch['sequences'].to(device)
        targets = batch['targets'].to(device)
        masks = batch['masks'].to(device)
        outputs = model(sequences)
        masked_outputs = outputs * masks
        masked_targets = targets * masks

        loss = criterion(masked_outputs, masked_targets, masks)
        total_loss += loss.item()

        metrics = calculate_metrics(masked_outputs, masked_targets, masks)
        for k, v in metrics.items():
            total_metrics[k] = total_metrics.get(k, 0) + v
        num_batches += 1

    for k in total_metrics:
        total_metrics[k] /= max(num_batches, 1)
    return total_loss / max(num_batches, 1), total_metrics


# ============================================================
# 主函数
# ============================================================
def main(debug=False):
    config = get_config(debug=debug)
    set_seed(42)
    os.makedirs(config['output_dir'], exist_ok=True)
    with open(os.path.join(config['output_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    full_df = pd.read_csv(os.path.join(config['data_path'], 'train.csv'))
    
    if debug:
        stocks = full_df['股票代码'].unique()[:10]
        full_df = full_df[full_df['股票代码'].isin(stocks)]
        print(f"调试模式: 使用 {len(stocks)} 只股票")
    
    train_df, val_df, val_start = split_train_val_by_last_month(full_df, config['sequence_length'])
    stockid2idx = {sid: idx for idx, sid in enumerate(sorted(full_df['股票代码'].unique()))}

    # 2. 特征工程
    print("\n[2/7] 特征工程...")
    train_data = _preprocess_common(train_df, stockid2idx, "特征工程(训练)")
    val_data = _preprocess_common(val_df, stockid2idx, "特征工程(验证)")

    # 3. 获取特征列
    print("\n[3/7] 获取特征列...")
    exclude_cols = ['instrument', '股票代码', '日期', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌额', '换手率', '涨跌幅', 'label']
    features = [c for c in train_data.columns if c not in exclude_cols and train_data[c].dtype in ['int64', 'float64', 'int32', 'float32']]
    print(f"特征数: {len(features)}")

    # 4. 标准化
    print("\n[4/7] 特征标准化...")
    scaler = RobustScaler()
    train_data[features] = train_data[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    val_data[features] = val_data[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    train_data[features] = scaler.fit_transform(train_data[features])
    val_data[features] = scaler.transform(val_data[features])
    joblib.dump(scaler, os.path.join(config['output_dir'], 'scaler.pkl'))
    joblib.dump(features, os.path.join(config['output_dir'], 'features.pkl'))

    # 5. 创建数据集
    print("\n[5/7] 创建数据集...")
    train_seq, train_tgt, train_idx = create_ranking_dataset_vectorized(train_data, features, config['sequence_length'])
    val_seq, val_tgt, val_idx = create_ranking_dataset_vectorized(val_data, features, config['sequence_length'], min_window_end_date=val_start.strftime('%Y-%m-%d'))

    train_loader = DataLoader(StockDataset(train_seq, train_tgt, train_idx), config['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(StockDataset(val_seq, val_tgt, val_idx), config['batch_size'], shuffle=False, collate_fn=collate_fn)

    # 6. 模型
    print("\n[6/7] 初始化模型...")
    model = StockPredictor(len(features), config, len(stockid2idx)).to(device)
    print(f"参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # 7. 训练
    print("\n[7/7] 开始训练...")
    criterion = AsymmetricLoss(negative_penalty=config['negative_penalty'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])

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
        print(f"\n{'='*60}\nEpoch {epoch+1}/{total_epochs}\n{'='*60}")
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, config)
        print(f"Train Loss: {train_loss:.4f}")
        eval_loss, eval_metrics = evaluate(model, val_loader, criterion, device)
        print(f"Eval Loss: {eval_loss:.4f}")
        for k, v in eval_metrics.items():
            print(f"  {k}: {v:.4f}")

        scheduler.step()
        current_score = eval_metrics.get('final_score', 0)
        if current_score > best_score:
            best_score, best_epoch, patience_counter = current_score, epoch + 1, 0
            torch.save(model.state_dict(), os.path.join(config['output_dir'], 'best_model.pth'))
            print(f"*** 保存最佳模型 - final_score: {best_score:.4f} ***")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"\n训练完成! 最佳Epoch: {best_epoch}, 最佳Score: {best_score:.4f}")
    with open(os.path.join(config['output_dir'], 'final_score.txt'), 'w') as f:
        f.write(f"Best epoch: {best_epoch}\nBest final_score: {best_score:.6f}\n")
    return best_score


if __name__ == "__main__":
    import sys
    mp.set_start_method('spawn', force=True)
    debug_mode = '--debug' in sys.argv
    main(debug=debug_mode)
