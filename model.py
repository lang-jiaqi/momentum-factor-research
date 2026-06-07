import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

from factors import calculate_factors

def prepare_data(prices):
    """
    把因子和预测目标整理成模型可以用的格式
    """
    returns, factors = calculate_factors(prices)

    # 计算未来5天收益率（预测目标）
    future_5d = (1 + returns).rolling(5).apply(lambda x: x.prod()) - 1
    future_5d = future_5d.shift(-5)

    # 把四个因子拼成一张大表
    # stack()把宽表变成长表，每一行是"某天某只股票"
    X_list = []
    y_list = []

    for date in prices.index[60:-5]:  # 跳过开头缺失值和结尾无未来数据
        # 今天所有股票的四个因子值
        row = pd.DataFrame({
            'mom_5':         factors['mom_5'].loc[date],
            'mom_20':        factors['mom_20'].loc[date],
            'mom_60':        factors['mom_60'].loc[date],
            'volatility_20': factors['volatility_20'].loc[date],
        })

        # 今天所有股票的未来5天收益率
        target = future_5d.loc[date]

        # 去掉缺失值
        valid = row.join(target.rename('future_return')).dropna()

        if len(valid) < 5:
            continue

        X_list.append(valid[['mom_5', 'mom_20', 'mom_60', 'volatility_20']])
        y_list.append(valid['future_return'])

    X = pd.concat(X_list)
    y = pd.concat(y_list)

    return X, y, prices.index[60:-5]

def run_model(prices):
    """
    用时序交叉验证训练Ridge模型，评估预测效果
    """
    X, y, dates = prepare_data(prices)

    # 标准化：把所有因子缩放到同一尺度
    # 原因：mom_5的值是0.01级别，volatility是0.02级别
    # 不标准化的话模型会偏向数值大的因子
    scaler = StandardScaler()

    # 时序交叉验证，分5折
    tscv = TimeSeriesSplit(n_splits=5)

    model = Ridge(alpha=1.0)  # alpha是正则化强度，越大权重越小

    ic_scores = []      # 每折的IC
    feature_weights = []  # 每折学到的权重

    print("开始时序交叉验证...")
    print("=" * 50)

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # 标准化（只用训练集的均值和标准差）
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # 训练模型
        model.fit(X_train_scaled, y_train)

        # 预测
        y_pred = model.predict(X_test_scaled)

        # 计算IC（预测值和实际值的相关系数）
        ic = np.corrcoef(y_pred, y_test)[0, 1]
        ic_scores.append(ic)

        # 记录权重
        feature_weights.append(model.coef_)

        print(f"第{fold+1}折  |  "
              f"训练集大小: {len(X_train)}  |  "
              f"测试集大小: {len(X_test)}  |  "
              f"IC: {ic:.4f}")

    print("=" * 50)
    print(f"平均IC: {np.mean(ic_scores):.4f}")
    print(f"IC标准差: {np.std(ic_scores):.4f}")
    print(f"ICIR: {np.mean(ic_scores)/np.std(ic_scores):.4f}")

    return ic_scores, feature_weights

def plot_results(ic_scores, feature_weights):
    """
    画两张图：
    1. 每折的IC对比
    2. 每个因子的平均权重
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：每折IC
    axes[0].bar(range(1, len(ic_scores)+1), ic_scores,
                color='steelblue', edgecolor='white')
    axes[0].axhline(y=np.mean(ic_scores), color='red',
                    linestyle='--', linewidth=1.5,
                    label=f'Mean IC = {np.mean(ic_scores):.4f}')
    axes[0].axhline(y=0, color='black', linewidth=0.8)
    axes[0].set_title('IC by Fold (Time Series CV)')
    axes[0].set_xlabel('Fold')
    axes[0].set_ylabel('IC')
    axes[0].legend()
    axes[0].set_xticks(range(1, len(ic_scores)+1))

    # 右图：因子权重
    avg_weights = np.mean(feature_weights, axis=0)
    feature_names = ['mom_5', 'mom_20', 'mom_60', 'volatility_20']
    colors = ['#d73027' if w < 0 else '#4575b4' for w in avg_weights]

    axes[1].bar(feature_names, avg_weights,
                color=colors, edgecolor='white')
    axes[1].axhline(y=0, color='black', linewidth=0.8)
    axes[1].set_title('Average Feature Weights')
    axes[1].set_xlabel('Factor')
    axes[1].set_ylabel('Weight')

    plt.tight_layout()
    plt.savefig('model_results.png', dpi=150)
    print("\n图表已保存：model_results.png")
    plt.close()

if __name__ == '__main__':
    prices = pd.read_csv('prices.csv',
                         index_col='Date', parse_dates=True)
    print(f"读取数据成功，形状：{prices.shape}")

    ic_scores, feature_weights = run_model(prices)
    plot_results(ic_scores, feature_weights)