import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Mac上防止图形窗口报错

def calculate_ic(factor, future_returns):
    """
    计算每一天的IC值
    factor        : 今天的因子值（比如mom_5）
    future_returns: 未来N天的收益率
    每一天：把所有股票的因子值 和 未来收益率 算相关系数
    """
    ic_series = []

    for date in factor.index:
        f = factor.loc[date]        # 今天所有股票的因子值
        r = future_returns.loc[date] # 今天开始未来N天的收益率

        # 去掉缺失值后算相关系数
        valid = pd.concat([f, r], axis=1).dropna()
        if len(valid) < 5:          # 有效股票太少就跳过
            ic_series.append(np.nan)
            continue

        ic = valid.iloc[:, 0].corr(valid.iloc[:, 1])
        ic_series.append(ic)

    ic = pd.Series(ic_series, index=factor.index)
    ic.index = pd.to_datetime(ic.index)
    return ic

def calculate_layered_returns(factor, future_returns, n_groups=5):
    """
    分层回测：按因子值把股票分成N组，计算每组的平均收益率
    """
    group_returns = {i: [] for i in range(1, n_groups + 1)}

    for date in factor.index:
        f = factor.loc[date]
        r = future_returns.loc[date]

        valid = pd.concat([f, r], axis=1).dropna()
        if len(valid) < n_groups:
            continue

        # 按因子值从小到大分组，1=最低，5=最高
        valid.columns = ['factor', 'return']
        valid['group'] = pd.qcut(
            valid['factor'], n_groups,
            labels=range(1, n_groups + 1)
        )

        for g in range(1, n_groups + 1):
            group_data = valid[valid['group'] == g]['return']
            group_returns[g].append(group_data.mean())

    # 每组取平均
    avg_returns = {
        g: np.nanmean(returns)
        for g, returns in group_returns.items()
    }
    return avg_returns


def plot_ic(ic_series, factor_name):
    ic_series.index = pd.to_datetime(ic_series.index)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # 上图：IC时序
    axes[0].plot(ic_series.index, ic_series.values,
                 alpha=0.6, linewidth=0.8, color='steelblue')
    axes[0].axhline(y=0, color='black', linewidth=0.8)
    axes[0].axhline(y=ic_series.mean(), color='red',
                    linewidth=1.5, linestyle='--',
                    label=f'Mean = {ic_series.mean():.4f}')
    axes[0].set_title(f'{factor_name} IC Time Series')
    axes[0].set_ylabel('IC')
    axes[0].legend()

    # 下图：IC累积均值
    axes[1].plot(ic_series.index,
                 ic_series.expanding().mean(),
                 color='darkorange', linewidth=1.5)
    axes[1].axhline(y=0, color='black', linewidth=0.8)
    axes[1].set_title(f'{factor_name} Cumulative IC Mean')
    axes[1].set_ylabel('Cumulative IC Mean')

    plt.tight_layout()
    plt.savefig(f'{factor_name}_ic.png', dpi=150)
    print(f"图表已保存：{factor_name}_ic.png")
    plt.close()

def plot_layered_returns(avg_returns, factor_name):
    """
    画分层回测柱状图
    """
    groups = list(avg_returns.keys())
    returns = [avg_returns[g] * 100 for g in groups]  # 转成百分比

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#d73027', '#fc8d59', '#fee090', '#91bfdb', '#4575b4']
    bars = ax.bar(groups, returns, color=colors, edgecolor='white', width=0.6)

    ax.axhline(y=0, color='black', linewidth=0.8)
    # plot_layered_returns函数里：
    ax.set_xlabel('Group (1=Lowest, 5=Highest)')
    ax.set_ylabel('Avg Future Return (%)')
    ax.set_title(f'{factor_name} Layered Backtest')
    ax.set_xticks(groups)

    # 在每个柱子上显示数值
    for bar, val in zip(bars, returns):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.001,
                f'{val:.3f}%', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{factor_name}_layers.png', dpi=150)
    print(f"图表已保存：{factor_name}_layers.png")
    plt.close()

if __name__ == '__main__':
    # 读取数据
    prices  = pd.read_csv('prices.csv',  index_col='Date', parse_dates=True)
    returns = pd.read_csv('returns.csv', index_col='Date', parse_dates=True)

    # 重新计算因子
    from factors import calculate_factors
    returns, factors = calculate_factors(prices)

    # 计算未来5日收益率（shift(-5)表示往前移5天，拿到未来的数据）
    future_5d = (1 + returns).rolling(5).apply(lambda x: x.prod()) - 1
    future_5d = future_5d.shift(-5)  # 关键：对齐到今天的视角

    print("=" * 50)
    print("IC 分析结果")
    print("=" * 50)

    for fname, factor in factors.items():
        ic = calculate_ic(factor, future_5d)
        ic_mean = ic.mean()
        ic_std  = ic.std()
        icir    = ic_mean / ic_std  # ICIR：IC的稳定性指标

        print(f"\n{fname}:")
        print(f"  IC均值 : {ic_mean:.4f}  （>0.05算有效）")
        print(f"  IC标准差: {ic_std:.4f}")
        print(f"  ICIR   : {icir:.4f}   （>0.5算稳定）")

        # 画图
        plot_ic(ic, fname)

        # 分层回测
        avg_returns = calculate_layered_returns(factor, future_5d)
        plot_layered_returns(avg_returns, fname)

    print("\n所有图表已保存到当前目录")