import pandas as pd
import numpy as np

def calculate_returns(prices):
    """
    计算每日收益率
    pct_change() 就是 (今天 - 昨天) / 昨天
    """
    return prices.pct_change()

def calculate_factors(prices):
    """
    计算三个动量因子 + 一个波动率因子
    """
    returns = calculate_returns(prices)
    factors = {}

    # 短期动量：过去5日复利收益率
    # rolling(5) 表示用滚动窗口，每次取连续5天
    # prod() 表示连乘，实现复利计算
    factors['mom_5'] = (
        (1 + returns).rolling(5).apply(lambda x: x.prod()) - 1
    )

    # 中期动量：过去20日
    factors['mom_20'] = (
        (1 + returns).rolling(20).apply(lambda x: x.prod()) - 1
    )

    # 长期动量：过去60日
    factors['mom_60'] = (
        (1 + returns).rolling(60).apply(lambda x: x.prod()) - 1
    )

    # 波动率因子：过去20日收益率的标准差
    # 标准差越大，说明这只股票价格波动越剧烈，风险越高
    factors['volatility_20'] = returns.rolling(20).std()

    return returns, factors

def preview_factors(factors):
    """
    打印每个因子的基本统计信息
    """
    for name, factor_df in factors.items():
        print(f"\n因子：{name}")
        print(f"  均值：{factor_df.mean().mean():.4f}")
        print(f"  标准差：{factor_df.std().mean():.4f}")
        print(f"  缺失值比例：{factor_df.isna().mean().mean():.2%}")

if __name__ == '__main__':
    # 读取上一步保存的数据
    prices = pd.read_csv('prices.csv', index_col='Date', parse_dates=True)
    print(f"读取数据成功，形状：{prices.shape}")

    # 计算收益率和因子
    returns, factors = calculate_factors(prices)

    # 预览结果
    preview_factors(factors)

    # 看一下mom_5的样子
    print("\nmom_5 因子预览（最后5行，前3只股票）：")
    print(factors['mom_5'].tail().iloc[:, :3].round(4))

    # 保存
    returns.to_csv('returns.csv')
    print("\n收益率数据已保存到 returns.csv")