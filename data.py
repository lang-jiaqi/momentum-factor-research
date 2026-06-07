import yfinance as yf
import pandas as pd


# 标普500成分股列表，直接从维基百科读取
def get_sp500_tickers():
    # 用30只有代表性的标普500成分股代替
    # 涵盖科技、金融、消费、医疗等不同行业
    tickers = [
        # 科技
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA',
        'META', 'TSLA', 'AVGO', 'ORCL', 'AMD',
        # 金融
        'JPM', 'BAC', 'WFC', 'GS', 'MS',
        # 消费
        'WMT', 'HD', 'MCD', 'NKE', 'SBUX',
        # 医疗
        'JNJ', 'UNH', 'PFE', 'ABBV', 'MRK',
        # 工业/能源
        'XOM', 'CVX', 'CAT', 'BA', 'GE'
    ]
    return tickers

# 下载价格数据
def download_prices(tickers, start='2018-01-01', end='2024-12-31'):
    print(f"开始下载 {len(tickers)} 只股票数据...")

    # yfinance支持批量下载，比一只只下快很多
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True  # 自动做除权复权处理
    )

    # 我们只需要收盘价
    prices = raw['Close']

    print(f"下载完成！数据形状：{prices.shape}")
    print(f"时间范围：{prices.index[0].date()} 到 {prices.index[-1].date()}")

    return prices


# 数据清洗
def clean_prices(prices):
    # 删除缺失值超过10%的股票（可能是中途上市或退市的）
    threshold = len(prices) * 0.9
    prices = prices.dropna(axis=1, thresh=threshold)

    # 剩余缺失值用前一天的价格填充
    prices = prices.ffill()

    print(f"清洗后剩余股票数量：{prices.shape[1]}")
    return prices


if __name__ == '__main__':
    # 第一次运行先只下载20只，确认没问题再下全部
    tickers = get_sp500_tickers()
    print(f"标普500共 {len(tickers)} 只股票")
    print(f"前5个ticker：{tickers[:5]}")

    # 先测试20只
    test_prices = download_prices(tickers[:20])
    test_prices = clean_prices(test_prices)

    print("\n数据预览：")
    print(test_prices.tail())

    # 保存到本地，下次直接读取不用重新下载
    test_prices.to_csv('prices.csv')
    print("\n数据已保存到 prices.csv")