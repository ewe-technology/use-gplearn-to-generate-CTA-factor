import numpy as np

class factors:

    def __init__(self):
        ""

    def high_low_estimator(self, high, low, window):
        """
        Estimates volatility using Parkinson's method
        :param high: a series of high prices
        :param low: a series of low prices
        :param window: length of the rolling estimation window
        :return: volatility estimate
        """
        log_high_low = np.log(high / low)
        volatility = log_high_low.rolling(window=window).mean() / np.sqrt(8. / np.pi)
        return volatility

    def calculate_price_density(self, df, period=14):
        """
        Calculates Price Density based on the formula:
        Sum(High - Low) / (Max(High) - Min(Low))

        Args:
            df (pd.DataFrame): DataFrame containing 'High' and 'Low' columns.
            period (int): The lookback window 'n'.

        Returns:
            pd.Series: The Price Density values.
        """

        # 1. Numerator: Sum of individual candle ranges (High - Low) over 'n' periods
        # This represents the total path traveled.
        numerator = (df['High'] - df['Low']).rolling(window=period).sum()

        # 2. Denominator: The absolute range of the lookback window
        # Max(High) over 'n' periods - Min(Low) over 'n' periods
        highest_high = df['High'].rolling(window=period).max()
        lowest_low = df['Low'].rolling(window=period).min()
        denominator = highest_high - lowest_low

        # 3. Calculate Density
        # We replace 0 with NaN in the denominator to avoid DivisionByZero errors
        # (though rare, it can happen if price is flat for 'n' periods).
        price_density = numerator / denominator.replace(0, np.nan)

        return price_density

    def efficiency_ratio(self, close_series, period=14):
        """
        Calculates Kaufman's Efficiency Ratio (ER).

        Formula:
            ER = Net_Price_Change / Sum_of_Absolute_Price_Changes

        Args:
            close_series (pd.Series): Series of closing prices.
            period (int): The lookback window.

        Returns:
            pd.Series: ER values bounded between 0.0 (inefficient) and 1.0 (efficient).
        """
        # 1. Calculate the 'Signal' (Net Change over the period)
        # Absolute difference between Price_now and Price_N_periods_ago
        change = close_series.diff(period).abs()

        # 2. Calculate the 'Noise' (Sum of individual changes)
        # Absolute difference between Price_now and Price_prev (1-period change)
        volatility = close_series.diff(1).abs()
        # Sum these 1-period changes over the lookback window
        sum_of_changes = volatility.rolling(window=period).sum()

        # 3. Calculate ER
        er = change / sum_of_changes

        return er