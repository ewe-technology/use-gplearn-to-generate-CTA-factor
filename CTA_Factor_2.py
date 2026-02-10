# 此处根据gplearn和自编的backtest回测文件尝试了因子的生成。
import numpy as np
import pandas as pd
from PIL.features import features

from Data import DataLoader
from gplearn.functions import make_function
from toolkit.backtest import BackTester
from toolkit.DataProcess import load_timing_data
from toolkit.setupGPlearn import gp_save_factor, my_gplearn, my_gplearn_transf, gplearn_ex, \
    calculate_structural_population
import os
if not os.path.exists('./result/factor/'):
    os.makedirs('./result/factor/')

from sklearn.preprocessing import StandardScaler
import talib as ta
import graphviz
import Rolling_Func
import Plotting
from factors import *

import numba
from numba import jit
import logging
import datetime


def setup_logger(name, log_file, level):
    """To setup as many loggers as you want. """

    formatter = logging.Formatter('%(asctime)s:%(name)s:%(levelname)s:%(message)s')

    #  handler = logging.FileHandler(log_file, mode='a')

    handler = logging.FileHandler(log_file, mode='w')
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger


def get_Month_Day():
    log_str = ''
    month = datetime.datetime.utcnow().month
    day = datetime.datetime.utcnow().day
    if month < 10:
        log_str += '0' + str(month)
    else:
        log_str += str(month)

    if day < 10:
        log_str += '0' + str(day)
    else:
        log_str += str(day)

    return log_str

def score_func_basic(y, y_pred, sample_weight):  # 因子评价指标
    try:
        _ = bt.run_(factor=y_pred)
        factor_ret = _['annualized_mean']/_['max_drawdown'] if _['max_drawdown'] != 0 else 0 # 可以把max_drawdown换成annualized_std
    except:
        factor_ret = 0
   # return np.exp(factor_ret)
    return factor_ret

class SymbolicTestor(BackTester): # 回测的设定
    def init(self):
        self.params = {'factor': pd.Series}

    @BackTester.process_strategy
    def run_(self, *args, **kwargs) -> dict[str: int]:
        factor = np.array(self.params['factor'])
        long_cond = factor > 0
        short_cond = factor < 0
        self.backtest_env['signal'] = np.where(long_cond, 1, np.where(short_cond, -1, np.nan))
        self.construct_position_(keep_raw=True, max_holding_period=1200, take_profit=None, stop_loss=None)


def ema_atr(values, n):
    """
    EMA's ATR
    """
    return values.ewm(alpha=2 / (n + 1), adjust=False).mean()

def atr(df, n=5):
    data = df.copy()
    high = data['High']
    low = data['Low']
    close = data['Close']
    data['tr0'] = abs(high - low)
    data['tr1'] = abs(high - close.shift())
    data['tr2'] = abs(low - close.shift())
    tr = data[['tr0', 'tr1', 'tr2']].max(axis=1)
    atr = ema_atr(tr, n)
    return atr


def get_kdj(high, low, close, fastk_period=9, slowk_period=3, slowd_period=3):
    """
    Calculates KDJ using standard talib.STOCH.

    Standard KDJ parameters are usually 9, 3, 3.
    """
    # 1. Calculate K and D using talib.STOCH
    # matype=0 is Simple Moving Average (SMA), which is standard for KDJ
    k, d = ta.STOCH(
        high,
        low,
        close,
        fastk_period=fastk_period,
        slowk_period=slowk_period,
        slowk_matype=0,
        slowd_period=slowd_period,
        slowd_matype=0
    )

    # 2. Calculate J
    # Formula: J = 3*K - 2*D
    j = 3 * k - 2 * d

    # Handle NaNs (optional, but good for cleanliness)
    # j = np.nan_to_num(j, nan=np.nan)

    return j

def basic_features(df_kline):

    f_ = factors()

    '''Basic Features: Price'''
    df_kline['ema'] = ta.EMA(df_kline['Close'], 6)
    df_kline['price_div'] = df_kline['Close'] - df_kline['ema']
    df_kline.drop(['ema'], axis=1, inplace=True)
    df_kline['MACD'], df_kline['MACD_signal'], df_kline['MACD_hist'] = ta.MACD(df_kline['Close'],
                                                                               fastperiod=12,
                                                                               slowperiod=26,
                                                                               signalperiod=9)
    df_kline.drop(['MACD', 'MACD_signal'], axis=1, inplace=True)
    df_kline['ER'] = f_.efficiency_ratio(df_kline['Close'], period=24 * 1 * 2)

    '''Basic Features: Market Metrics'''
    oi_ma = 24 * 1 * 2
    # Notional Z (How much Money is in the system?)
    noi_mean = df_kline['oi_value'].rolling(window=oi_ma).mean()
    noi_std = df_kline['oi_value'].rolling(window=oi_ma).std()
    df_kline['noi_z'] = (df_kline['oi_value'] - noi_mean) / noi_std
    # Token OI Z (How many People/Contracts are in the system?)
    oi_mean = df_kline['oi'].rolling(window=oi_ma).mean()
    oi_std = df_kline['oi'].rolling(window=oi_ma).std()
    df_kline['oi_z'] = (df_kline['oi'] - oi_mean) / oi_std

    # 2. THE FACTOR: Valuation Gap
    # Positive = Money is High, Participation is Low (Expensive/Hollow)
    # Negative = Money is Low, Participation is High (Cheap/Crowded)
    df_kline['val_gap'] = df_kline['noi_z'] - df_kline['oi_z']

    bb_p1 = 1.0
    oi_ma = 24 * 1 * 2
    df_kline['oi_bb_u1'] = ta.EMA(df_kline['oi'], oi_ma) + bb_p1 * df_kline['oi'].rolling(oi_ma).std()
    df_kline['oi_bb_d1'] = ta.EMA(df_kline['oi'], oi_ma) - bb_p1 * df_kline['oi'].rolling(oi_ma).std()
    df_kline['oi_ma'] = ta.EMA(df_kline['oi'], oi_ma)
    df_kline['oi_above_d1'] = np.where(df_kline['oi'] > df_kline['oi_bb_d1'], 1, 0)
    df_kline['oi_div'] = df_kline['oi'] - df_kline['oi_ma']
    df_kline.drop(['oi_bb_u1', 'oi_bb_d1', 'oi_ma'], axis=1, inplace=True)

    '''Basic Features: Volume'''
    df_kline['taker_sell_volume'] = df_kline['Volume'] - df_kline['taker_buy_volume']
    df_kline['CVD'] = (df_kline['taker_buy_volume'] - df_kline['taker_sell_volume']).cumsum()
    # df_kline['OBV'] = (np.where(df_kline['Close'] > df_kline['Close'].shift(1), df_kline['Volume'],
    #                         np.where(df_kline['Close'] < df_kline['Close'].shift(1), - df_kline['Volume'], 0))).cumsum()

    # df_kline.to_hdf(f'{Symb}_Kline_FE.h5', 'df', mode='w', complevel=9, complib='blosc')

    return df_kline

if __name__ == '__main__':

    log_str = get_Month_Day()
    _logger = setup_logger('cta_2', f'CTA_Factor_2_{log_str}.log', logging.INFO)
    _logger.info(f"Right now (UTC): {datetime.datetime.utcnow()}. The logs have been created.")

    # 函数集
    delta = make_function(function=Rolling_Func._delta, name='delta', arity=1)
    ts_rank = make_function(function=Rolling_Func._ts_rank_numba, name='ts_rank', arity=1)
    ts_mean = make_function(function=Rolling_Func._ts_mean_numba, name='ts_mean', arity=1)
    ts_std = make_function(function=Rolling_Func._ts_std_numba, name='ts_std', arity=1)
    ts_min = make_function(function=Rolling_Func._ts_min_numba, name='ts_min', arity=1)
    ts_max = make_function(function=Rolling_Func._ts_max_numba, name='ts_max', arity=1)

    function_set = ['add', 'sub', 'mul', 'div', 'sqrt', 'log',  # 用于构建和进化公式使用的函数集
                    'abs', 'neg', 'inv', 'max', 'min', delta, ts_rank,
                    ts_mean, ts_std, ts_min, ts_max
                    # 'if', 'gtpn', 'andpn', 'orpn', 'ltpn', 'gtp', 'andp', 'orp', 'ltp', 'gtn', 'andn', 'orn', 'ltn', 'delayy', 'delta', 'signedpower', 'decayl', 'stdd', 'rankk'
                    ]  # 最后一行是自己的函数，目前不用自己函数效果更好

    Symb = 'ETHUSDT'
    dl = DataLoader()
    df_kline = dl.load_data(Symb)

    '''Basic Features'''
    df_kline = basic_features(df_kline)

    train_size = int(len(df_kline) * 0.7)
    train_data = df_kline.iloc[:train_size]
    test_data = df_kline.iloc[train_size:]
   # test_data.to_hdf(f'{Symb}_test_data_FE.h5', 'df', mode='w', complevel=9, complib='blosc')

    train_data.loc[:,'y'] = np.log(train_data['Open'].shift(-2)/train_data['Open'].shift(-1))
    train_data.dropna(inplace = True)

    '''X, y Split'''
    label_cols = ['y']
    feature_names = list(train_data.columns)
    feature_cols = list(set(feature_names) - set(label_cols))
    y_train = train_data[label_cols].copy()
    X_train = train_data[feature_cols].copy()

    X_test = test_data[feature_cols].copy()

    '''GA Factor Mining, Factor Backtesting'''
    # 回测环境（适应度函数）
    comm = [0/10000, 0/10000] # 买卖费率
    bt = SymbolicTestor(train_data, transact_base='Open',commissions=(comm[0],comm[1])) # 加载数据，根据Close成交,comm是买-卖

    X_train.drop(columns = ['Close', 'High', 'Low', 'Open'], inplace = True)
    X_test.drop(columns=['Close', 'High', 'Low', 'Open'], inplace=True)
    use_feature_names = list(X_train.columns)

    for iter_ in range(0, 1):

        # 生成因子
        factor_num = 1 # 因子编号f
        n_comp = 5
        pop_num_ = calculate_structural_population(len(feature_cols), binary_ops=6, unary_ops=11, init_depth=(1, 3), safety_factor=2)
        my_cmodel_gp = my_gplearn_transf(function_set, score_func_basic, pop_num=pop_num_, n_comp=n_comp, random_state=42, feature_names=use_feature_names) # 可以通过换random_state来生成不同因子

        '''
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        '''

        X_train_scaled = X_train
        X_test_scaled = X_test

        # my_cmodel_gp.fit(train_data[feature_names].values, train_data.loc[:,'y'].values)
        my_cmodel_gp.fit(X_train_scaled.values, y_train.values.ravel())
        print(my_cmodel_gp)
        _logger.info(my_cmodel_gp)
        _logger.info("\n")

        X_test_gp  = my_cmodel_gp.transform(X_test)

        for i in range(0, n_comp):
            best_program = my_cmodel_gp._best_programs[i]
            new_feature = best_program.execute(X_test.values)
            bt_test = SymbolicTestor(test_data, transact_base='Open',commissions=(comm[0],comm[1])) # 加载数据，根据Close成交,comm是买-卖
            bt_test.run_(factor=new_feature)
            md = bt_test.summary()
            md.out_stats.to_clipboard()
            print(md.out_stats)
            md.plot_(comm=comm, show_bool=True)

            dot_data = best_program.export_graphviz()
            graph = graphviz.Source(dot_data)

            graph.render(f'CTA_alpha_factor_{i}', format='png', cleanup=True)
            print("\nGraphviz tree data generated (uncomment graph.render lines to save image).")

        # 3. Plotting
        history = pd.DataFrame(my_cmodel_gp.run_details_)
        print(history)
        print("Best Fitness: ")
        print(history['best_fitness'])
        Plotting.plot_history(history)

    print("complete!!")