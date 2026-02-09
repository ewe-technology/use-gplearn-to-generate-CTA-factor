import pandas as pd
import numpy as np
import numba
from numba import jit


# 自定义函数, make_function函数群
def _delta(data):
    value = np.diff(data.flatten())
    value = np.append(0, value)
    return value


def _delay(data):
    period = 2
    value = pd.Series(data.flatten()).shift(period)
    value = np.nan_to_num(value)
    return value


@numba.njit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_sum_numba(data, n):
    res = np.empty(len(data), dtype=np.float64)
    # 缓存的窗口内数据求和结果
    nobuffer_flag = True
    sum_buffer = 0
    res[0] = data[0]
    for i, x in enumerate(data[1:n], 1):
        res[i] = res[i - 1] + x
    for i, x in enumerate(data[n:], n):
        head_x = data[i - n]
        # 如果缓存结果为空，则先通过遍历求第一次结果
        if nobuffer_flag:
            nobuffer_flag = False
            sum_tick = 0
            for tick in data[1:n + 1]:
                sum_tick += tick
            res[i] = sum_tick
            # 将求和结果缓存下来
            sum_buffer = sum_tick
        else:
            # 这里的算法将计算复杂度从O(n)降低到了O(1)
            sum_buffer = sum_buffer - head_x + x
            res[i] = sum_buffer
    return res


# 左开右闭
def _ts_sum_numba(data):
    window = 10
    value = rolling_sum_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value


@numba.njit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_mean_numba(data, n):
    res = np.empty(len(data), dtype=np.float64)
    nobuffer_flag = True
    sum_buffer = 0
    res[0] = data[0]
    for i, x in enumerate(data[1:n], 1):
        res[i] = (res[i - 1] * i + x) / (i + 1)
    for i, x in enumerate(data[n:], n):
        head_x = data[i - n]
        if nobuffer_flag:
            nobuffer_flag = False
            sum_tick = 0
            for tick in data[1:n + 1]:
                sum_tick += tick
            res[i] = sum_tick / n
            sum_buffer = sum_tick
        else:
            sum_buffer = sum_buffer - head_x + x
            res[i] = sum_buffer / n
    return res


# 左开右闭
def _ts_mean_numba(data):
    # window = 10
    window = 24 * 1 * 2
    value = rolling_mean_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value


@jit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_std_numba(data, n):
    res = np.empty(len(data), dtype=np.float64)
    # 保护标准差（如果为0，标准差变为0.001）
    res[0] = 0.001
    for i, x in enumerate(data[1:n], 1):
        res[i] = np.std(data[:i + 1])
    for i, x in enumerate(data[n:], n):
        res[i] = np.std(data[i - n + 1:i + 1])
    return res


# 左开右闭
def _ts_std_numba(data):
    # window = 10
    window = 24 * 1 * 2
    value = rolling_std_numba(data.astype(np.float64), window)
    value = np.where(np.abs(value) > 0.001, value, 0.001)
    value = np.nan_to_num(value)
    return value


@numba.njit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_rank_numba(data, n):
    res = np.empty(len(data), dtype=np.float64)
    res[0] = 1
    for i, x in enumerate(data[1:n], 1):
        idx = np.argsort(data[:i + 1])
        res[i] = np.argsort(idx)[-1] + 1
    for i, x in enumerate(data[n:], n):
        idx = np.argsort(data[i - n + 1:i + 1])
        res[i] = np.argsort(idx)[-1] + 1
    return res


#@numba.njit(parallel=False, cache=True)
@numba.njit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_rank_normalized(data, n):
    """
    Calculates the normalized rolling rank (percentile) of the current value.

    Returns:
    - 0.0: Current value is the lowest in the window.
    - 1.0: Current value is the highest in the window.
    - 0.5: Current value is the median.
    """
    l = len(data)
    res = np.empty(l, dtype=np.float64)

    # Fill the first (n-1) elements with NaN or process as expanding window
    # Here we process as expanding window for safety
    for i in range(l):
        # Define window boundaries
        start_idx = i - n + 1
        if start_idx < 0:
            start_idx = 0

        # Calculate actual window size (important for the start of array)
        current_window_len = i - start_idx + 1

        # If window is size 1, rank is ambiguous (usually 0.0 or 1.0)
        if current_window_len <= 1:
            res[i] = 0.0
            continue

        current_val = data[i]
        count_smaller = 0.0

        # Count how many items in the window are smaller than current
        for j in range(start_idx, i + 1):
            if data[j] < current_val:
                count_smaller += 1.0

        # Normalize: (Rank - 1) / (N - 1)
        # In our counting method: 'count_smaller' is equivalent to 'Rank - 1'
        res[i] = count_smaller / (current_window_len - 1)

    return res


def _ts_rank_numba(data):
    # window = 10
    window = 24 * 1 * 2
    value = rolling_rank_normalized(data.astype(np.float64), window)
    # value = rolling_rank_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value


@numba.njit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_prod_numba(data, n):
    res = np.empty(len(data), dtype=np.float64)
    nobuffer_flag = True
    prod_buffer = 1
    res[0] = data[0]
    for i, x in enumerate(data[1:n], 1):
        res[i] = res[i - 1] * x
    for i, x in enumerate(data[n:], n):
        head_x = data[i - n]
        # 如果缓存结果为空，则先通过遍历求第一次结果
        if nobuffer_flag:
            nobuffer_flag = False
            prod_tick = 1
            for tick in data[1:n + 1]:
                prod_tick *= tick
            res[i] = prod_tick
            # 将乘积结果缓存下来
            prod_buffer = prod_tick
        else:
            if head_x == 0:  # pop出的元素为0
                prod_buffer = 1
                for j, y in enumerate(data[i - n + 1:i + 1], i - n + 1):
                    prod_buffer *= y
            else:  # pop出的元素不为0
                prod_buffer /= head_x
                prod_buffer *= x
            res[i] = prod_buffer
    return res


# 左开右闭
def _ts_prod_numba(data):
    window = 10
    value = rolling_prod_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value


@numba.njit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_min_numba(data, n):
    res = np.empty(len(data), dtype=np.float64)
    res[0] = data[0]
    for i, x in enumerate(data[1:n], 1):
        res[i] = x if x < res[i - 1] else res[i - 1]
    for i, x in enumerate(data[n:], n):
        res[i] = min(data[i - n + 1:i + 1])
    return res


# 左开右闭
# 可以像_ts_rank那样用单调队列或者最小堆，但似乎没有这个快
def _ts_min_numba(data):
    # window = 10
    window = 24 * 1 * 2
    value = rolling_min_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value


@numba.njit(numba.float64[:](numba.float64[:], numba.int64), cache=True)
def rolling_max_numba(data, n):
    res = np.empty(len(data), dtype=np.float64)
    res[0] = data[0]
    for i, x in enumerate(data[1:n], 1):
        res[i] = x if x > res[i - 1] else res[i - 1]
    for i, x in enumerate(data[n:], n):
        res[i] = max(data[i - n + 1:i + 1])
    return res


# 左开右闭
def _ts_max_numba(data):
    # window = 10
    window = 24 * 1 * 2
    value = rolling_max_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value


def _ts_scale_numba(data):
    value_mean = _ts_mean_numba(data)
    value_std = _ts_std_numba(data)
    value = (data - value_mean) / value_std
    value = np.where(value > 5, 5, value)
    value = np.where(value < -5, -5, value)
    value = np.nan_to_num(value)
    return value


# 复杂度O(data.shape[0] + window)
@numba.njit(numba.int64[:](numba.float64[:], numba.int64), cache=True)
def rolling_argmax_numba(data, n):
    """
    leetcode239 单调队列
    复杂度 O(N + n)，N为样本数量

    :param data:
    :param n: 回测窗口大小
    :return:
    """
    res = np.empty(len(data), dtype=np.int64)
    head = 0
    tail = 0
    que_idx = np.empty(len(data), dtype=np.int64)
    for i, x in enumerate(data[:n]):
        while tail > 0 and data[que_idx[tail - 1]] < x:
            tail -= 1
        que_idx[tail] = i
        tail += 1
        res[i] = que_idx[0] + 1
    for i, x in enumerate(data[n:], n):
        if que_idx[head] <= i - n:
            head += 1
        while tail > head and data[que_idx[tail - 1]] < x:
            tail -= 1
        que_idx[tail] = i
        tail += 1
        res[i] = que_idx[head] - i + n
    return res


def _ts_argmax_numba(data):
    window = 10
    value = rolling_argmax_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value


# 复杂度O(data.shape[0] + window)
@numba.njit(numba.int64[:](numba.float64[:], numba.int64), cache=True)
def rolling_argmin_numba(data, n):
    res = np.empty(len(data), dtype=np.int64)
    head = 0
    tail = 0
    que_idx = np.empty(len(data), dtype=np.int64)
    for i, x in enumerate(data[:n]):
        while tail > 0 and data[que_idx[tail - 1]] > x:
            tail -= 1
        que_idx[tail] = i
        tail += 1
        res[i] = que_idx[0] + 1
    for i, x in enumerate(data[n:], n):
        if que_idx[head] <= i - n:
            head += 1
        while tail > head and data[que_idx[tail - 1]] > x:
            tail -= 1
        que_idx[tail] = i
        tail += 1
        res[i] = que_idx[head] - i + n
    return res


# 左开右闭
def _ts_argmin_numba(data):
    window = 10
    value = rolling_argmin_numba(data.astype(np.float64), window)
    value = np.nan_to_num(value)
    return value