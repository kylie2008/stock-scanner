import akshare as ak
import pandas as pd
import numpy as np
import talib as ta
import requests
from datetime import datetime
import os

# 从GitHub Secrets读取配置，不要明文写密码
STOCK_LIST = os.environ.get("STOCK_LIST").split(",")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# 指标参数和你的Pine脚本完全一致
FAST_EMA_LEN = 13
SLOW_EMA_LEN = 34
MIDDLE_SMA_LEN = 20
KDJ_LEN = 9
YELLOW_J_THRESHOLD = 100
BLUE_J_THRESHOLD = 0
WHITE_ATR_LEN = 14
WHITE_SHOCK_DIST = 2.0
WHITE_MATURE_DIST = 0.5
WHITE_CONT_DIST = 0.5
WHITE_SHOCK_ATR = 1.25
WHITE_GAP_ATR = 0.25
WHITE_LOW_LOOKBACK = 20
WHITE_MIN_BEAR_BARS = 12
WHITE_DRAWDOWN_LOOKBACK = 34
WHITE_DRAWDOWN_ATR = 4.5
WHITE_BLUE_WINDOW = 12

# 缓存上次信号，避免重复推送
last_signals = {}

def send_telegram_msg(text):
    """推送消息到Telegram"""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text}
    try:
        requests.post(url, json=payload, timeout=15)
    except Exception as e:
        print(f"推送失败: {e}")

def calc_kdj(df, length):
    """复刻Pine Script的KDJ算法"""
    low_min = ta.MIN(df['low'], timeperiod=length)
    high_max = ta.MAX(df['high'], timeperiod=length)
    rsv = np.where(high_max - low_min == 0, 50, 100 * (df['close'] - low_min) / (high_max - low_min))
    
    k = np.zeros_like(rsv)
    d = np.zeros_like(rsv)
    k[0] = 50
    d[0] = 50
    for i in range(1, len(rsv)):
        k[i] = (2 * k[i-1] + rsv[i]) / 3
        d[i] = (2 * d[i-1] + k[i]) / 3
    j = 3 * k - 2 * d
    return k, d, j

def get_stock_signal(code):
    """单只股票计算买卖信号"""
    try:
        # 获取日线前复权数据
        df = ak.stock_zh_a_hist(symbol=code, period="daily", adjust="qfq")
        if df.empty or len(df) < 120:
            return None, None
        df = df.reset_index(drop=True)
        close = df['收盘'].values
        open_p = df['开盘'].values
        high = df['最高'].values
        low = df['最低'].values
        
        # 1. 计算EMA彩带
        fast_ema = ta.EMA(close, FAST_EMA_LEN)
        slow_ema = ta.EMA(close, SLOW_EMA_LEN)
        mid_sma = ta.SMA(close, MIDDLE_SMA_LEN)
        is_bull_ribbon = fast_ema >= slow_ema
        is_bear_ribbon = ~is_bull_ribbon
        
        # 2. KDJ计算
        k_val, d_val, j_val = calc_kdj(df, KDJ_LEN)
        yellow_k = j_val > YELLOW_J_THRESHOLD
        blue_k = j_val < BLUE_J_THRESHOLD
        
        # 3. 白K逻辑
        white_atr = ta.ATR(high, low, close, WHITE_ATR_LEN)
        ribbon_lower = np.minimum(fast_ema, slow_ema)
        ribbon_dist_atr = (ribbon_lower - close) / white_atr
        bear_context = is_bear_ribbon & (fast_ema < np.roll(fast_ema,1)) & (slow_ema <= np.roll(slow_ema,1)) & (close < fast_ema) & (close < slow_ema)
        
        # 阶段新低
        prev_stage_low = ta.MIN(low, WHITE_LOW_LOOKBACK)
        fresh_stage_low = low < np.roll(prev_stage_low,1)
        close_drop_atr = (np.roll(close,1) - close) / white_atr
        bearish_shock = (close < open_p) & (close < np.roll(close,1)) & (close_drop_atr >= WHITE_SHOCK_ATR)
        gap_down = (close < np.roll(close,1)) & (open_p < np.roll(low,1) - WHITE_GAP_ATR * white_atr)
        white_shock_start = bearish_shock | gap_down
        
        deep_below_shock = close < (ribbon_lower - WHITE_SHOCK_DIST * white_atr)
        deep_below_mature = close < (ribbon_lower - WHITE_MATURE_DIST * white_atr)
        deep_below_cont = close < (ribbon_lower - WHITE_CONT_DIST * white_atr)
        
        bear_bars = ta.BARSINCE(~is_bear_ribbon)
        recent_high = ta.MAX(high, WHITE_DRAWDOWN_LOOKBACK)
        drawdown_atr = (recent_high - close) / white_atr
        bars_since_blue = ta.BARSINCE(blue_k)
        recent_blue = (bars_since_blue <= WHITE_BLUE_WINDOW) & (~np.isnan(bars_since_blue))
        mature_selloff = (bear_bars >= WHITE_MIN_BEAR_BARS) & (drawdown_atr >= WHITE_DRAWDOWN_ATR) & recent_blue
        
        shock_route = deep_below_shock & white_shock_start
        mature_route = deep_below_mature & mature_selloff
        white_start = bear_context & fresh_stage_low & (shock_route | mature_route)
        
        raw_white_k = np.zeros_like(close, dtype=bool)
        raw_white_k[0] = False
        for i in range(1, len(close)):
            cont = raw_white_k[i-1] & bear_context[i] & deep_below_cont[i] & (close[i] < close[i-1]) & (low[i] <= low[i-1])
            raw_white_k[i] = white_start[i] | cont
        white_k = raw_white_k & ~yellow_k & ~blue_k
        
        # 4. 买卖点核心逻辑（严格收盘确认，和你TV告警完全一致）
        cond_bw = blue_k | white_k
        cond_yellow = yellow_k
        
        # 取蓝白K高点、黄K低点
        ref_bw_high = np.where(cond_bw, high, np.nan)
        ref_yellow_low = np.where(cond_yellow, low, np.nan)
        active_bw = pd.Series(ref_bw_high).fillna(method='ffill').values
        active_yellow = pd.Series(ref_yellow_low).fillna(method='ffill').values
        
        # 买点：阳线收盘突破蓝白K高点
        buy_signal = (close > open_p) & (close > active_bw)
        # 卖点：阴线收盘跌破黄K低点
        sell_signal = (close < open_p) & (close < active_yellow)
        
        # 取最新收盘信号
        latest_buy = buy_signal[-1]
        latest_sell = sell_signal[-1]
        return latest_buy, latest_sell
    except Exception as e:
        print(f"股票{code}计算异常: {e}")
        return None, None

def main():
    global last_signals
    print(f"扫描开始: {datetime.now()}")
    for code in STOCK_LIST:
        code = code.strip()
        buy, sell = get_stock_signal(code)
        if buy is True:
            if last_signals.get(code) != 'buy':
                msg = f"📈【买点触发】{code}\n阳线收盘站稳蓝/白K高点，收盘确认有效"
                send_telegram_msg(msg)
                last_signals[code] = 'buy'
        elif sell is True:
            if last_signals.get(code) != 'sell':
                msg = f"📉【卖点触发】{code}\n阴线收盘跌破黄K低点，收盘确认有效"
                send_telegram_msg(msg)
                last_signals[code] = 'sell'
        else:
            last_signals[code] = None
    print("扫描完成")

if __name__ == "__main__":
    main()
