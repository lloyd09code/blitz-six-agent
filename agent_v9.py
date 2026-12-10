from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ==========================================
# 1. CONFIGURATION
# ==========================================
DRY_RUN = True  # Sécurité : reste sur les données publiques et simulation locale sans clé API

ORIGINAL_10 = (
    "INJ/USDT:USDT", "BNB/USDT:USDT", "XRP/USDT:USDT", "BTC/USDT:USDT", "ETH/USDT:USDT",
    "SOL/USDT:USDT", "ADA/USDT:USDT", "DOGE/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
)
EXTRA_10 = (
    "LTC/USDT:USDT", "DOT/USDT:USDT", "SUI/USDT:USDT", "NEAR/USDT:USDT", "BCH/USDT:USDT",
    "ATOM/USDT:USDT", "ARB/USDT:USDT", "OP/USDT:USDT", "APT/USDT:USDT", "TRX/USDT:USDT",
)
INITIAL_BALANCE = 10_000.0
CACHE_DIR = Path("data_cache")
TF_MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}


@dataclass(frozen=True)
class Sleeve:
    name: str
    mode: str                       # "breakout" ou "mean_reversion"
    tf: str
    donchian: int = 20
    ema_fast: int = 50
    ema_slow: int = 200
    htf_filter: bool = False        # tendance 1h (EMA fast/slow)
    h4_filter: bool = True          # confirmation tendance 4h (EMA fast/slow)
    min_vol_ratio: float = 1.15
    min_adx: float = 18.0
    max_adx: float = 0.0
    min_body_ratio: float = 0.40
    max_ext_atr: float = 2.2
    sl_atr: float = 2.0
    tp1_r: float = 1.5
    tp1_close_pct: float = 0.35
    be_trigger_r: float = 1.0
    be_buffer_pct: float = 0.0008
    trail_start_r: float = 1.5
    trail_atr: float = 2.8
    max_hold_h: float = 72.0
    risk_pct: float = 0.008
    max_cost_r: float = 0.16
    quality_boost: float = 1.30
    # Biais directionnel selon la tendance de fond 4h + momentum
    bull_long_mult: float = 1.15
    bull_short_mult: float = 0.70
    bear_short_mult: float = 1.25
    bear_long_mult: float = 0.65
    block_counter_trend: bool = False


DEFAULT_SLEEVES = (
    Sleeve(
        "H1", mode="breakout", tf="1h", donchian=20, htf_filter=False, h4_filter=True,
        min_vol_ratio=1.15, min_adx=18.0, min_body_ratio=0.45, max_ext_atr=2.2,
        sl_atr=2.0, tp1_r=1.5, tp1_close_pct=0.30, be_trigger_r=1.0,
        trail_start_r=1.4, trail_atr=2.9, max_hold_h=84.0,
        risk_pct=0.0110, max_cost_r=0.15, quality_boost=1.35,
        bull_long_mult=1.20, bull_short_mult=0.65,
        bear_short_mult=1.30, bear_long_mult=0.60,
    ),
    Sleeve(
        "M15", mode="breakout", tf="15m", donchian=36, htf_filter=True, h4_filter=True,
        min_vol_ratio=1.30, min_adx=17.0, min_body_ratio=0.40, max_ext_atr=2.3,
        sl_atr=2.2, tp1_r=1.4, tp1_close_pct=0.35, be_trigger_r=1.0,
        trail_start_r=1.5, trail_atr=3.0, max_hold_h=48.0,
        risk_pct=0.0075, max_cost_r=0.18, quality_boost=1.25,
        bull_long_mult=1.15, bull_short_mult=0.70,
        bear_short_mult=1.25, bear_long_mult=0.65,
    ),
    Sleeve(
        "MR15", mode="mean_reversion", tf="15m", donchian=20, htf_filter=False, h4_filter=True,
        min_vol_ratio=1.10, min_adx=0.0, max_adx=32.0, min_body_ratio=0.35, max_ext_atr=0.0,
        sl_atr=1.8, tp1_r=1.2, tp1_close_pct=0.50, be_trigger_r=0.9,
        trail_start_r=1.3, trail_atr=2.2, max_hold_h=24.0,
        risk_pct=0.0070, max_cost_r=0.18, quality_boost=1.25,
        bull_long_mult=1.20, bull_short_mult=0.60,
        bear_short_mult=1.25, bear_long_mult=0.60,
    ),
)


@dataclass(frozen=True)
class Book:
    exit_tf: str = "5m"
    risk_scale: float = 1.2
    max_open: int = 10
    max_per_side: int = 6
    max_total_risk_pct: float = 0.085
    daily_loss_limit_pct: float = 0.035
    dd_halt_pct: float = 0.12
    halt_days: float = 2.0
    leverage: float = 15.0
    max_notional_mult: float = 3.0
    taker_fee: float = 0.0008
    slippage: float = 0.0003
    funding_8h: float = 0.0001


def create_exchange():
    exchange = ccxt.mexc({
        "enableRateLimit": True,
        "options": {"defaultType": "swap"},
    })
    exchange.load_markets()
    return exchange


# ==========================================
# 2. DONNÉES (CACHE INCRÉMENTAL)
# ==========================================
def _fetch_batch(exchange, symbol: str, timeframe: str, cursor: int):
    for attempt in range(4):
        try:
            return exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=1000)
        except ccxt.NetworkError as exc:
            wait = 2 ** attempt
            print(f"[RETRY] {symbol} {timeframe} : {exc.__class__.__name__}, nouvel essai dans {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Échec réseau répété pour {symbol} {timeframe}")


def fetch_ohlcv_range(exchange, symbol: str, timeframe: str, since_ms: int, until_ms: int) -> pd.DataFrame:
    rows, cursor = [], since_ms
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    while cursor < until_ms:
        batch = _fetch_batch(exchange, symbol, timeframe, cursor)
        if not batch:
            break
        rows.extend(batch)
        nxt = batch[-1][0] + tf_ms
        if nxt <= cursor:
            break
        cursor = nxt
        time.sleep(max(exchange.rateLimit / 1000.0, 0.05))

    cols = ["open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))
    df = pd.DataFrame(rows, columns=["ts_ms"] + cols)
    df = df[df["ts_ms"] < until_ms].drop_duplicates(subset=["ts_ms"])
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df.set_index("timestamp").sort_index()[cols].astype(float)


def _merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if old.empty:
        return new
    if new.empty:
        return old
    comb = pd.concat([old, new])
    return comb[~comb.index.duplicated(keep="last")].sort_index()


def get_cached_ohlcv(exchange, symbol: str, timeframe: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{symbol.replace('/', '_').replace(':', '_')}_{timeframe}.csv"

    tf_s = int(exchange.parse_timeframe(timeframe))
    tf = pd.Timedelta(seconds=tf_s)
    start_ts = pd.Timestamp(start_dt).ceil(f"{tf_s}s")
    end_ts = pd.Timestamp(end_dt).floor(f"{tf_s}s")

    cached = pd.DataFrame()
    if cache_file.exists():
        cached = pd.read_csv(cache_file, index_col="timestamp", parse_dates=True)
        cached.index = pd.to_datetime(cached.index, utc=True)
        cached = cached[~cached.index.duplicated(keep="last")].sort_index()

    changed = False
    if cached.empty or cached.index.min() > start_ts:
        new = fetch_ohlcv_range(exchange, symbol, timeframe, int(start_ts.timestamp() * 1000), int(end_ts.timestamp() * 1000))
        cached, changed = _merge(cached, new), not new.empty
    elif cached.index.max() + tf < end_ts:
        since = cached.index.max()
        new = fetch_ohlcv_range(exchange, symbol, timeframe, int(since.timestamp() * 1000), int(end_ts.timestamp() * 1000))
        cached, changed = _merge(cached, new), not new.empty

    if changed:
        cached.index.name = "timestamp"
        cached.to_csv(cache_file)
    if cached.empty:
        return cached
    mask = (cached.index >= start_ts) & (cached.index < end_ts)
    return cached.loc[mask, ["open", "high", "low", "close", "volume"]].astype(float)


# ==========================================
# 3. STRUCTURES, INDICATEURS, SIGNAUX
# ==========================================
@dataclass
class ExitBars:
    idx: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    step: pd.Timedelta


@dataclass
class TfData:
    df: pd.DataFrame
    open_: np.ndarray
    close_: np.ndarray
    atr_abs: np.ndarray
    htf_bull: np.ndarray | None
    htf_bear: np.ndarray | None
    h4_bull: np.ndarray | None
    h4_bear: np.ndarray | None


@dataclass
class Coin:
    tfs: dict[str, TfData]
    exits: ExitBars


def higher_tf_regime(df_sig: pd.DataFrame, s: Sleeve, rule: str, hours: int) -> tuple[np.ndarray, np.ndarray]:
    agg = df_sig["close"].resample(rule, label="left", closed="left").last().dropna()
    ef = agg.ewm(span=s.ema_fast, adjust=False).mean()
    es = agg.ewm(span=s.ema_slow, adjust=False).mean()
    es_slope_up = es > es.shift(3)
    es_slope_dn = es < es.shift(3)
    bull = ((agg > es) & (ef > es) & es_slope_up.fillna(True)).to_numpy()
    bear = ((agg < es) & (ef < es) & es_slope_dn.fillna(True)).to_numpy()
    close_time = agg.index + pd.Timedelta(hours=hours)
    bar_close = df_sig.index + pd.Timedelta(minutes=TF_MINUTES[s.tf])
    pos = close_time.searchsorted(bar_close, side="right") - 1
    ok = pos >= 0
    safe = np.clip(pos, 0, None)
    return np.where(ok, bull[safe], False), np.where(ok, bear[safe], False)


def make_tf_data(df_sig: pd.DataFrame, s: Sleeve) -> TfData:
    df = df_sig.copy()
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_abs"] = atr
    df["vol_ma20"] = df["volume"].rolling(20).mean()

    candle_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["body_ratio"] = (df["close"] - df["open"]).abs() / candle_range

    delta = df["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    df["bb_upper"] = bb_mid + 2.0 * bb_std
    df["bb_lower"] = bb_mid - 2.0 * bb_std

    up, down = df["high"].diff(), -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    pdi = 100.0 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100.0 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    htf_bull = htf_bear = None
    if s.htf_filter and TF_MINUTES[s.tf] < 60:
        htf_bull, htf_bear = higher_tf_regime(df_sig, s, "1h", 1)

    h4_bull = h4_bear = None
    if (s.h4_filter or s.block_counter_trend) and TF_MINUTES[s.tf] < 240:
        h4_bull, h4_bear = higher_tf_regime(df_sig, s, "4h", 4)

    return TfData(
        df,
        df["open"].to_numpy(),
        df["close"].to_numpy(),
        df["atr_abs"].to_numpy(),
        htf_bull,
        htf_bear,
        h4_bull,
        h4_bear,
    )


def build_coin(sleeves, dfs_by_tf: dict[str, pd.DataFrame], df_exit: pd.DataFrame, exit_step: pd.Timedelta) -> Coin:
    tfs = {s.name: make_tf_data(dfs_by_tf[s.tf], s) for s in sleeves}
    ex = ExitBars(
        df_exit.index,
        df_exit["open"].to_numpy(),
        df_exit["high"].to_numpy(),
        df_exit["low"].to_numpy(),
        df_exit["close"].to_numpy(),
        exit_step,
    )
    return Coin(tfs, ex)


def build_signals(td: TfData, s: Sleeve) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retourne (signals, high_quality_mask, side_mult_array)."""
    df = td.df
    c = df["close"]
    o = df["open"]
    ema_f = c.ewm(span=s.ema_fast, adjust=False).mean()
    ema_s = c.ewm(span=s.ema_slow, adjust=False).mean()

    ok = pd.Series(True, index=df.index)
    if s.min_vol_ratio > 0:
        ok = ok & (df["volume"] >= s.min_vol_ratio * df["vol_ma20"])
    if s.min_adx > 0:
        ok = ok & (df["adx"] >= s.min_adx)
    if s.max_adx > 0:
        ok = ok & (df["adx"] <= s.max_adx)
    if s.min_body_ratio > 0:
        ok = ok & (df["body_ratio"] >= s.min_body_ratio)

    if s.mode == "breakout":
        hh = df["high"].shift(1).rolling(s.donchian).max()
        ll = df["low"].shift(1).rolling(s.donchian).min()
        if s.max_ext_atr > 0:
            ext = (c - ema_f).abs() / df["atr_abs"].replace(0, np.nan)
            ok = ok & (ext <= s.max_ext_atr)

        long_ = (ok & (c > hh) & (c > ema_s) & (ema_f > ema_s)).to_numpy()
        short_ = (ok & (c < ll) & (c < ema_s) & (ema_f < ema_s)).to_numpy()
    else:
        prev_low = df["low"].shift(1)
        prev_high = df["high"].shift(1)
        prev_bbl = df["bb_lower"].shift(1)
        prev_bbu = df["bb_upper"].shift(1)
        prev_rsi = df["rsi14"].shift(1)

        long_ = (ok & (prev_low <= prev_bbl) & (prev_rsi < 32.0) & (c > o) & (c > df["bb_lower"])).to_numpy()
        short_ = (ok & (prev_high >= prev_bbu) & (prev_rsi > 68.0) & (c < o) & (c < df["bb_upper"])).to_numpy()

    if td.htf_bull is not None:
        long_ = long_ & td.htf_bull
        short_ = short_ & td.htf_bear
    if s.h4_filter and td.h4_bull is not None:
        long_ = long_ & td.h4_bull
        short_ = short_ & td.h4_bear
    if s.block_counter_trend and td.h4_bull is not None:
        long_ = long_ & td.h4_bull
        short_ = short_ & td.h4_bear

    n_bars = len(df)
    long_mult = np.ones(n_bars, dtype=float)
    short_mult = np.ones(n_bars, dtype=float)
    if td.h4_bull is not None and td.h4_bear is not None:
        long_mult = np.where(td.h4_bull, s.bull_long_mult, np.where(td.h4_bear, s.bear_long_mult, 1.0))
        short_mult = np.where(td.h4_bear, s.bear_short_mult, np.where(td.h4_bull, s.bull_short_mult, 1.0))

    high_vol = (df["volume"] >= (s.min_vol_ratio * 1.30) * df["vol_ma20"]).to_numpy()
    strong_cond = (df["adx"] >= 24.0).to_numpy() if s.mode == "breakout" else ((df["rsi14"].shift(1) < 25.0) | (df["rsi14"].shift(1) > 75.0)).to_numpy()
    hq = (high_vol & strong_cond)

    sig = np.where(long_, 1, np.where(short_, -1, 0)).astype(np.int8)
    side_mult = np.where(sig == 1, long_mult, np.where(sig == -1, short_mult, 1.0))
    return sig, hq, side_mult


@dataclass
class Position:
    symbol: str
    sleeve: str
    side: int
    entry_time: pd.Timestamp
    entry_price: float
    margin: float
    notional: float
    risk_usdt: float
    equity: float
    exit_time: pd.Timestamp
    exit_raw: float
    reason: str
    tp1_price: float | None
    tp1_time: pd.Timestamp | None
    tp1_close_pct: float


# ==========================================
# 4. SORTIE : TP PARTIEL, STOP, BREAK-EVEN, TRAILING
# ==========================================
def simulate_exit(
    side: int,
    entry_time: pd.Timestamp,
    entry: float,
    sl: float,
    atr_abs: float,
    max_hold: pd.Timestamp,
    ex: ExitBars,
    s: Sleeve,
):
    n = len(ex.idx)
    i0 = int(ex.idx.searchsorted(entry_time, side="left"))
    if i0 >= n:
        return None
    i1 = int(ex.idx.searchsorted(max_hold, side="left"))
    i1 = min(max(i1, i0 + 1), n)

    lo, hi, op = ex.low[i0:i1], ex.high[i0:i1], ex.open[i0:i1]
    m = len(lo)
    r_dist = abs(entry - sl)
    if r_dist <= 0:
        return None
    zeros = np.zeros(m, dtype=bool)

    tp1_price = None
    tp1_time = None
    tp1_pct = s.tp1_close_pct if (s.tp1_r > 0 and 0.0 < s.tp1_close_pct < 1.0) else 0.0
    if tp1_pct > 0:
        tp1_price = entry + side * s.tp1_r * r_dist
        tp1_hit = (hi >= tp1_price) if side == 1 else (lo <= tp1_price)
        if tp1_hit.any():
            k = int(tp1_hit.argmax())
            tp1_time = ex.idx[i0 + k] + ex.step

    if side == 1:
        best = np.concatenate(([entry], np.maximum.accumulate(hi)[:-1]))
        gain_r = (best - entry) / r_dist
    else:
        best = np.concatenate(([entry], np.minimum.accumulate(lo)[:-1]))
        gain_r = (entry - best) / r_dist

    be_on = (gain_r >= s.be_trigger_r) if s.be_trigger_r > 0 else zeros
    tr_on = (gain_r >= s.trail_start_r) if s.trail_atr > 0 else zeros
    stop = np.full(m, sl)
    if side == 1:
        stop = np.where(be_on, np.maximum(stop, entry * (1.0 + s.be_buffer_pct)), stop)
        stop = np.where(tr_on, np.maximum(stop, best - s.trail_atr * atr_abs), stop)
        stop_hit = lo <= stop
    else:
        stop = np.where(be_on, np.minimum(stop, entry * (1.0 - s.be_buffer_pct)), stop)
        stop = np.where(tr_on, np.minimum(stop, best + s.trail_atr * atr_abs), stop)
        stop_hit = hi >= stop

    if stop_hit.any():
        j = int(stop_hit.argmax())
        o = float(op[j])
        fill = min(float(stop[j]), o) if side == 1 else max(float(stop[j]), o)
        reason = "Trailing" if tr_on[j] else ("Break-even" if be_on[j] else "SL")
    else:
        j = m - 1
        fill, reason = float(ex.close[i0 + j]), f"Time-stop {s.max_hold_h:g}h"

    return ex.idx[i0 + j] + ex.step, float(fill), reason, tp1_price, tp1_time, tp1_pct


def settle(pos: Position, book: Book) -> tuple[dict, float]:
    rem_pct = 1.0 - pos.tp1_close_pct
    hold_h = (pos.exit_time - pos.entry_time).total_seconds() / 3600.0

    if pos.tp1_price is not None and pos.tp1_time is not None and pos.tp1_close_pct > 0:
        tp1_notional = pos.notional * pos.tp1_close_pct
        if pos.side == 1:
            tp1_fill = pos.tp1_price * (1.0 - book.slippage)
            gross_1 = tp1_notional * (tp1_fill - pos.entry_price) / pos.entry_price
        else:
            tp1_fill = pos.tp1_price * (1.0 + book.slippage)
            gross_1 = tp1_notional * (pos.entry_price - tp1_fill) / pos.entry_price
        fees_1 = tp1_notional * 2.0 * book.taker_fee
        h1 = max((pos.tp1_time - pos.entry_time).total_seconds() / 3600.0, 0.0)
        fund_1 = tp1_notional * book.funding_8h * h1 / 8.0
    else:
        gross_1 = fees_1 = fund_1 = 0.0

    rem_notional = pos.notional * rem_pct
    if pos.side == 1:
        exit_price = pos.exit_raw * (1.0 - book.slippage)
        gross_2 = rem_notional * (exit_price - pos.entry_price) / pos.entry_price
    else:
        exit_price = pos.exit_raw * (1.0 + book.slippage)
        gross_2 = rem_notional * (pos.entry_price - exit_price) / pos.entry_price

    fees_2 = rem_notional * 2.0 * book.taker_fee
    fund_2 = rem_notional * book.funding_8h * hold_h / 8.0

    gross = gross_1 + gross_2
    fees = fees_1 + fees_2
    funding = fund_1 + fund_2
    net = max(gross - fees - funding, -pos.margin)

    final_reason = f"TP1+{pos.reason}" if (pos.tp1_price is not None and pos.tp1_time is not None) else pos.reason
    return {
        "entry_time": pos.entry_time,
        "exit_time": pos.exit_time,
        "hold_h": round(hold_h, 2),
        "sleeve": pos.sleeve,
        "coin": pos.symbol.split("/")[0],
        "side": "LONG" if pos.side == 1 else "SHORT",
        "entry_price": pos.entry_price,
        "exit_price": exit_price,
        "reason": final_reason,
        "notional_usdt": pos.notional,
        "risk_usdt": pos.risk_usdt,
        "equity_at_entry": pos.equity,
        "gross_pnl_usdt": gross,
        "fees_usdt": fees,
        "funding_usdt": funding,
        "net_pnl_usdt": net,
        "r_multiple": net / pos.risk_usdt if pos.risk_usdt > 0 else 0.0,
    }, net


# ==========================================
# 5. MOTEUR DE PORTEFEUILLE
# ==========================================
def run_portfolio(
    sleeves: tuple[Sleeve, ...],
    book: Book,
    data: dict[str, Coin],
    trade_start: pd.Timestamp,
    initial_balance: float = INITIAL_BALANCE,
) -> tuple[pd.DataFrame, dict]:
    stats = {
        "blocked_limits": 0,
        "blocked_risk": 0,
        "blocked_cash": 0,
        "blocked_daily": 0,
        "blocked_halt": 0,
        "blocked_cost": 0,
        "halts": 0,
    }
    rt_cost = 2 * book.taker_fee + 2 * book.slippage

    events = []
    for si, s in enumerate(sleeves):
        bar = pd.Timedelta(minutes=TF_MINUTES[s.tf])
        for ci, (sym, coin) in enumerate(data.items()):
            td = coin.tfs[s.name]
            sig, hq, side_mult = build_signals(td, s)
            sig = np.where(td.df.index >= trade_start, sig, 0)
            for i in np.flatnonzero(sig):
                events.append((td.df.index[i] + bar, si, ci, s, sym, int(sig[i]), int(i), bool(hq[i]), float(side_mult[i])))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    balance = initial_balance
    peak = initial_balance
    halted_until = None
    cur_day, day_start_equity = None, initial_balance
    open_pos: dict[str, Position] = {}
    trades: list[dict] = []

    def settle_due(now):
        nonlocal balance
        due = [x for x in open_pos.values() if now is None or x.exit_time <= now]
        for pos in sorted(due, key=lambda x: x.exit_time):
            trade, net = settle(pos, book)
            balance += pos.margin + net
            trades.append(trade)
            del open_pos[pos.symbol]

    for dec_time, _si, _ci, s, sym, side, i, is_hq, d_mult in events:
        settle_due(dec_time)
        equity = balance + sum(x.margin for x in open_pos.values())

        day = dec_time.floor("D")
        if day != cur_day:
            cur_day, day_start_equity = day, equity
        peak = max(peak, equity)

        if halted_until is not None:
            if dec_time < halted_until:
                stats["blocked_halt"] += 1
                continue
            halted_until = None
        if book.dd_halt_pct > 0 and equity <= peak * (1.0 - book.dd_halt_pct):
            halted_until = dec_time + pd.Timedelta(days=book.halt_days)
            peak = equity
            stats["halts"] += 1
            stats["blocked_halt"] += 1
            continue
        if book.daily_loss_limit_pct > 0 and equity <= day_start_equity * (1.0 - book.daily_loss_limit_pct):
            stats["blocked_daily"] += 1
            continue

        if sym in open_pos:
            continue
        if len(open_pos) >= book.max_open or sum(1 for x in open_pos.values() if x.side == side) >= book.max_per_side:
            stats["blocked_limits"] += 1
            continue

        coin = data[sym]
        td = coin.tfs[s.name]
        df = td.df
        bar = pd.Timedelta(minutes=TF_MINUTES[s.tf])
        if i + 1 >= len(df):
            continue
        entry_time = df.index[i + 1]
        if entry_time - df.index[i] != bar:
            continue
        raw_entry = float(td.open_[i + 1])
        atr_val = float(td.atr_abs[i])
        if raw_entry <= 0 or not np.isfinite(atr_val) or atr_val <= 0:
            continue

        entry = raw_entry * (1.0 + book.slippage if side == 1 else 1.0 - book.slippage)
        sl = entry - side * s.sl_atr * atr_val
        if sl <= 0:
            continue
        sl_dist_pct = abs(entry - sl) / entry
        if s.max_cost_r > 0 and rt_cost / sl_dist_pct > s.max_cost_r:
            stats["blocked_cost"] += 1
            continue

        q_mult = s.quality_boost if is_hq else 1.0
        risk_usdt = equity * s.risk_pct * q_mult * d_mult * book.risk_scale
        if book.max_total_risk_pct > 0 and sum(x.risk_usdt for x in open_pos.values()) + risk_usdt > equity * book.max_total_risk_pct * max(1.0, book.risk_scale):
            stats["blocked_risk"] += 1
            continue

        notional = min(risk_usdt / (sl_dist_pct + rt_cost), equity * book.max_notional_mult * max(1.0, book.risk_scale))
        margin = notional / book.leverage
        if margin > balance or notional <= 0:
            stats["blocked_cash"] += 1
            continue

        res = simulate_exit(side, entry_time, entry, sl, atr_val, entry_time + pd.Timedelta(hours=s.max_hold_h), coin.exits, s)
        if res is None:
            continue
        exit_time, exit_raw, reason, tp1_price, tp1_time, tp1_pct = res
        balance -= margin
        open_pos[sym] = Position(
            sym, s.name, side, entry_time, entry, margin, notional, risk_usdt, equity,
            exit_time, exit_raw, reason, tp1_price, tp1_time, tp1_pct,
        )

    settle_due(None)

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df = trades_df.sort_values("exit_time").reset_index(drop=True)
    stats["final_balance"] = balance
    return trades_df, stats


# ==========================================
# 6. STATISTIQUES & RÉGULARITÉ HEBDO / JOUR
# ==========================================
EMPTY = {
    "n": 0, "winrate": 0.0, "net": 0.0, "net_pct": 0.0, "pf": 0.0, "avg_r": 0.0,
    "avg_win_r": 0.0, "avg_loss_r": 0.0, "fees": 0.0, "funding": 0.0, "gross": 0.0,
    "cost_r": 0.0, "max_dd": 0.0, "max_cons_losses": 0,
}


def summarize(trades: pd.DataFrame, initial: float = INITIAL_BALANCE) -> dict:
    if trades.empty:
        return dict(EMPTY)
    t = trades.sort_values("exit_time")
    net, r = t["net_pnl_usdt"], t["r_multiple"]
    wins, losses = net[net > 0], net[net <= 0]
    gl = abs(losses.sum())
    equity = pd.concat([pd.Series([initial]), initial + net.cumsum()], ignore_index=True)
    max_dd = float(((equity - equity.cummax()) / equity.cummax()).min() * 100.0)
    run = best = 0
    for is_loss in (net <= 0).to_numpy():
        run = run + 1 if is_loss else 0
        best = max(best, run)
    return {
        "n": len(t),
        "winrate": float((net > 0).mean() * 100.0),
        "net": float(net.sum()),
        "net_pct": float(net.sum() / initial * 100.0),
        "pf": float(wins.sum() / gl) if gl > 0 else float("inf"),
        "avg_r": float(r.mean()),
        "avg_win_r": float(r[net > 0].mean()) if (net > 0).any() else 0.0,
        "avg_loss_r": float(r[net <= 0].mean()) if (net <= 0).any() else 0.0,
        "fees": float(t["fees_usdt"].sum()),
        "funding": float(t["funding_usdt"].sum()),
        "gross": float(t["gross_pnl_usdt"].sum()),
        "cost_r": float(((t["fees_usdt"] + t["funding_usdt"]) / t["risk_usdt"]).mean()),
        "max_dd": max_dd,
        "max_cons_losses": best,
    }


def monte_carlo_stats(trades: pd.DataFrame, n_sims: int = 3000, block: int = 10, seed: int = 7) -> dict | None:
    t = trades.sort_values("exit_time")
    n = len(t)
    if n < 30:
        return None
    r = (t["net_pnl_usdt"] / t["equity_at_entry"]).to_numpy()
    rng = np.random.default_rng(seed)
    block = min(block, n // 2)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_sims, nb))
    samples = r[(starts[:, :, None] + np.arange(block)).reshape(n_sims, -1)[:, :n]]
    eq = np.cumprod(1.0 + samples, axis=1)
    dd = (eq / np.maximum.accumulate(eq, axis=1) - 1.0).min(axis=1) * 100.0
    final = (eq[:, -1] - 1.0) * 100.0
    return {
        "med": float(np.percentile(final, 50)),
        "p5": float(np.percentile(final, 5)),
        "p95": float(np.percentile(final, 95)),
        "dd_med": float(np.percentile(dd, 50)),
        "dd_p5": float(np.percentile(dd, 5)),
        "p_dd30": float((dd <= -30).mean() * 100),
        "p_dd50": float((dd <= -50).mean() * 100),
        "p_loss": float((final < 0).mean() * 100),
    }


def print_summary(label: str, s: dict) -> None:
    print(f"\n--- {label} ---")
    if s["n"] == 0:
        print("Aucun trade.")
        return
    print(
        f"Trades {s['n']} | winrate {s['winrate']:.1f}% | espérance {s['avg_r']:+.3f} R | PF {s['pf']:.2f}"
        f" | gain moy. {s['avg_win_r']:+.2f} R / perte moy. {s['avg_loss_r']:+.2f} R"
    )
    print(
        f"PnL brut {s['gross']:+,.0f} | frais+funding {s['fees'] + s['funding']:,.0f} "
        f"(≈{s['cost_r']:.3f} R par trade) | net {s['net']:+,.0f} USDT ({s['net_pct']:+.2f}%)"
    )
    print(f"Max drawdown {s['max_dd']:.2f}% | série de pertes max {s['max_cons_losses']}")


def full_report(trades: pd.DataFrame, stats: dict, split_time: pd.Timestamp) -> None:
    print("\n================ RÉSULTATS BLITZ SIX v9 (régime + portefeuille) ================")
    print(f"Mode : {'DRY_RUN (simulation sans clé API)' if DRY_RUN else 'LIVE'}")
    print(f"Solde final {stats['final_balance']:,.2f} USDT")
    print(
        "Entrées refusées : "
        + " | ".join(f"{k.replace('blocked_', '')} {v}" for k, v in stats.items() if k.startswith("blocked_") or k == "halts")
    )
    if trades.empty:
        print("Aucun trade.")
        return
    print_summary("GLOBAL", summarize(trades))
    print("Sorties par motif :", trades["reason"].value_counts().to_dict(), f"| durée moyenne {trades['hold_h'].mean():.1f} h")
    print_summary(f"IN-SAMPLE (avant {split_time:%Y-%m-%d})", summarize(trades[trades["entry_time"] < split_time]))
    print_summary(f"OUT-OF-SAMPLE (depuis {split_time:%Y-%m-%d})", summarize(trades[trades["entry_time"] >= split_time]))

    wk = trades.set_index("exit_time")["net_pnl_usdt"].resample("W-MON").sum()
    dy = trades.set_index("exit_time")["net_pnl_usdt"].resample("D").sum()
    dy_active = dy[dy != 0]
    print(
        f"\n--- Régularité ---\n"
        f"Semaines positives : {(wk > 0).sum()}/{len(wk)} ({(wk > 0).mean() * 100:.1f}%) | "
        f"PnL hebdo médian : {wk.median():+,.2f} USDT (moy. : {wk.mean():+,.2f} USDT)\n"
        f"Jours actifs positifs : {(dy_active > 0).sum()}/{len(dy_active)} ({(dy_active > 0).mean() * 100:.1f}%) | "
        f"PnL jour actif médian : {dy_active.median():+,.2f} USDT"
    )

    pd.set_option("display.width", 200)
    g = trades.groupby("sleeve").agg(
        trades=("r_multiple", "count"),
        winrate=("net_pnl_usdt", lambda x: (x > 0).mean() * 100),
        avg_r=("r_multiple", "mean"),
        sum_r=("r_multiple", "sum"),
        pnl=("net_pnl_usdt", "sum"),
    )
    print("\n--- Par sleeve ---\n" + g.round(2).to_string())
    for col in ("side", "coin"):
        g = trades.groupby(col).agg(
            trades=("r_multiple", "count"),
            avg_r=("r_multiple", "mean"),
            pnl=("net_pnl_usdt", "sum"),
        )
        print(f"\n--- Par {col} ---\n" + g.sort_values("pnl", ascending=False).round(2).to_string())

    m = trades.copy()
    m["mois"] = m["exit_time"].dt.strftime("%Y-%m")
    mm = m.groupby("mois").agg(trades=("r_multiple", "count"), sum_r=("r_multiple", "sum"), pnl=("net_pnl_usdt", "sum"))
    print(f"\n--- Par mois (positifs : {(mm['pnl'] > 0).sum()}/{len(mm)}) ---\n" + mm.round(1).to_string())

    mc = monte_carlo_stats(trades)
    if mc:
        print(
            f"\nMonte Carlo (blocs de 10 trades, rendements réels) : médiane {mc['med']:+.1f}% | "
            f"pire 5% {mc['p5']:+.1f}% | meilleur 5% {mc['p95']:+.1f}% | DD médian {mc['dd_med']:.1f}% | "
            f"P(DD>=50%) {mc['p_dd50']:.0f}% | P(perte) {mc['p_loss']:.0f}%"
        )


# ==========================================
# 7. COMPARAISONS & RISK SWEEP
# ==========================================
def run_compare(sleeves_all, book, data, trade_start, split_time) -> None:
    combos = [(f"{s.name} seul", (s,)) for s in sleeves_all]
    if len(sleeves_all) > 1:
        combos.append((" + ".join(s.name for s in sleeves_all), tuple(sleeves_all)))
    rows = []
    for label, sl in combos:
        trades, _ = run_portfolio(sl, book, data, trade_start)
        if trades.empty:
            rows.append({"stratégie": label, "n": 0})
            continue
        g = summarize(trades)
        a = summarize(trades[trades["entry_time"] < split_time])
        b = summarize(trades[trades["entry_time"] >= split_time])
        rows.append({
            "stratégie": label,
            "n": g["n"],
            "R": g["avg_r"],
            "PF": g["pf"],
            "net_%": g["net_pct"],
            "DD_%": g["max_dd"],
            "R_is": a["avg_r"],
            "R_oos": b["avg_r"],
            "net_oos_%": b["net_pct"],
            "coût_R": g["cost_r"],
        })
    pd.set_option("display.width", 220)
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))


def run_risk_sweep(sleeves, book, data, trade_start) -> None:
    rows = []
    for scale in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
        trades, st = run_portfolio(sleeves, replace(book, risk_scale=scale), data, trade_start)
        if trades.empty:
            continue
        g = summarize(trades)
        mc = monte_carlo_stats(trades) or {}
        rows.append({
            "risk_scale": scale,
            "net_%": g["net_pct"],
            "DD_réel_%": g["max_dd"],
            "MC_médiane_%": mc.get("med", np.nan),
            "MC_pire5%": mc.get("p5", np.nan),
            "P(DD>=30%)": mc.get("p_dd30", np.nan),
            "P(DD>=50%)": mc.get("p_dd50", np.nan),
            "P(perte)": mc.get("p_loss", np.nan),
            "pauses DD": st["halts"],
        })
    pd.set_option("display.width", 220)
    print("\n" + pd.DataFrame(rows).round(1).to_string(index=False))


# ==========================================
# 8. POINT D'ENTRÉE
# ==========================================
def load_data(days_back: int, sleeves, book: Book, coins) -> tuple[dict[str, Coin], pd.Timestamp, pd.Timestamp | None]:
    exchange = create_exchange()
    now_utc = datetime.now(timezone.utc)
    start_dt = now_utc - timedelta(days=days_back)
    trade_start = pd.Timestamp(start_dt).ceil("1h")
    exit_step = pd.Timedelta(seconds=int(exchange.parse_timeframe(book.exit_tf)))
    tfs = sorted({s.tf for s in sleeves}, key=lambda t: TF_MINUTES[t])
    warm = {
        tf: timedelta(minutes=max(TF_MINUTES[tf], 240 if any(s.h4_filter or s.block_counter_trend for s in sleeves if s.tf == tf) else 60)
                      * (max(s.ema_slow for s in sleeves if s.tf == tf) + 60))
        for tf in tfs
    }

    print(
        f"Chargement ({days_back} jours, sleeves {[s.name for s in sleeves]}, sorties {book.exit_tf}) "
        f"pour {len(coins)} coins sur {exchange.id}..."
    )
    data: dict[str, Coin] = {}
    for sym in coins:
        if sym not in exchange.markets:
            print(f"[SKIP] {sym} non trouvé sur {exchange.id}.")
            continue
        dfs = {tf: get_cached_ohlcv(exchange, sym, tf, start_dt - warm[tf], now_utc) for tf in tfs}
        df_exit = get_cached_ohlcv(exchange, sym, book.exit_tf, start_dt, now_utc)
        if df_exit.empty or any(d.empty for d in dfs.values()):
            print(f"[WARN] Données incomplètes pour {sym}.")
            continue
        data[sym] = build_coin(sleeves, dfs, df_exit, exit_step)
        print(f"[OK] {sym}")

    if not data:
        return data, trade_start, None

    end_ts = max(
        td.df.index[-1] + pd.Timedelta(minutes=TF_MINUTES[s.tf])
        for c in data.values()
        for s in sleeves
        for td in [c.tfs[s.name]]
    )
    return data, trade_start, end_ts


def main() -> int:
    parser = argparse.ArgumentParser(description="Blitz Six v9 - biais de régime + portefeuille multi-régimes")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--exit-tf", default="5m")
    parser.add_argument("--oos", type=float, default=0.3)
    parser.add_argument("--sleeves", default="H1,M15,MR15", help="ex. H1,M15,MR15")
    parser.add_argument("--risk-scale", type=float, default=1.2)
    parser.add_argument("--strict-regime", action="store_true", help="bloque les trades contre le régime 4h")
    parser.add_argument("--risk-sweep", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--coins10", action="store_true", help="limiter aux 10 coins initiaux (20 par défaut)")
    parser.add_argument("--once", action="store_true", help="exécution rapide sur 30 jours et 10 coins (adapté GitHub Actions)")
    args = parser.parse_args()

    wanted = {x.strip().upper() for x in args.sleeves.split(",")}
    sleeves = tuple(
        replace(s, block_counter_trend=True) if args.strict_regime else s
        for s in DEFAULT_SLEEVES
        if s.name in wanted
    )
    if not sleeves:
        print("Aucun sleeve valide (H1, M15, MR15).")
        return 1

    days_back = 30 if (args.once and "--days" not in sys.argv) else args.days
    use_coins10 = args.coins10 or args.once

    book = Book(exit_tf=args.exit_tf, risk_scale=args.risk_scale)
    coins = ORIGINAL_10 if use_coins10 else (ORIGINAL_10 + EXTRA_10)

    data, trade_start, end_ts = load_data(days_back, sleeves, book, coins)
    if not data or end_ts is None:
        print("Aucune donnée chargée.")
        return 1

    split_time = trade_start + (end_ts - trade_start) * (1.0 - args.oos)
    trades, stats = run_portfolio(sleeves, book, data, trade_start)
    full_report(trades, stats, split_time)
    if not trades.empty:
        trades.to_csv("blitz_six_v9_trades.csv", index=False)
        print("\nJournal exporté dans : blitz_six_v9_trades.csv")

    if not args.once:
        if args.compare:
            run_compare(sleeves, book, data, trade_start, split_time)
        if args.risk_sweep:
            run_risk_sweep(sleeves, book, data, trade_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
