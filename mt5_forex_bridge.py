"""
═══════════════════════════════════════════════════════════════════════
  MT5 Forex Bridge  —  for Forex RSI Heatmap Scanner
  Run:  python mt5_forex_bridge.py
  Port: 5555  (keeps clear of Gold/BTC bots on 5000 / 5001)
═══════════════════════════════════════════════════════════════════════
  Endpoints
  ─────────
  GET /api/status                          → MT5 connection health
  GET /api/scan?tf=H1&pairs=EURUSD,...     → RSI + price + spread (all pairs)
  GET /api/candles?symbol=EURUSD&tf=H1&limit=100  → OHLCV + ICT levels
  GET /api/multitf?symbol=EURUSD           → RSI across all 6 timeframes
═══════════════════════════════════════════════════════════════════════
"""

import time
import math
import uuid
from datetime import datetime, timezone
from flask import Flask, jsonify, request
from flask_cors import CORS

# ── Try to import MT5 ──────────────────────────────────────────────
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("[WARN] MetaTrader5 package not installed — running in DEMO mode")

import numpy as np
import csv as _csv
import os as _os
from collections import defaultdict

app = Flask(__name__)
CORS(app)  # Allow browser fetch() from file:// or any local origin

# ── Config ─────────────────────────────────────────────────────────
PORT = 5555
RSI_PERIOD = 14

# ── Instrument config from CSV ──────────────────────────────────────
# Reads Document_from_Ameed.csv (same directory as this script) and
# builds a symbol → (min_lot × 2) lookup used by api_autotrade.
# Set env var INSTRUMENT_CSV to override the path.
INSTRUMENT_CSV = _os.environ.get(
    "INSTRUMENT_CSV",
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "Document_from_Ameed.csv")
)

MIN_LOT_MAP: dict  = {}   # symbol -> lot_to_trade  (min_lot * 2)
ALL_INSTRUMENTS: list = [] # full records for /api/instruments


def _categorise_symbol(sym: str) -> str:
    """Return a display-category string for a given MT5 symbol."""
    s = sym.upper()
    # Exchange-suffixed stocks
    if ".NYSE" in s or "NYSE-24" in s:  return "NYSE"
    if ".NAS"  in s or "NAS-24"  in s:  return "NASDAQ"
    if any(x in s for x in [".ETR",".MAD",".PAR",".AMS",".IT",".SWX",".IE",".LSE"]):
        return "EU_STOCKS"
    # Precious metals
    if s[:3] in ("XAU","XAG","XPD","XPT"):       return "METALS"
    # Energy / oil
    if s[:3] in ("XBR","XTI","XNG"):              return "OIL"
    # Crypto
    CRYPTO_ROOTS = ("BTC","ETH","LTC","XRP","XLM","ADA","XTZ","DOG",
                    "UNI","BNB","DOT","LNK","SOL","AVX","KSM","POL","BCH")
    if any(s.startswith(r) for r in CRYPTO_ROOTS):
        return "CRYPTO"
    # Bonds / rates
    BOND_KEYS = ("UST","BUND","UKGB","JGB","ITB","EURBBL","EURSCA","EURBND","EUFI")
    if any(k in s for k in BOND_KEYS):            return "BONDS"
    # Indices
    INDEX_STARTS = ("AUS200","CHINA","ES35","STOXX","F40","HK50","IT40","JP225",
                    "UK100","US2000","US30","US500","USTEC","CA60","NETH25","SE30",
                    "SWI20","CHINAH","SA40","NOR25","TECDE","MIDDE","DE40","VIX","DXY")
    if any(s.startswith(x) for x in INDEX_STARTS):
        return "INDICES"
    # Commodities (names with _ or digits in first 4 chars, no dot, no exchange suffix)
    if "." not in sym and ("_" in sym or any(c.isdigit() for c in sym[:6])):
        return "COMMODITIES"
    # Remaining plain symbols without dots → Forex
    if "." not in sym and len(sym) <= 10:
        return "FOREX"
    return "OTHER"


def _load_instruments(csv_path: str = INSTRUMENT_CSV) -> None:
    """Load instrument specs from CSV; populate MIN_LOT_MAP and ALL_INSTRUMENTS."""
    global MIN_LOT_MAP, ALL_INSTRUMENTS
    MIN_LOT_MAP.clear()
    ALL_INSTRUMENTS.clear()
    if not _os.path.isfile(csv_path):
        print(f"[WARN] Instrument CSV not found: {csv_path}  (will use request-supplied lot × 2)")
        return
    try:
        with open(csv_path, newline="", encoding="utf-8-sig") as fh:
            reader = _csv.DictReader(fh)
            for row in reader:
                sym = row.get("Symbol", "").strip()
                if not sym:
                    continue
                try:
                    min_lot  = float(row.get("Min Lot",  0.01))
                    max_lot  = float(row.get("Max Lot",  200))
                    lot_step = float(row.get("Lot Step", 0.01))
                    contract = float(row.get("Contract Size", 100000))
                except ValueError:
                    min_lot = 0.01; max_lot = 200; lot_step = 0.01; contract = 100000
                lot_x2 = round(min_lot * 2, 8)
                entry = {
                    "symbol":   sym,
                    "minLot":   min_lot,
                    "lotX2":    lot_x2,
                    "maxLot":   max_lot,
                    "lotStep":  lot_step,
                    "contract": contract,
                    "category": _categorise_symbol(sym),
                }
                ALL_INSTRUMENTS.append(entry)
                MIN_LOT_MAP[sym] = lot_x2
    except Exception as exc:
        print(f"[ERROR] Failed to load instrument CSV: {exc}")
        return
    print(f"[INFO] Loaded {len(ALL_INSTRUMENTS)} instruments from {csv_path} — lot = minLot × 2")

_load_instruments()

# ── Auto-Trade Engine ───────────────────────────────────────────────
GATE_THRESHOLD   = 4          # votes needed out of 6 TFs
GATE_TFS         = ["1m", "5m", "15m", "1h", "4h", "1d"]
TRADE_LOG        = []         # in-memory ring buffer (latest 200)
MAX_LOG_ENTRIES  = 200
DEVIATION        = 20         # max price deviation in points for MT5 order

def _classify_tf_vote(rsi):
    """Classify a single TF RSI as BUY / SELL / NEUTRAL."""
    if rsi is None:
        return "NEUTRAL"
    if rsi < 35:
        return "BUY"
    if rsi > 65:
        return "SELL"
    return "NEUTRAL"

# ══════════════════════════════════════════════════════════════════
#  SCALPING RSI MULTI-TIMEFRAME STRATEGY
#  Cascade: 1H (trend filter) → 15M (setup) → 5M (entry zone) → 1M (trigger)
#  Weights:  1H=40%  ·  15M=30%  ·  5M=20%  ·  1M=10%
#  Execute if weighted score ≥ 80 and no avoid conditions
# ══════════════════════════════════════════════════════════════════
SCALP_TFS       = ["1h", "15m", "5m", "1m"]
SCALP_WEIGHTS   = {"1h": 40, "15m": 30, "5m": 20, "1m": 10}
SCALP_MIN_SCORE = 80


def _calc_rsi_and_prev(symbol: str, tf: str, period: int = RSI_PERIOD):
    """
    Fetch candles and return (current_rsi, prev_rsi).
    prev_rsi is RSI computed 3 candles earlier — used for slope detection.
    """
    candles = fetch_candles(symbol, tf, period + 20)
    if not candles or len(candles) < period + 5:
        return None, None
    closes  = [c["close"] for c in candles]
    current = calc_rsi(closes, period)
    prev    = calc_rsi(closes[:-3], period) if len(closes) > period + 3 else None
    return current, prev


def eval_scalping_score(rsi_data: dict) -> dict:
    """
    Evaluate the 4-TF scalping RSI strategy.

    rsi_data keys: '1h', '15m', '5m', '1m'
    Each value: {'rsi': float | None, 'prev_rsi': float | None}

    Returns a dict with:
      direction, score (0-100), buy_score, sell_score,
      passed (bool), strong (bool), avoid (list[str]),
      conditions (per-TF detail), rsi (shortcut dict)
    """
    h1  = rsi_data.get("1h",  {})
    m15 = rsi_data.get("15m", {})
    m5  = rsi_data.get("5m",  {})
    m1  = rsi_data.get("1m",  {})

    h1_rsi  = h1.get("rsi");   h1_prev  = h1.get("prev_rsi")
    m15_rsi = m15.get("rsi");  m15_prev = m15.get("prev_rsi")
    m5_rsi  = m5.get("rsi");   m5_prev  = m5.get("prev_rsi")
    m1_rsi  = m1.get("rsi")

    # ── BUY scoring ───────────────────────────────────────────────
    buy_score = 0
    buy_cond  = {}

    # 1H: trend filter — RSI > 55
    h1_buy = h1_rsi is not None and h1_rsi > 55
    buy_cond["1h"] = {"pass": h1_buy, "rsi": h1_rsi, "prev_rsi": h1_prev,
                      "condition": "> 55 (bullish momentum)", "weight": 40}
    if h1_buy: buy_score += 40

    # 15M: setup — RSI > 50 AND slope rising
    m15_rising = m15_prev is not None and m15_rsi is not None and m15_rsi > m15_prev
    m15_buy    = m15_rsi is not None and m15_rsi > 50 and m15_rising
    buy_cond["15m"] = {"pass": m15_buy, "rsi": m15_rsi, "prev_rsi": m15_prev,
                       "slope": "rising" if m15_rising else "flat/falling",
                       "condition": "> 50 + rising slope", "weight": 30}
    if m15_buy: buy_score += 30

    # 5M: entry zone — RSI pulled back to 40–50 AND bouncing (current > prev)
    m5_in_zone = m5_rsi is not None and 40 <= m5_rsi <= 50
    m5_bounce  = m5_prev is not None and m5_rsi is not None and m5_rsi > m5_prev
    m5_buy     = m5_in_zone and m5_bounce
    buy_cond["5m"] = {"pass": m5_buy, "rsi": m5_rsi, "prev_rsi": m5_prev,
                      "in_zone": m5_in_zone, "bouncing": m5_bounce,
                      "condition": "40–50 pullback zone + bouncing ↑", "weight": 20}
    if m5_buy: buy_score += 20

    # 1M: trigger — RSI > 50 (cross above midline)
    m1_buy = m1_rsi is not None and m1_rsi > 50
    buy_cond["1m"] = {"pass": m1_buy, "rsi": m1_rsi,
                      "condition": "> 50 (trigger)", "weight": 10}
    if m1_buy: buy_score += 10

    # ── SELL scoring ──────────────────────────────────────────────
    sell_score = 0
    sell_cond  = {}

    # 1H: trend filter — RSI < 45
    h1_sell = h1_rsi is not None and h1_rsi < 45
    sell_cond["1h"] = {"pass": h1_sell, "rsi": h1_rsi, "prev_rsi": h1_prev,
                       "condition": "< 45 (bearish momentum)", "weight": 40}
    if h1_sell: sell_score += 40

    # 15M: setup — RSI < 50 AND slope falling
    m15_falling = m15_prev is not None and m15_rsi is not None and m15_rsi < m15_prev
    m15_sell    = m15_rsi is not None and m15_rsi < 50 and m15_falling
    sell_cond["15m"] = {"pass": m15_sell, "rsi": m15_rsi, "prev_rsi": m15_prev,
                        "slope": "falling" if m15_falling else "flat/rising",
                        "condition": "< 50 + falling slope", "weight": 30}
    if m15_sell: sell_score += 30

    # 5M: entry zone — RSI in 50–60 retracement AND rejecting downward
    m5_in_sell_zone = m5_rsi is not None and 50 <= m5_rsi <= 60
    m5_reject       = m5_prev is not None and m5_rsi is not None and m5_rsi < m5_prev
    m5_sell         = m5_in_sell_zone and m5_reject
    sell_cond["5m"] = {"pass": m5_sell, "rsi": m5_rsi, "prev_rsi": m5_prev,
                       "in_zone": m5_in_sell_zone, "rejecting": m5_reject,
                       "condition": "50–60 premium zone + rejecting ↓", "weight": 20}
    if m5_sell: sell_score += 20

    # 1M: trigger — RSI < 50 (cross below midline)
    m1_sell = m1_rsi is not None and m1_rsi < 50
    sell_cond["1m"] = {"pass": m1_sell, "rsi": m1_rsi,
                       "condition": "< 50 (trigger)", "weight": 10}
    if m1_sell: sell_score += 10

    # ── Direction + conditions ────────────────────────────────────
    if buy_score >= sell_score:
        direction  = "BUY"
        score      = buy_score
        conditions = buy_cond
    else:
        direction  = "SELL"
        score      = sell_score
        conditions = sell_cond

    # ── Avoid-trade filters ───────────────────────────────────────
    avoid = []
    if h1_rsi is not None and 45 <= h1_rsi <= 55:
        avoid.append("1H RSI near 50 — no clear trend direction")
    if h1_buy and m15_sell or h1_sell and m15_buy:
        avoid.append("1H and 15M timeframes conflict — skip trade")
    if h1_rsi is not None and h1_rsi > 82:
        avoid.append("1H RSI extremely overbought — late entry risk")
    if h1_rsi is not None and h1_rsi < 18:
        avoid.append("1H RSI extremely oversold — late entry risk")
    if m1_rsi is None and m5_rsi is None:
        avoid.append("Insufficient 1M/5M data for precision entry")

    # ── High-probability strong signal check ─────────────────────
    strong_buy  = (h1_rsi is not None and h1_rsi > 60 and
                   m15_rsi is not None and m15_rsi > 55 and
                   m5_rsi is not None and m5_rsi >= 45 and
                   buy_score == 100)
    strong_sell = (h1_rsi is not None and h1_rsi < 40 and
                   m15_rsi is not None and m15_rsi < 45 and
                   m5_rsi is not None and m5_rsi <= 55 and
                   sell_score == 100)
    strong = strong_buy if direction == "BUY" else strong_sell

    passed = score >= SCALP_MIN_SCORE and len(avoid) == 0

    return {
        "direction":  direction,
        "score":      score,
        "buy_score":  buy_score,
        "sell_score": sell_score,
        "passed":     passed,
        "strong":     strong,
        "avoid":      avoid,
        "conditions": conditions,
        "rsi":        {"1h": h1_rsi, "15m": m15_rsi, "5m": m5_rsi, "1m": m1_rsi},
        "min_score":  SCALP_MIN_SCORE,
    }

def _log_trade(entry: dict):
    global TRADE_LOG
    TRADE_LOG.insert(0, entry)
    if len(TRADE_LOG) > MAX_LOG_ENTRIES:
        TRADE_LOG = TRADE_LOG[:MAX_LOG_ENTRIES]

# Symbol name map:  "EUR/USD"  →  "EURUSD"
def mt5_sym(pair: str) -> str:
    return pair.replace("/", "")

# Dashboard slash notation:  "EURUSD" → "EUR/USD"
def dash_sym(sym: str) -> str:
    """Best-effort: EURUSD → EUR/USD, USDJPY → USD/JPY, etc."""
    majors = ["EUR","GBP","USD","AUD","NZD","CAD","CHF","JPY",
              "MXN","TRY","SGD","NOK","SEK","ZAR","HKD"]
    for base in majors:
        if sym.startswith(base) and len(sym) > len(base):
            return base + "/" + sym[len(base):]
    return sym

# Timeframe mapping
TF_MAP = {}
if MT5_AVAILABLE:
    TF_MAP = {
        "1m":  mt5.TIMEFRAME_M1,
        "5m":  mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1h":  mt5.TIMEFRAME_H1,
        "4h":  mt5.TIMEFRAME_H4,
        "1d":  mt5.TIMEFRAME_D1,
    }
else:
    TF_MAP = {k: k for k in ["1m","5m","15m","30m","1h","4h","1d"]}

# Pip sizes for pip-spread calculation
PIP_SIZES = {
    "JPY": 0.01,   # pairs with JPY as quote
}
DEFAULT_PIP = 0.0001

def pip_size(symbol: str) -> float:
    """Return the pip size for a symbol.
    Prefers MT5 symbol_info().point so indices/crypto/metals get the right value.
    Falls back to the hardcoded table when MT5 is unavailable.
    """
    if MT5_AVAILABLE and _mt5_connected:
        info = mt5.symbol_info(symbol)
        if info is not None and info.point > 0:
            # 5-digit forex & JPY pairs: 1 pip = 10 × point
            # Indices, metals, crypto:   1 pip = 1 × point
            if info.digits in (3, 5):
                return info.point * 10
            return info.point
    for key, size in PIP_SIZES.items():
        if symbol.endswith(key):
            return size
    return DEFAULT_PIP

# ══════════════════════════════════════════════════════════════════
#  SWING HIGH / LOW DETECTION  (pivot-based, 2-bar confirmation)
# ══════════════════════════════════════════════════════════════════

H4_LOOKBACK = 20    # bars to scan on H4
D1_LOOKBACK = 20    # bars to scan on D1
PIVOT_LEN   = 2     # bars each side required to confirm pivot
CONFLUENCE_PCT = 0.002   # 0.2%  — H4 & D1 level within this % → confluent

# ── 200 EMA Trend Filter ──────────────────────────────────────────
EMA_TF     = "4h"    # timeframe for trend bias EMA
EMA_PERIOD = 200     # period

# ── HTF Veto ─────────────────────────────────────────────────────
# Both 4H AND 1D must not be in opposing territory to pass veto.
# i.e. if both 4H and 1D vote SELL → BUY trades are blocked (and vice versa).
HTF_VETO_TFS = ("4h", "1d")


def _find_swing_lows(candles: list, n_bars: int, pivot: int = PIVOT_LEN) -> list:
    """Return list of swing-low prices (oldest → newest) in last n_bars."""
    bars = candles[-n_bars:] if len(candles) >= n_bars else candles
    lows = []
    for i in range(pivot, len(bars) - pivot):
        low = bars[i]["low"]
        if (all(low <= bars[i - j]["low"] for j in range(1, pivot + 1)) and
                all(low <= bars[i + j]["low"] for j in range(1, pivot + 1))):
            lows.append(low)
    return lows


def _find_swing_highs(candles: list, n_bars: int, pivot: int = PIVOT_LEN) -> list:
    """Return list of swing-high prices (oldest → newest) in last n_bars."""
    bars = candles[-n_bars:] if len(candles) >= n_bars else candles
    highs = []
    for i in range(pivot, len(bars) - pivot):
        high = bars[i]["high"]
        if (all(high >= bars[i - j]["high"] for j in range(1, pivot + 1)) and
                all(high >= bars[i + j]["high"] for j in range(1, pivot + 1))):
            highs.append(high)
    return highs


def _confluent_levels(a_list: list, b_list: list, ref_price: float) -> list:
    """
    Return levels where an A-list price is within CONFLUENCE_PCT of a B-list price.
    Uses the average of the two as the confluent level.
    """
    tol = ref_price * CONFLUENCE_PCT
    confluent = []
    for a in a_list:
        for b in b_list:
            if abs(a - b) <= tol:
                confluent.append((a + b) / 2)
    return confluent


def calc_swing_sl_tp(symbol: str, direction: str, entry: float):
    """
    Derive SL and TP prices from HTF swing structure.

    Priority per level:
      1. Confluent H4 + D1 swing  (highest confluence)
      2. H4 swing only
      3. D1 swing only
      4. Fallback: max(20 pips, 0.15% of price) — safe floor for all instruments

    BUY  → SL = nearest swing low  below entry | TP = nearest swing high above entry
    SELL → SL = nearest swing high above entry | TP = nearest swing low  below entry

    Swing levels closer than MIN_SL_PCT of entry are discarded — prevents
    dangerously tight stops on crypto/indices where nearby pivots can be
    just a few ticks from current price (e.g. USTEC 2-point SL).
    """
    ps = pip_size(symbol)

    # ── Minimum meaningful SL / TP distances ────────────────────────
    # Floor = max(20 pips, 0.15% of entry)  → covers all asset classes:
    #   EURUSD : max(0.0020, 0.0016) = 0.0020  (~20 pips)
    #   XAUUSD : max(0.0020, 2.85)   = 2.85    (~28 pips)
    #   USTEC  : max(0.0020, 43.7)   = 43.7    (~44 index points)
    #   SOLUSD : max(0.0020, 0.138)  = 0.138   (~13.8 pts)
    MIN_SL_PCT = 0.0015   # 0.15% of price
    MIN_TP_PCT = 0.0030   # 0.30% of price  (1:2 structure floor)
    min_sl_dist = max(20 * ps, entry * MIN_SL_PCT)
    min_tp_dist = max(40 * ps, entry * MIN_TP_PCT)

    # ── Fetch HTF candles (extra buffer for pivot confirmation) ──────
    h4_raw = fetch_candles(symbol, "4h", H4_LOOKBACK + PIVOT_LEN * 2 + 5)
    d1_raw = fetch_candles(symbol, "1d", D1_LOOKBACK + PIVOT_LEN * 2 + 5)

    h4_lows  = _find_swing_lows (h4_raw, H4_LOOKBACK) if h4_raw else []
    h4_highs = _find_swing_highs(h4_raw, H4_LOOKBACK) if h4_raw else []
    d1_lows  = _find_swing_lows (d1_raw, D1_LOOKBACK) if d1_raw else []
    d1_highs = _find_swing_highs(d1_raw, D1_LOOKBACK) if d1_raw else []

    # Discard swing levels that are too close to entry — a pivot only
    # 2 USTEC points or 0.05 SOL from current price is not meaningful structure.
    h4_lows  = [l for l in h4_lows  if entry - l >= min_sl_dist]
    h4_highs = [h for h in h4_highs if h - entry >= min_sl_dist]
    d1_lows  = [l for l in d1_lows  if entry - l >= min_sl_dist]
    d1_highs = [h for h in d1_highs if h - entry >= min_sl_dist]

    def _best_level(candidates_h4, candidates_d1, pick_fn):
        """pick_fn = max (nearest below entry) or min (nearest above entry)."""
        confluent = _confluent_levels(candidates_h4, candidates_d1, entry)
        if confluent:
            return round(pick_fn(confluent), 6), "H4+D1"
        if candidates_h4:
            return round(pick_fn(candidates_h4), 6), "H4"
        if candidates_d1:
            return round(pick_fn(candidates_d1), 6), "D1"
        return None, "FALLBACK"

    if direction == "BUY":
        below_lows_h4  = [l for l in h4_lows  if l < entry]
        below_lows_d1  = [l for l in d1_lows  if l < entry]
        above_highs_h4 = [h for h in h4_highs if h > entry]
        above_highs_d1 = [h for h in d1_highs if h > entry]

        sl_price, sl_src = _best_level(below_lows_h4,  below_lows_d1,  max)
        tp_price, tp_src = _best_level(above_highs_h4, above_highs_d1, min)
    else:  # SELL
        above_highs_h4 = [h for h in h4_highs if h > entry]
        above_highs_d1 = [h for h in d1_highs if h > entry]
        below_lows_h4  = [l for l in h4_lows  if l < entry]
        below_lows_d1  = [l for l in d1_lows  if l < entry]

        sl_price, sl_src = _best_level(above_highs_h4, above_highs_d1, min)
        tp_price, tp_src = _best_level(below_lows_h4,  below_lows_d1,  max)

    # ── Fallbacks — % floor, not raw pips ───────────────────────────
    if sl_price is None:
        sl_price = round(entry - min_sl_dist, 6) if direction == "BUY" \
                   else round(entry + min_sl_dist, 6)
        sl_src   = "FALLBACK"
    if tp_price is None:
        tp_price = round(entry + min_tp_dist, 6) if direction == "BUY" \
                   else round(entry - min_tp_dist, 6)
        tp_src   = "FALLBACK"

    sl_pips = round(abs(entry - sl_price) / ps, 1)
    tp_pips = round(abs(tp_price - entry) / ps, 1)

    print(f"[SWING] {symbol} {direction}  entry={entry}  "
          f"SL={sl_price} ({sl_pips}p, {sl_src})  "
          f"TP={tp_price} ({tp_pips}p, {tp_src})")

    return sl_price, tp_price, sl_pips, tp_pips, sl_src, tp_src


# ══════════════════════════════════════════════════════════════════
#  200 EMA TREND FILTER
#  Returns macro bias from the 4H 200 EMA.
#  ► BUY   = price above EMA  → only long trades permitted
#  ► SELL  = price below EMA  → only short trades permitted
#  ► NEUTRAL = not enough candles / MT5 unavailable → no block
# ══════════════════════════════════════════════════════════════════

def calc_ema(closes: list, period: int) -> float | None:
    """Wilder-style EMA. Returns None if not enough data."""
    if len(closes) < period:
        return None
    k   = 2.0 / (period + 1)
    ema = sum(closes[:period]) / period          # seed with SMA
    for price in closes[period:]:
        ema = price * k + ema * (1.0 - k)
    return ema


def get_ema_bias(symbol: str) -> str:
    """
    Fetch EMA_PERIOD bars on EMA_TF (4H 200 EMA by default).
    Compare the last close to the EMA.
    Returns 'BUY', 'SELL', or 'NEUTRAL'.
    """
    candles = fetch_candles(symbol, EMA_TF, EMA_PERIOD + 10)
    if not candles or len(candles) < EMA_PERIOD:
        return "NEUTRAL"                         # not enough data → don't block
    closes = [c["close"] for c in candles]
    ema    = calc_ema(closes, EMA_PERIOD)
    if ema is None:
        return "NEUTRAL"
    bias = "BUY" if closes[-1] > ema else "SELL"
    print(f"[EMA] {symbol}  price={closes[-1]:.6f}  200 EMA({EMA_TF})={ema:.6f}  bias={bias}")
    return bias

# ── MT5 connection with auto-reconnect ─────────────────────────────
_mt5_connected = False

def ensure_mt5():
    global _mt5_connected
    if not MT5_AVAILABLE:
        return False
    if _mt5_connected and mt5.terminal_info() is not None:
        return True
    _mt5_connected = False
    if mt5.initialize():
        _mt5_connected = True
        print(f"[MT5] Connected — {mt5.terminal_info().name}")
    else:
        print(f"[MT5] Connection failed: {mt5.last_error()}")
    return _mt5_connected

# ── RSI ─────────────────────────────────────────────────────────────
def calc_rsi(closes: list, period: int = RSI_PERIOD) -> float | None:
    if len(closes) < period + 1:
        return None
    gains, losses = 0.0, 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    avg_g = gains / period
    avg_l = losses / period
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        avg_g = (avg_g * (period - 1) + max(d, 0)) / period
        avg_l = (avg_l * (period - 1) + max(-d, 0)) / period
    if avg_l == 0:
        return 100.0
    return round(100 - 100 / (1 + avg_g / avg_l), 2)

def get_zone(rsi: float) -> str:
    if rsi >= 70: return "OVERBOUGHT"
    if rsi >= 60: return "STRONG"
    if rsi >= 50: return "NEUTRAL"
    if rsi >= 30: return "WEAK"
    return "OVERSOLD"

# ── Get candles from MT5 ────────────────────────────────────────────
def fetch_candles(symbol: str, tf: str, limit: int = 100) -> list[dict] | None:
    """Returns list of {time, open, high, low, close, volume} or None on error."""
    if not ensure_mt5():
        return None
    mt5_tf = TF_MAP.get(tf)
    if mt5_tf is None:
        return None
    rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, limit)
    if rates is None or len(rates) == 0:
        return None
    result = []
    for r in rates:
        result.append({
            "time":   int(r["time"]) * 1000,   # ms for JS Date
            "open":   float(r["open"]),
            "high":   float(r["high"]),
            "low":    float(r["low"]),
            "close":  float(r["close"]),
            "volume": float(r["tick_volume"]),
        })
    return result

# ── ICT levels from daily candles ───────────────────────────────────
def calc_ict_levels(daily_candles: list[dict]) -> dict:
    """PDH/PDL, PWH/PWL, PMH/PML, NYMID from daily OHLCV list (oldest→newest)."""
    if not daily_candles or len(daily_candles) < 2:
        return {}
    last  = len(daily_candles) - 1
    prev  = last - 1

    PDH = daily_candles[prev]["high"]
    PDL = daily_candles[prev]["low"]

    week_slice  = daily_candles[max(0, last - 8) : last]
    month_slice = daily_candles[max(0, last - 30): last]

    PWH = max(c["high"] for c in week_slice)  if week_slice  else None
    PWL = min(c["low"]  for c in week_slice)  if week_slice  else None
    PMH = max(c["high"] for c in month_slice) if month_slice else None
    PML = min(c["low"]  for c in month_slice) if month_slice else None

    NYMID  = (PDH + PDL) / 2 if PDH and PDL else None
    BSMID  = (PWH + PWL) / 2 if PWH and PWL else None

    return {
        "PDH":   round(PDH,  6) if PDH  else None,
        "PDL":   round(PDL,  6) if PDL  else None,
        "PWH":   round(PWH,  6) if PWH  else None,
        "PWL":   round(PWL,  6) if PWL  else None,
        "PMH":   round(PMH,  6) if PMH  else None,
        "PML":   round(PML,  6) if PML  else None,
        "NYMID": round(NYMID,6) if NYMID else None,
        "BSMID": round(BSMID,6) if BSMID else None,
    }

# ── 24h change ──────────────────────────────────────────────────────
def calc_24h_change(symbol: str) -> float:
    """Returns % change over the last completed daily bar."""
    if not ensure_mt5():
        return 0.0
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_D1, 0, 3)
    if rates is None or len(rates) < 2:
        return 0.0
    prev_close = float(rates[-2]["close"])
    last_close = float(rates[-1]["close"])
    if prev_close == 0:
        return 0.0
    return round((last_close - prev_close) / prev_close * 100, 4)

# ── Live spread ──────────────────────────────────────────────────────
def live_spread_pips(symbol: str) -> float:
    """Returns spread in pips from live tick."""
    if not ensure_mt5():
        return 0.0
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return 0.0
    spread_raw = tick.ask - tick.bid
    return round(spread_raw / pip_size(symbol), 1)

# ══════════════════════════════════════════════════════════════════
#  POSITION MILESTONE MONITOR
#  Tracks every bot-opened position and applies:
#    50 % of TP pips  ->  close 50 % volume  +  move SL to Break-Even
#    60 % of TP pips  ->  move SL to 30 % profit price
#    80 % of TP pips  ->  close 100 % remaining volume
# ══════════════════════════════════════════════════════════════════

import threading

TRADE_META      = {}   # pos_id -> {symbol, direction, entry, sl, tp, tp_pips, lot}
MILESTONE_STATE = {}   # pos_id -> {m50: bool, m60: bool, m80: bool}


def _modify_sl(symbol: str, ticket: int, new_sl: float, new_tp: float) -> bool:
    """Move SL (and keep existing TP) on an open position."""
    if not MT5_AVAILABLE:
        return False
    req = {
        "action":   mt5.TRADE_ACTION_SLTP,
        "symbol":   symbol,
        "position": ticket,
        "sl":       round(new_sl, 6),
        "tp":       round(new_tp, 6),
    }
    res = mt5.order_send(req)
    ok  = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
    if not ok:
        print(f"[MONITOR] SL modify failed for #{ticket}: {res}")
    return ok


def _partial_close(symbol: str, ticket: int, volume: float, direction: str) -> bool:
    """Close `volume` lots of an open position (opposite-side market order)."""
    if not MT5_AVAILABLE:
        return False
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False
    close_type  = mt5.ORDER_TYPE_SELL if direction == "BUY" else mt5.ORDER_TYPE_BUY
    close_price = tick.bid             if direction == "BUY" else tick.ask
    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       symbol,
        "volume":       round(volume, 2),
        "type":         close_type,
        "position":     ticket,
        "price":        close_price,
        "deviation":    DEVIATION,
        "magic":        88888,
        "comment":      "milestone partial",
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    res = mt5.order_send(req)
    ok  = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
    if not ok:
        print(f"[MONITOR] Partial close failed for #{ticket}: {res}")
    return ok


def _full_close(symbol: str, ticket: int, volume: float, direction: str) -> bool:
    """Close entire remaining volume of a position."""
    return _partial_close(symbol, ticket, volume, direction)


def _position_monitor_loop():
    """Background thread -- checks milestones every 5 seconds."""
    print("[MONITOR] Position milestone monitor started.")
    while True:
        time.sleep(5)
        if not MT5_AVAILABLE or not _mt5_connected:
            continue
        try:
            positions = mt5.positions_get()
            if positions is None:
                continue

            # Build set of live tickets for cleanup
            live_tickets = {p.ticket for p in positions}

            # Prune closed positions from state
            for tid in list(MILESTONE_STATE.keys()):
                if tid not in live_tickets:
                    MILESTONE_STATE.pop(tid, None)
                    TRADE_META.pop(tid, None)

            for pos in positions:
                if pos.magic != 88888:
                    continue   # not our bot's trade

                ticket    = pos.ticket
                symbol    = pos.symbol
                direction = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
                volume    = pos.volume

                # Ensure milestone state exists (handles restart recovery)
                if ticket not in MILESTONE_STATE:
                    ps_val   = pip_size(symbol)
                    tp_price = pos.tp
                    en_price = pos.price_open
                    tp_pips  = abs(tp_price - en_price) / ps_val if tp_price and en_price else 40
                    TRADE_META[ticket] = {
                        "symbol":    symbol,
                        "direction": direction,
                        "entry":     en_price,
                        "sl":        pos.sl,
                        "tp":        tp_price,
                        "tp_pips":   tp_pips,
                        "lot":       volume,
                    }
                    MILESTONE_STATE[ticket] = {"m50": False, "m60": False, "m80": False}

                meta  = TRADE_META[ticket]
                state = MILESTONE_STATE[ticket]
                ps    = pip_size(symbol)

                # Current profit in pips
                tick = mt5.symbol_info_tick(symbol)
                if tick is None:
                    continue
                cur_price   = tick.bid if direction == "BUY" else tick.ask
                entry       = meta["entry"]
                profit_pips = (cur_price - entry) / ps if direction == "BUY" \
                              else (entry - cur_price) / ps

                tp_pips  = meta["tp_pips"]
                tp_price = meta["tp"]

                # ---- Milestone 80%: close all remaining ---------------
                if not state["m80"] and profit_pips >= tp_pips * 0.80:
                    print(f"[MONITOR] #{ticket} hit 80% ({profit_pips:.1f} pips) -- closing all {volume} lots")
                    ok = _full_close(symbol, ticket, volume, direction)
                    if ok:
                        state["m80"] = True
                    continue   # position closed; skip further checks

                # ---- Milestone 60%: SL -> 30% profit price ------------
                if not state["m60"] and profit_pips >= tp_pips * 0.60:
                    lock_pips = tp_pips * 0.30
                    new_sl = round(entry + lock_pips * ps, 6) if direction == "BUY" \
                             else round(entry - lock_pips * ps, 6)
                    print(f"[MONITOR] #{ticket} hit 60% -- SL -> 30% profit ({new_sl})")
                    ok = _modify_sl(symbol, ticket, new_sl, tp_price)
                    if ok:
                        state["m60"] = True

                # ---- Milestone 50%: close 50% + SL to BE --------------
                if not state["m50"] and profit_pips >= tp_pips * 0.50:
                    half_vol = round(volume / 2, 2)
                    print(f"[MONITOR] #{ticket} hit 50% -- closing {half_vol} lots, SL -> BE ({entry})")
                    closed = _partial_close(symbol, ticket, half_vol, direction)
                    if closed:
                        _modify_sl(symbol, ticket, entry, tp_price)
                        state["m50"] = True

        except Exception as exc:
            print(f"[MONITOR] Error in monitor loop: {exc}")


# ══════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════

@app.route("/api/status")
def api_status():
    connected = ensure_mt5()
    info = {}
    if connected and MT5_AVAILABLE:
        ti = mt5.terminal_info()
        ai = mt5.account_info()
        info = {
            "terminal": ti.name if ti else "Unknown",
            "build":    ti.build if ti else 0,
            "server":   ai.server if ai else "—",
            "account":  ai.login  if ai else 0,
        }
    return jsonify({
        "connected": connected,
        "mt5_available": MT5_AVAILABLE,
        "info": info,
        "timestamp": int(time.time() * 1000),
    })


@app.route("/api/scan")
def api_scan():
    """
    Query params:
      pairs  = comma-separated MT5 symbol list, e.g. EURUSD,GBPUSD
      tf     = timeframe string, e.g. 1h  (default: 1h)
    Returns array of {symbol, price, change24h, rsi, zone, spread}
    """
    tf_str   = request.args.get("tf", "1h").lower()
    raw_pairs = request.args.get("pairs", "")
    symbols  = [s.strip() for s in raw_pairs.split(",") if s.strip()]

    if not symbols:
        return jsonify({"error": "No pairs specified"}), 400

    if not ensure_mt5():
        return jsonify({"error": "MT5 not connected", "connected": False}), 503

    results = []
    for sym in symbols:
        try:
            candles = fetch_candles(sym, tf_str, 50)
            if not candles:
                continue

            closes = [c["close"] for c in candles]
            rsi    = calc_rsi(closes)
            zone   = get_zone(rsi) if rsi is not None else "NEUTRAL"
            price  = candles[-1]["close"]
            change = calc_24h_change(sym)
            spread = live_spread_pips(sym)

            results.append({
                "symbol":    sym,
                "dashSymbol": dash_sym(sym),   # "EUR/USD" form for the HTML
                "price":     round(price, 6),
                "change24h": change,
                "rsi":       rsi,
                "zone":      zone,
                "spread":    spread,
            })
        except Exception as e:
            print(f"[SCAN] Error on {sym}: {e}")

    return jsonify({
        "connected": True,
        "tf": tf_str,
        "count": len(results),
        "data": results,
        "timestamp": int(time.time() * 1000),
    })


@app.route("/api/candles")
def api_candles():
    """
    Query params:
      symbol  = MT5 symbol, e.g. EURUSD
      tf      = timeframe, e.g. 1h
      limit   = number of candles (default 100)
    Returns {candles:[...], levels:{PDH,PDL,...}, symbol, tf}
    """
    symbol = request.args.get("symbol", "").strip()
    tf_str = request.args.get("tf", "1h").lower()
    limit  = int(request.args.get("limit", 100))

    if not symbol:
        return jsonify({"error": "symbol required"}), 400
    if not ensure_mt5():
        return jsonify({"error": "MT5 not connected", "connected": False}), 503

    candles = fetch_candles(symbol, tf_str, limit)
    if not candles:
        return jsonify({"error": f"No data for {symbol} {tf_str}"}), 404

    # ICT levels: always fetch 35 daily bars
    daily   = fetch_candles(symbol, "1d", 35)
    levels  = calc_ict_levels(daily) if daily else {}

    return jsonify({
        "symbol":  symbol,
        "tf":      tf_str,
        "candles": candles,
        "levels":  levels,
        "count":   len(candles),
        "timestamp": int(time.time() * 1000),
    })


@app.route("/api/multitf")
def api_multitf():
    """
    Query params:
      symbol = MT5 symbol, e.g. EURUSD
    Returns RSI for all 6 timeframes: 1m, 5m, 15m, 1h, 4h, 1d
    """
    symbol = request.args.get("symbol", "").strip()
    if not symbol:
        return jsonify({"error": "symbol required"}), 400
    if not ensure_mt5():
        return jsonify({"error": "MT5 not connected", "connected": False}), 503

    TFS = ["1m", "5m", "15m", "1h", "4h", "1d"]
    results = []
    for tf in TFS:
        candles = fetch_candles(symbol, tf, 50)
        rsi = None
        zone = None
        if candles:
            closes = [c["close"] for c in candles]
            rsi  = calc_rsi(closes)
            zone = get_zone(rsi) if rsi is not None else None
        results.append({"tf": tf, "rsi": rsi, "zone": zone})

    price  = None
    change = calc_24h_change(symbol)
    spread = live_spread_pips(symbol)

    # get current price from 1h last close
    h1 = fetch_candles(symbol, "1h", 2)
    if h1:
        price = round(h1[-1]["close"], 6)

    return jsonify({
        "symbol":    symbol,
        "dashSymbol": dash_sym(symbol),
        "price":     price,
        "change24h": change,
        "spread":    spread,
        "timeframes": results,
        "timestamp": int(time.time() * 1000),
    })


@app.route("/api/consensus")
def api_consensus():
    """
    Query params:
      symbol  = MT5 symbol, e.g. EURUSD
    Returns per-TF vote breakdown + gate result (4-of-6 consensus).
    """
    symbol = request.args.get("symbol", "").strip()
    if not symbol:
        return jsonify({"error": "symbol required"}), 400
    if not ensure_mt5():
        return jsonify({"error": "MT5 not connected", "connected": False}), 503

    votes = []
    buy_count  = 0
    sell_count = 0

    for tf in GATE_TFS:
        candles = fetch_candles(symbol, tf, 50)
        rsi     = None
        zone    = None
        vote    = "NEUTRAL"
        if candles:
            closes = [c["close"] for c in candles]
            rsi    = calc_rsi(closes)
            zone   = get_zone(rsi) if rsi is not None else None
            vote   = _classify_tf_vote(rsi)
        votes.append({"tf": tf, "rsi": rsi, "zone": zone, "vote": vote})
        if vote == "BUY":
            buy_count  += 1
        elif vote == "SELL":
            sell_count += 1

    gate_direction = None
    gate_votes     = 0
    gate_passed    = False

    if buy_count >= GATE_THRESHOLD:
        gate_direction = "BUY"
        gate_votes     = buy_count
        gate_passed    = True
    elif sell_count >= GATE_THRESHOLD:
        gate_direction = "SELL"
        gate_votes     = sell_count
        gate_passed    = True
    else:
        gate_votes = max(buy_count, sell_count)

    return jsonify({
        "symbol":     symbol,
        "dashSymbol": dash_sym(symbol),
        "timeframes": votes,
        "gate": {
            "passed":    gate_passed,
            "direction": gate_direction,
            "votes":     gate_votes,
            "threshold": GATE_THRESHOLD,
            "total":     len(GATE_TFS),
            "buy_count":  buy_count,
            "sell_count": sell_count,
        },
        "timestamp": int(time.time() * 1000),
    })


@app.route("/api/scalping")
def api_scalping():
    """
    4-Timeframe Scalping RSI Strategy Analysis
    ──────────────────────────────────────────
    Query params:
      symbol = MT5 symbol (e.g. EURUSD)

    Timeframe cascade:
      1H  (40%) → trend filter
      15M (30%) → setup confirmation
      5M  (20%) → entry zone (pullback / premium)
      1M  (10%) → precision trigger

    BUY  conditions:  1H>55, 15M>50+rising, 5M in 40–50+bouncing, 1M>50
    SELL conditions:  1H<45, 15M<50+falling, 5M in 50–60+rejecting, 1M<50
    Execute if score >= 80 and no avoid conditions.

    Response:
      { symbol, price, analysis: {direction, score, passed, strong,
        avoid, conditions, rsi}, rsi_data, timestamp }
    """
    symbol = request.args.get("symbol", "").strip().upper()
    if not symbol:
        return jsonify({"error": "symbol required"}), 400
    if not ensure_mt5():
        return jsonify({"error": "MT5 not connected", "connected": False}), 503

    rsi_data: dict = {}
    for tf in SCALP_TFS:
        current, prev = _calc_rsi_and_prev(symbol, tf)
        rsi_data[tf] = {"rsi": current, "prev_rsi": prev}

    analysis = eval_scalping_score(rsi_data)

    # Current price from 1H candles
    price = None
    h1_c  = fetch_candles(symbol, "1h", 2)
    if h1_c:
        price = round(h1_c[-1]["close"], 6)

    print(
        f"[SCALPING] {symbol}  dir={analysis['direction']}  "
        f"score={analysis['score']}  passed={analysis['passed']}  "
        f"1H={rsi_data['1h']['rsi']}  15M={rsi_data['15m']['rsi']}  "
        f"5M={rsi_data['5m']['rsi']}  1M={rsi_data['1m']['rsi']}"
    )

    return jsonify({
        "symbol":     symbol,
        "dashSymbol": dash_sym(symbol),
        "price":      price,
        "analysis":   analysis,
        "rsi_data":   rsi_data,
        "timestamp":  int(time.time() * 1000),
    })


@app.route("/api/autotrade", methods=["POST"])
def api_autotrade():
    """
    Body (JSON):
      symbol     — MT5 symbol, e.g. EURUSD
      direction  — "BUY" or "SELL"
      lot        — (optional) lot size override; default = Min Lot × 2 from CSV
      skip_gate  — (bool, default false) bypass 4/6 RSI consensus gate

    SL and TP are derived automatically from HTF swing confluence (H4 + D1).
    Priority: confluent H4+D1 level → H4 only → D1 only → fixed fallback.
    Returns trade result or gate rejection.
    """
    body = request.get_json(silent=True) or {}
    symbol     = body.get("symbol", "").strip().upper()
    direction  = body.get("direction", "").strip().upper()
    # Use min lot × 2 from CSV for this symbol; fall back to request value × 2
    _req_lot   = float(body.get("lot", MIN_LOT_MAP.get(symbol, 0.01) / 2))
    lot        = MIN_LOT_MAP.get(symbol, round(_req_lot * 2, 8))  # ← CSV min lot × 2
    skip_gate  = bool(body.get("skip_gate", False))
    # SL / TP are now derived from HTF swing structure (not fixed pips)

    if not symbol or direction not in ("BUY", "SELL"):
        return jsonify({"error": "symbol and direction (BUY|SELL) required"}), 400
    if lot <= 0 or lot > 100:
        return jsonify({"error": "lot must be between 0.01 and 100"}), 400

    if not ensure_mt5():
        return jsonify({"error": "MT5 not connected", "connected": False}), 503

    # ── Validate lot against MT5 actual symbol constraints ────────
    # CSV min-lot values can be stale/wrong for crypto & indices.
    # Always clamp to what MT5 reports as volume_min / volume_step / volume_max.
    if MT5_AVAILABLE and ensure_mt5():
        sym_info = mt5.symbol_info(symbol)
        if sym_info is not None:
            vol_min  = sym_info.volume_min
            vol_max  = sym_info.volume_max
            vol_step = sym_info.volume_step if sym_info.volume_step > 0 else 0.01
            # Round UP to the nearest valid step so we never go below minimum
            lot = math.ceil(round(lot / vol_step, 8)) * vol_step
            lot = max(lot, vol_min)
            lot = min(lot, vol_max)
            lot = round(lot, 8)
            print(f"[AUTOTRADE] {symbol} lot validated → {lot} "
                  f"(min={vol_min}, step={vol_step}, max={vol_max})")
        else:
            print(f"[AUTOTRADE] {symbol} symbol_info not available — using raw lot {lot}")

    if lot > 100:
        return jsonify({"error": "lot must be between minimum and 100"}), 400

    # ── Step 0: Reject if position already open for this symbol ──
    if MT5_AVAILABLE and ensure_mt5():
        existing = mt5.positions_get(symbol=symbol)
        if existing:
            bot_positions = [p for p in existing if p.magic == 88888]
            if bot_positions:
                reason = f"Position already open for {symbol} (ticket #{bot_positions[0].ticket})"
                print(f"[AUTOTRADE] Blocked — {reason}")
                return jsonify({
                    "success":    False,
                    "gate_passed": False,
                    "trade": {
                        "symbol":    symbol,
                        "direction": direction,
                        "status":    "BLOCKED",
                        "reason":    reason,
                    }
                }), 200

    # ── Step 0b: 200 EMA Trend Filter ────────────────────────────
    ema_bias = get_ema_bias(symbol)
    if ema_bias != "NEUTRAL" and ema_bias != direction and not skip_gate:
        reason = (
            f"EMA filter blocked: {symbol} price is "
            f"{'above' if ema_bias == 'BUY' else 'below'} the {EMA_TF} {EMA_PERIOD} EMA "
            f"(macro bias = {ema_bias}). {direction} trade not permitted."
        )
        print(f"[AUTOTRADE] {reason}")
        ema_block_entry = {
            "id":         str(uuid.uuid4())[:8],
            "timestamp":  int(time.time() * 1000),
            "datetime":   datetime.now(timezone.utc).isoformat(),
            "symbol":     symbol,
            "direction":  direction,
            "lot":        lot,
            "sl_pips":    None,
            "tp_pips":    None,
            "status":     "EMA_BLOCKED",
            "ema_bias":   ema_bias,
            "reason":     reason,
        }
        _log_trade(ema_block_entry)
        return jsonify({"success": False, "gate_passed": False,
                        "trade": ema_block_entry, "ema_bias": ema_bias}), 200

    # ── Step 1: Consensus gate check ──────────────────────────────
    buy_count = sell_count = 0
    gate_votes_detail = []
    for tf in GATE_TFS:
        candles = fetch_candles(symbol, tf, 50)
        rsi = None
        if candles:
            closes = [c["close"] for c in candles]
            rsi = calc_rsi(closes)
        vote = _classify_tf_vote(rsi)
        gate_votes_detail.append({"tf": tf, "rsi": rsi, "vote": vote})
        if vote == "BUY":  buy_count  += 1
        if vote == "SELL": sell_count += 1

    gate_count   = buy_count if direction == "BUY" else sell_count
    gate_passed  = gate_count >= GATE_THRESHOLD

    # ── Step 1b: HTF Veto ─────────────────────────────────────────
    # Block if BOTH 4H and 1D are voting against the signal direction.
    # (Even if 4/6 gate passes via LTFs, we won't fight the HTF trend.)
    htf_vote_map = {v["tf"]: v["vote"] for v in gate_votes_detail}
    htf_opposing = [tf for tf in HTF_VETO_TFS
                    if htf_vote_map.get(tf) not in (direction, "NEUTRAL")]
    htf_vetoed   = len(htf_opposing) == len(HTF_VETO_TFS)   # ALL HTFs oppose

    if htf_vetoed and not skip_gate:
        h4_rsi = next((v["rsi"] for v in gate_votes_detail if v["tf"] == "4h"), None)
        d1_rsi = next((v["rsi"] for v in gate_votes_detail if v["tf"] == "1d"), None)
        reason = (
            f"HTF Veto: both 4H (RSI {h4_rsi}) and 1D (RSI {d1_rsi}) "
            f"oppose {direction}. Trade blocked to avoid counter-trend entry."
        )
        print(f"[AUTOTRADE] {reason}")
        veto_entry = {
            "id":          str(uuid.uuid4())[:8],
            "timestamp":   int(time.time() * 1000),
            "datetime":    datetime.now(timezone.utc).isoformat(),
            "symbol":      symbol,
            "direction":   direction,
            "lot":         lot,
            "sl_pips":     None,
            "tp_pips":     None,
            "status":      "HTF_VETOED",
            "ema_bias":    ema_bias,
            "gate_votes":  gate_count,
            "gate_total":  len(GATE_TFS),
            "htf_4h_rsi":  h4_rsi,
            "htf_1d_rsi":  d1_rsi,
            "reason":      reason,
            "votes":       gate_votes_detail,
        }
        _log_trade(veto_entry)
        return jsonify({"success": False, "gate_passed": False,
                        "trade": veto_entry, "votes": gate_votes_detail,
                        "htf_vetoed": True}), 200

    if not gate_passed and not skip_gate:
        reject_entry = {
            "id":         str(uuid.uuid4())[:8],
            "timestamp":  int(time.time() * 1000),
            "datetime":   datetime.now(timezone.utc).isoformat(),
            "symbol":     symbol,
            "direction":  direction,
            "lot":        lot,
            "sl_pips":    None,
            "tp_pips":    None,
            "status":     "GATE_REJECTED",
            "ema_bias":   ema_bias,
            "gate_votes": gate_count,
            "gate_total": len(GATE_TFS),
            "reason":     f"Gate requires {GATE_THRESHOLD}/6 {direction} votes, got {gate_count}.",
        }
        _log_trade(reject_entry)
        return jsonify({"success": False, "gate_passed": False,
                        "trade": reject_entry, "votes": gate_votes_detail}), 200

    # ── Step 2: Get live tick for price ───────────────────────────
    tick = mt5.symbol_info_tick(symbol) if MT5_AVAILABLE else None
    if tick is None:
        return jsonify({"error": f"No tick data for {symbol}"}), 503

    exec_price = tick.ask if direction == "BUY" else tick.bid

    # ── Step 2b: Derive SL / TP from HTF swing confluence ─────────
    sl_price, tp_price, sl_pips, tp_pips, sl_src, tp_src = calc_swing_sl_tp(
        symbol, direction, exec_price
    )

    # ── Step 2c: Normalise SL/TP to symbol precision & stop distance ──
    # MT5 rejects orders where SL/TP prices have more decimal places
    # than the symbol allows, or are closer than stops_level * point.
    #
    # KEY RULE (often missed):
    #   BUY  position → SL validated against BID,  TP validated against ASK
    #   SELL position → SL validated against ASK,  TP validated against BID
    # Using the wrong price here causes [Invalid stops] on wide-spread
    # instruments like crypto and exotic pairs.
    if MT5_AVAILABLE:
        sym_info = mt5.symbol_info(symbol)
        if sym_info is not None:
            digits   = sym_info.digits
            pt       = sym_info.point
            min_dist = sym_info.trade_stops_level * pt

            # Re-fetch tick for freshest bid/ask at normalisation time
            _vtick  = mt5.symbol_info_tick(symbol)
            cur_bid = _vtick.bid if _vtick else exec_price
            cur_ask = _vtick.ask if _vtick else exec_price

            def _norm(price: float) -> float:
                return round(price, digits)

            sl_price = _norm(sl_price)
            tp_price = _norm(tp_price)

            # Enforce minimum stop distance — push SL/TP outward if too close.
            # BUY : SL must be ≤ bid − min_dist  |  TP must be ≥ ask + min_dist
            # SELL: SL must be ≥ ask + min_dist  |  TP must be ≤ bid − min_dist
            if direction == "BUY":
                min_sl = _norm(cur_bid - min_dist)
                min_tp = _norm(cur_ask + min_dist)
                if sl_price > min_sl:
                    print(f"[AUTOTRADE] {symbol} BUY SL {sl_price} too close to bid {cur_bid} — pushed to {min_sl}")
                    sl_price = min_sl
                    sl_src   = "MIN_DIST"
                if tp_price < min_tp:
                    print(f"[AUTOTRADE] {symbol} BUY TP {tp_price} too close to ask {cur_ask} — pushed to {min_tp}")
                    tp_price = min_tp
                    tp_src   = "MIN_DIST"
            else:  # SELL
                min_sl = _norm(cur_ask + min_dist)   # SL above ASK ← critical for SELL
                min_tp = _norm(cur_bid - min_dist)
                if sl_price < min_sl:
                    print(f"[AUTOTRADE] {symbol} SELL SL {sl_price} too close to ask {cur_ask} — pushed to {min_sl}")
                    sl_price = min_sl
                    sl_src   = "MIN_DIST"
                if tp_price > min_tp:
                    print(f"[AUTOTRADE] {symbol} SELL TP {tp_price} too close to bid {cur_bid} — pushed to {min_tp}")
                    tp_price = min_tp
                    tp_src   = "MIN_DIST"

            # Recalculate pip metrics with corrected levels
            ps_val  = pip_size(symbol)
            sl_pips = round(abs(exec_price - sl_price) / ps_val, 1)
            tp_pips = round(abs(tp_price - exec_price) / ps_val, 1)
            print(f"[AUTOTRADE] {symbol} normalised  SL={sl_price} ({sl_pips}p)  TP={tp_price} ({tp_pips}p)")

    order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL

    request_mt5 = {
        "action":        mt5.TRADE_ACTION_DEAL,
        "symbol":        symbol,
        "volume":        lot,
        "type":          order_type,
        "price":         exec_price,
        "sl":            round(sl_price, 6),
        "tp":            round(tp_price, 6),
        "deviation":     DEVIATION,
        "magic":         88888,          # identify our bot orders
        "comment":       f"RSI4of6 {direction}",
        "type_time":     mt5.ORDER_TIME_GTC,
        "type_filling":  mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request_mt5)

    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        error_desc = result.comment if result else mt5.last_error()
        trade_entry = {
            "id":          str(uuid.uuid4())[:8],
            "timestamp":   int(time.time() * 1000),
            "datetime":    datetime.now(timezone.utc).isoformat(),
            "symbol":      symbol,
            "direction":   direction,
            "lot":         lot,
            "sl_pips":     sl_pips,
            "tp_pips":     tp_pips,
            "price":       exec_price,
            "sl":          round(sl_price, 6),
            "tp":          round(tp_price, 6),
            "sl_src":      sl_src,
            "tp_src":      tp_src,
            "status":      "FAILED",
            "retcode":     result.retcode if result else -1,
            "reason":      error_desc,
            "gate_votes":  gate_count,
            "gate_total":  len(GATE_TFS),
            "ema_bias":    ema_bias,
            "htf_vetoed":  False,
        }
        _log_trade(trade_entry)
        return jsonify({"success": False, "gate_passed": True,
                        "trade": trade_entry, "votes": gate_votes_detail}), 200

    trade_entry = {
        "id":          str(uuid.uuid4())[:8],
        "timestamp":   int(time.time() * 1000),
        "datetime":    datetime.now(timezone.utc).isoformat(),
        "symbol":      symbol,
        "direction":   direction,
        "lot":         lot,
        "sl_pips":     sl_pips,
        "tp_pips":     tp_pips,
        "price":       round(exec_price, 6),
        "sl":          round(sl_price, 6),
        "tp":          round(tp_price, 6),
        "sl_src":      sl_src,
        "tp_src":      tp_src,
        "status":      "FILLED",
        "order":       result.order,
        "deal":        result.deal,
        "volume":      result.volume,
        "gate_votes":  gate_count,
        "gate_total":  len(GATE_TFS),
        "ema_bias":    ema_bias,
        "htf_vetoed":  False,
    }
    _log_trade(trade_entry)

    # ── Register position in milestone tracker ─────────────────────
    # MT5 uses the deal ticket as position id when opened fresh
    pos_id = result.order   # order id == position id for market orders
    TRADE_META[pos_id] = {
        "symbol":    symbol,
        "direction": direction,
        "entry":     round(exec_price, 6),
        "sl":        round(sl_price, 6),
        "tp":        round(tp_price, 6),
        "tp_pips":   tp_pips,
        "lot":       lot,
    }
    MILESTONE_STATE[pos_id] = {"m50": False, "m60": False, "m80": False}

    return jsonify({"success": True, "gate_passed": True,
                    "trade": trade_entry, "votes": gate_votes_detail}), 200


@app.route("/api/tradelog")
def api_tradelog():
    """Returns the in-memory trade log (latest first)."""
    limit = int(request.args.get("limit", 50))
    return jsonify({
        "count":     len(TRADE_LOG),
        "log":       TRADE_LOG[:limit],
        "timestamp": int(time.time() * 1000),
    })


@app.route("/api/instruments")
def api_instruments():
    """
    Returns all instruments loaded from the CSV, grouped by category.
    Includes lotX2 (min lot × 2) for each symbol.

    Response shape:
      {
        total: int,
        categories: { FOREX: [...], METALS: [...], ... },
        flat: [...],           // all instruments in CSV order
        timestamp: int
      }
    """
    by_cat: dict = defaultdict(list)
    for inst in ALL_INSTRUMENTS:
        by_cat[inst["category"]].append(inst)
    return jsonify({
        "total":      len(ALL_INSTRUMENTS),
        "categories": {k: v for k, v in sorted(by_cat.items())},
        "flat":       ALL_INSTRUMENTS,
        "csvLoaded":  len(ALL_INSTRUMENTS) > 0,
        "csvPath":    INSTRUMENT_CSV,
        "timestamp":  int(time.time() * 1000),
    })


@app.route("/api/minlot/<symbol>")
def api_minlot(symbol: str):
    """Return the lot_x2 (min lot × 2) for a single symbol."""
    sym_upper = symbol.upper()
    lot_x2 = MIN_LOT_MAP.get(sym_upper)
    if lot_x2 is None:
        return jsonify({"error": f"Symbol {sym_upper} not found in CSV"}), 404
    # Find full entry
    entry = next((i for i in ALL_INSTRUMENTS if i["symbol"] == sym_upper), None)
    return jsonify({
        "symbol":  sym_upper,
        "lotX2":   lot_x2,
        "minLot":  entry["minLot"]  if entry else None,
        "maxLot":  entry["maxLot"]  if entry else None,
        "lotStep": entry["lotStep"] if entry else None,
        "category": entry["category"] if entry else None,
    })


# ── Dev entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(f"  MT5 Forex Bridge  —  http://localhost:{PORT}")
    print(f"  MT5 package available: {MT5_AVAILABLE}")
    print("=" * 60)
    ensure_mt5()

    # Start position milestone monitor in background
    _monitor_thread = threading.Thread(
        target=_position_monitor_loop,
        daemon=True,
        name="PositionMonitor"
    )
    _monitor_thread.start()

    app.run(host="0.0.0.0", port=PORT, debug=False)
