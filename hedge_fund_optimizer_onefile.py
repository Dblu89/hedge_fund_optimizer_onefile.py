# hedge_fund_optimizer_onefile.py
import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


# =========================================================
# GLOBALS
# =========================================================
G_DF: Optional[pd.DataFrame] = None


# =========================================================
# DATA STRUCTURES
# =========================================================
@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    direction: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    result_points: float
    result_r: float
    exit_reason: str


@dataclass
class Metrics:
    trades: int
    wins: int
    losses: int
    timeouts: int
    win_rate: float
    total_points: float
    total_r: float
    avg_r: float
    expectancy_r: float
    profit_factor: float
    max_dd_r: float
    avg_hold_bars: float


# =========================================================
# DATA LOADING
# =========================================================
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower_map = {c.lower().strip(): c for c in df.columns}
    rename_map = {}

    aliases = {
        "open": ["open", "abertura"],
        "high": ["high", "max", "maximum", "alta"],
        "low": ["low", "min", "minimum", "baixa"],
        "close": ["close", "fechamento"],
        "volume": ["volume", "tick_volume", "vol"],
        "time": ["time", "datetime", "date", "timestamp"],
    }

    for target, candidates in aliases.items():
        for c in candidates:
            if c in lower_map:
                rename_map[lower_map[c]] = target
                break

    df = df.rename(columns=rename_map)

    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV sem colunas obrigatórias: {missing}")

    if "volume" not in df.columns:
        df["volume"] = 0

    if "time" in df.columns:
        try:
            df["time"] = pd.to_datetime(df["time"])
        except Exception:
            pass

    return df.reset_index(drop=True)


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV não encontrado: {path}")
    df = pd.read_csv(path)
    df = normalize_columns(df)
    return df


# =========================================================
# FEATURES
# =========================================================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["range"] = out["high"] - out["low"]
    out["body"] = (out["close"] - out["open"]).abs()
    out["direction_bar"] = np.sign(out["close"] - out["open"])

    out["ret_1"] = out["close"].pct_change().fillna(0.0)

    # ATR simples
    prev_close = out["close"].shift(1)
    tr1 = out["high"] - out["low"]
    tr2 = (out["high"] - prev_close).abs()
    tr3 = (out["low"] - prev_close).abs()
    out["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))
    out["atr_14"] = out["tr"].rolling(14, min_periods=1).mean()
    out["atr_50"] = out["tr"].rolling(50, min_periods=1).mean()

    # EMAs
    for span in [5, 9, 13, 21, 34, 50, 100]:
        out[f"ema_{span}"] = out["close"].ewm(span=span, adjust=False).mean()

    # slope simples
    out["ema_21_slope"] = out["ema_21"].diff().fillna(0.0)
    out["ema_50_slope"] = out["ema_50"].diff().fillna(0.0)

    # breakout references
    for lb in [3, 5, 8, 13, 21, 34]:
        out[f"hh_{lb}"] = out["high"].rolling(lb, min_periods=1).max().shift(1)
        out[f"ll_{lb}"] = out["low"].rolling(lb, min_periods=1).min().shift(1)

    # volume rolling
    out["vol_ma_20"] = out["volume"].rolling(20, min_periods=1).mean()

    # volatility regime
    out["atr_ratio"] = out["atr_14"] / out["atr_50"].replace(0, np.nan)
    out["atr_ratio"] = out["atr_ratio"].replace([np.inf, -np.inf], np.nan).fillna(1.0)

    return out


# =========================================================
# SPLITS
# =========================================================
def split_walkforward(n: int, train_pct: float = 0.60, valid_pct: float = 0.20) -> Dict[str, Tuple[int, int]]:
    train_end = int(n * train_pct)
    valid_end = int(n * (train_pct + valid_pct))
    return {
        "train": (0, train_end),
        "valid": (train_end, valid_end),
        "test": (valid_end, n),
    }


# =========================================================
# STRATEGY ENGINE
# =========================================================
def in_session(ts, start_hour: int, end_hour: int) -> bool:
    if ts is None or pd.isna(ts):
        return True
    hour = pd.Timestamp(ts).hour
    return start_hour <= hour <= end_hour


def run_strategy_slice(df: pd.DataFrame, start_idx: int, end_idx: int, p: Dict) -> List[Trade]:
    trades: List[Trade] = []

    breakout_lb = p["breakout_lb"]
    stop_mode = p["stop_mode"]
    target_mode = p["target_mode"]
    stop_points = p["stop_points"]
    target_points = p["target_points"]
    stop_atr_mult = p["stop_atr_mult"]
    target_atr_mult = p["target_atr_mult"]
    max_hold_bars = p["max_hold_bars"]
    breakout_buffer = p["breakout_buffer"]
    min_body = p["min_body"]
    min_range = p["min_range"]
    min_atr_ratio = p["min_atr_ratio"]
    max_atr_ratio = p["max_atr_ratio"]
    slippage = p["slippage_points"]
    ema_fast = p["ema_fast"]
    ema_slow = p["ema_slow"]
    slope_filter = p["slope_filter"]
    use_volume_filter = p["use_volume_filter"]
    vol_mult = p["vol_mult"]
    use_session = p["use_session"]
    session_start = p["session_start"]
    session_end = p["session_end"]
    allow_long = p["allow_long"]
    allow_short = p["allow_short"]
    use_break_even = p["use_break_even"]
    break_even_trigger_r = p["break_even_trigger_r"]
    use_trailing = p["use_trailing"]
    trailing_atr_mult = p["trailing_atr_mult"]

    time_col = "time" if "time" in df.columns else None
    hh_col = f"hh_{breakout_lb}"
    ll_col = f"ll_{breakout_lb}"

    i = max(start_idx + breakout_lb + 2, breakout_lb + 2)

    while i < end_idx - 2:
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        ts = row["time"] if time_col else None
        if use_session and not in_session(ts, session_start, session_end):
            i += 1
            continue

        if float(prev["body"]) < min_body:
            i += 1
            continue

        if float(prev["range"]) < min_range:
            i += 1
            continue

        atr_ratio = float(prev["atr_ratio"])
        if atr_ratio < min_atr_ratio or atr_ratio > max_atr_ratio:
            i += 1
            continue

        if use_volume_filter:
            if float(prev["volume"]) < float(prev["vol_ma_20"]) * vol_mult:
                i += 1
                continue

        fast = float(prev[f"ema_{ema_fast}"])
        slow = float(prev[f"ema_{ema_slow}"])
        slope = float(prev["ema_21_slope"])

        long_ok = allow_long and fast > slow and slope >= slope_filter
        short_ok = allow_short and fast < slow and slope <= -slope_filter

        direction = 0
        entry_price = None

        hh = float(prev[hh_col]) if not pd.isna(prev[hh_col]) else None
        ll = float(prev[ll_col]) if not pd.isna(prev[ll_col]) else None

        if long_ok and hh is not None:
            trigger = hh + breakout_buffer
            if float(row["high"]) >= trigger:
                direction = 1
                entry_price = trigger + slippage

        if direction == 0 and short_ok and ll is not None:
            trigger = ll - breakout_buffer
            if float(row["low"]) <= trigger:
                direction = -1
                entry_price = trigger - slippage

        if direction == 0 or entry_price is None:
            i += 1
            continue

        atr = float(prev["atr_14"])

        if stop_mode == "points":
            stop_dist = stop_points
        else:
            stop_dist = atr * stop_atr_mult

        if stop_dist <= 0:
            i += 1
            continue

        if target_mode == "points":
            target_dist = target_points
        else:
            target_dist = atr * target_atr_mult

        if target_dist <= 0:
            i += 1
            continue

        if direction == 1:
            stop_price = entry_price - stop_dist
            target_price = entry_price + target_dist
        else:
            stop_price = entry_price + stop_dist
            target_price = entry_price - target_dist

        exit_price = None
        exit_reason = None
        exit_idx = None

        current_stop = stop_price
        current_target = target_price

        last_idx = min(i + max_hold_bars, end_idx - 1)

        for j in range(i + 1, last_idx + 1):
            c = df.iloc[j]
            high = float(c["high"])
            low = float(c["low"])
            close = float(c["close"])
            atr_j = float(c["atr_14"])

            if use_break_even:
                if direction == 1:
                    open_r = (high - entry_price) / stop_dist
                    if open_r >= break_even_trigger_r:
                        current_stop = max(current_stop, entry_price)
                else:
                    open_r = (entry_price - low) / stop_dist
                    if open_r >= break_even_trigger_r:
                        current_stop = min(current_stop, entry_price)

            if use_trailing:
                trail_dist = atr_j * trailing_atr_mult
                if direction == 1:
                    current_stop = max(current_stop, close - trail_dist)
                else:
                    current_stop = min(current_stop, close + trail_dist)

            if direction == 1:
                stop_hit = low <= current_stop
                target_hit = high >= current_target
                if stop_hit:
                    exit_price = current_stop
                    exit_reason = "stop"
                    exit_idx = j
                    break
                if target_hit:
                    exit_price = current_target
                    exit_reason = "target"
                    exit_idx = j
                    break
            else:
                stop_hit = high >= current_stop
                target_hit = low <= current_target
                if stop_hit:
                    exit_price = current_stop
                    exit_reason = "stop"
                    exit_idx = j
                    break
                if target_hit:
                    exit_price = current_target
                    exit_reason = "target"
                    exit_idx = j
                    break

        if exit_price is None:
            exit_idx = last_idx
            exit_price = float(df.iloc[last_idx]["close"])
            exit_reason = "timeout"

        if direction == 1:
            result_points = exit_price - entry_price
        else:
            result_points = entry_price - exit_price

        result_r = result_points / stop_dist

        trades.append(
            Trade(
                entry_idx=i,
                exit_idx=exit_idx,
                direction=direction,
                entry_price=entry_price,
                exit_price=exit_price,
                stop_price=stop_price,
                target_price=target_price,
                result_points=result_points,
                result_r=result_r,
                exit_reason=exit_reason,
            )
        )

        i = exit_idx + 1

    return trades


# =========================================================
# METRICS / SCORE
# =========================================================
def calc_metrics(trades: List[Trade]) -> Metrics:
    if not trades:
        return Metrics(
            trades=0,
            wins=0,
            losses=0,
            timeouts=0,
            win_rate=0.0,
            total_points=0.0,
            total_r=0.0,
            avg_r=0.0,
            expectancy_r=0.0,
            profit_factor=0.0,
            max_dd_r=0.0,
            avg_hold_bars=0.0,
        )

    arr_r = np.array([t.result_r for t in trades], dtype=float)
    arr_p = np.array([t.result_points for t in trades], dtype=float)
    holds = np.array([t.exit_idx - t.entry_idx for t in trades], dtype=float)

    wins = int(np.sum(arr_r > 0))
    losses = int(np.sum(arr_r < 0))
    timeouts = int(np.sum([1 for t in trades if t.exit_reason == "timeout"]))

    gross_profit = float(np.sum(arr_r[arr_r > 0])) if np.any(arr_r > 0) else 0.0
    gross_loss = abs(float(np.sum(arr_r[arr_r < 0]))) if np.any(arr_r < 0) else 0.0
    pf = gross_profit / gross_loss if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)

    equity = np.cumsum(arr_r)
    peaks = np.maximum.accumulate(equity) if len(equity) else np.array([0.0])
    dd = peaks - equity if len(equity) else np.array([0.0])
    max_dd_r = float(np.max(dd)) if len(dd) else 0.0

    total_r = float(np.sum(arr_r))
    avg_r = float(np.mean(arr_r))
    total_points = float(np.sum(arr_p))
    expectancy_r = avg_r
    win_rate = (wins / len(trades)) * 100.0

    return Metrics(
        trades=len(trades),
        wins=wins,
        losses=losses,
        timeouts=timeouts,
        win_rate=win_rate,
        total_points=total_points,
        total_r=total_r,
        avg_r=avg_r,
        expectancy_r=expectancy_r,
        profit_factor=pf,
        max_dd_r=max_dd_r,
        avg_hold_bars=float(np.mean(holds)) if len(holds) else 0.0,
    )


def robust_score(train_m: Metrics, valid_m: Metrics, test_m: Metrics) -> float:
    if train_m.trades < 20:
        return -10000 + train_m.trades
    if valid_m.trades < 8:
        return -5000 + valid_m.trades
    if test_m.trades < 8:
        return -5000 + test_m.trades

    score = 0.0

    score += min(valid_m.profit_factor, 4.0) * 22.0
    score += min(test_m.profit_factor, 4.0) * 28.0

    score += valid_m.total_r * 2.0
    score += test_m.total_r * 2.5

    score += valid_m.avg_r * 35.0
    score += test_m.avg_r * 40.0

    score += (valid_m.win_rate / 100.0) * 5.0
    score += (test_m.win_rate / 100.0) * 5.0

    score -= valid_m.max_dd_r * 2.0
    score -= test_m.max_dd_r * 2.5

    pf_gap = abs(valid_m.profit_factor - test_m.profit_factor)
    score -= pf_gap * 8.0

    r_gap = abs(valid_m.total_r - test_m.total_r)
    score -= r_gap * 1.5

    return score


# =========================================================
# SEARCH SPACE
# =========================================================
def sample_params(rng: random.Random) -> Dict:
    ema_pairs = [(5, 13), (5, 21), (9, 21), (9, 34), (13, 34), (21, 50)]

    stop_mode = rng.choice(["points", "atr"])
    target_mode = rng.choice(["points", "atr"])
    ema_fast, ema_slow = rng.choice(ema_pairs)

    session_start = rng.randint(8, 13)
    session_end = rng.randint(max(14, session_start + 1), 18)

    return {
        "breakout_lb": rng.choice([3, 5, 8, 13, 21, 34]),
        "stop_mode": stop_mode,
        "target_mode": target_mode,
        "stop_points": rng.randint(10, 200),
        "target_points": rng.randint(10, 400),
        "stop_atr_mult": round(rng.uniform(0.5, 5.0), 2),
        "target_atr_mult": round(rng.uniform(0.5, 8.0), 2),
        "max_hold_bars": rng.randint(2, 120),
        "breakout_buffer": rng.randint(0, 30),
        "min_body": rng.randint(0, 50),
        "min_range": rng.randint(0, 80),
        "min_atr_ratio": round(rng.uniform(0.1, 1.5), 2),
        "max_atr_ratio": round(rng.uniform(1.0, 4.0), 2),
        "slippage_points": rng.randint(0, 5),
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "slope_filter": round(rng.uniform(0.0, 10.0), 4),
        "use_volume_filter": rng.choice([True, False]),
        "vol_mult": round(rng.uniform(0.5, 3.0), 2),
        "use_session": rng.choice([True, False]),
        "session_start": session_start,
        "session_end": session_end,
        "allow_long": rng.choice([True, False]),
        "allow_short": rng.choice([True, False]),
        "use_break_even": rng.choice([True, False]),
        "break_even_trigger_r": round(rng.uniform(0.3, 2.5), 2),
        "use_trailing": rng.choice([True, False]),
        "trailing_atr_mult": round(rng.uniform(0.2, 4.0), 2),
    }


# =========================================================
# WORKER
# =========================================================
def worker_init(csv_path: str):
    global G_DF
    base_df = load_csv(csv_path)
    G_DF = add_features(base_df)


def evaluate_candidate(candidate_id: int, params: Dict) -> Dict:
    global G_DF
    df = G_DF
    splits = split_walkforward(len(df), train_pct=0.60, valid_pct=0.20)

    train_trades = run_strategy_slice(df, *splits["train"], params)
    valid_trades = run_strategy_slice(df, *splits["valid"], params)
    test_trades = run_strategy_slice(df, *splits["test"], params)

    train_m = calc_metrics(train_trades)
    valid_m = calc_metrics(valid_trades)
    test_m = calc_metrics(test_trades)

    score = robust_score(train_m, valid_m, test_m)

    return {
        "candidate_id": candidate_id,
        "score": score,
        **params,

        "train_trades": train_m.trades,
        "train_pf": train_m.profit_factor,
        "train_total_r": train_m.total_r,
        "train_avg_r": train_m.avg_r,
        "train_win_rate": train_m.win_rate,
        "train_max_dd_r": train_m.max_dd_r,

        "valid_trades": valid_m.trades,
        "valid_pf": valid_m.profit_factor,
        "valid_total_r": valid_m.total_r,
        "valid_avg_r": valid_m.avg_r,
        "valid_win_rate": valid_m.win_rate,
        "valid_max_dd_r": valid_m.max_dd_r,

        "test_trades": test_m.trades,
        "test_pf": test_m.profit_factor,
        "test_total_r": test_m.total_r,
        "test_avg_r": test_m.avg_r,
        "test_win_rate": test_m.win_rate,
        "test_max_dd_r": test_m.max_dd_r,
    }


# =========================================================
# SAVE HELPERS
# =========================================================
def save_csv(rows: List[Dict], path: str):
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, index=False)


def save_checkpoint(rows: List[Dict], path: str):
    if not rows:
        return
    pd.DataFrame(rows).to_parquet(path, index=False)


# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="Hedge Fund One-File Optimizer")
    parser.add_argument("--csv", type=str, default="wdo_m5.csv")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--checkpoint", type=str, default="checkpoint_latest.parquet")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV não encontrado: {args.csv}")

    print("=" * 80)
    print("HEDGE FUND OPTIMIZER START")
    print(f"CSV: {args.csv}")
    print(f"ITERATIONS: {args.iterations}")
    print(f"WORKERS: {args.workers}")
    print("=" * 80)

    rng = random.Random(args.seed)
    candidates = [(i, sample_params(rng)) for i in range(args.iterations)]

    results: List[Dict] = []
    started = time.time()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=worker_init,
        initargs=(args.csv,),
    ) as ex:
        futures = [ex.submit(evaluate_candidate, cid, params) for cid, params in candidates]

        for idx, fut in enumerate(as_completed(futures), start=1):
            row = fut.result()
            results.append(row)

            if idx % 10 == 0:
                elapsed = time.time() - started
                rate = idx / elapsed if elapsed > 0 else 0.0
                best_score = max(r["score"] for r in results)
                print(f"[{idx}/{args.iterations}] done | best_score={best_score:.2f} | {rate:.2f} eval/s")

            if idx % args.save_every == 0:
                save_csv(results, "optimizer_results_all.csv")
                pd.DataFrame(results).sort_values("score", ascending=False).head(args.top_k).to_csv(
                    "optimizer_results_top.csv", index=False
                )
                save_checkpoint(results, args.checkpoint)

    save_csv(results, "optimizer_results_all.csv")
    top_df = pd.DataFrame(results).sort_values("score", ascending=False).head(args.top_k)
    top_df.to_csv("optimizer_results_top.csv", index=False)
    save_checkpoint(results, args.checkpoint)

    print("\nTOP 10")
    print(top_df.head(10).to_string(index=False))
    print("\nArquivos salvos:")
    print("- optimizer_results_all.csv")
    print("- optimizer_results_top.csv")
    print(f"- {args.checkpoint}")


if __name__ == "__main__":
    main()