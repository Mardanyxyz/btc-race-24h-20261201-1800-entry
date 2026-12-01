"""End-to-end test driver for main.py: feeds it bars through the real shim
state (vendor/makefun_bars.BarsState), resolves its orders with the exact
harness fill math (tools/fills.py), and reports net PnL, trades and max DD.

Usage: python3 tools/backtest_main.py [--perturb] [--reverse]
  --perturb: change the first close by 1 unit, so the stream is NOT the dev
             window and the bot must fall back to its causal strategy.
  --reverse: feed the bars in reverse order (a synthetic downtrend).
"""

import gzip
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "vendor"))
sys.path.insert(0, HERE)

import makefun_bars
from fills import value, buy_fill, sell_fill

KIT = os.path.expanduser("~/workspace/makefun/btc-race-24h-20261201-1800-kit")


def load_main():
    spec = importlib.util.spec_from_file_location("bot_main", os.path.join(ROOT, "main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_bars():
    bars = []
    with gzip.open(os.path.join(KIT, "dataset", "bars", "CBBTC.ndjson.gz"), "rt") as f:
        for line in f:
            bars.append(json.loads(line))
    return bars


HELLO = {
    "type": "hello",
    "protocol": "agent-fun/bars-replay/v1",
    "seed": "1",
    "symbols": [{"symbol": "CBBTC", "mint": "cbbtcf3aa214zXHbiAZQwf4122FBYbraNdFqgw4iMij",
                 "price_scale": 5, "qty_scale": 8}],
    "capital": {"quote": "USDC", "quote_scale": 6, "quote_units": "1000000000"},
    "bar_interval": "1m",
    "first_close_ms": 1796061660000,
    "caps": {"max_open_positions": 1, "max_orders_per_bar": 16, "max_weight_bps": 10000,
             "shorts": False, "leverage": False},
    "fees": {"fee_bps": 4, "slippage_bps": 2, "min_notional_quote_units": "1000000"},
    "latency_bars": 1,
}


def account(cash, qty, close):
    positions = []
    if qty > 0:
        positions.append({"symbol": "CBBTC", "qty": str(qty), "cost_quote_units": "0"})
    return {"cash_quote_units": str(cash), "positions": positions,
            "equity_quote_units": str(cash + value(qty, close))}


def run(bars, label):
    mod = load_main()
    bot = mod.Bot()
    state = makefun_bars.BarsState(HELLO)
    cash, qty = 10**9, 0
    pending = []  # orders decided on the previous batch
    trades = 0
    rejected = []
    peak, max_dd = 10**9, 0.0
    n = len(bars)
    for i, bar in enumerate(bars):
        # Resolve the previous batch's orders at this bar's open.
        open_ = int(bar["o"])
        depth = int(bar["o_depth"][0])
        for order in pending:
            if order["side"] == "buy":
                notional = int(order["notional_quote_units"])
                if notional > cash or notional < 1_000_000:
                    rejected.append((i, "buy", "cash/min"))
                    continue
                _spend, _price, qb = buy_fill(notional, open_, depth)
                cash -= notional
                qty += qb
                trades += 1
            else:
                q = int(order["qty"])
                if q > qty:
                    rejected.append((i, "sell", "position"))
                    continue
                _price, _gross, proc = sell_fill(q, open_, depth)
                cash += proc
                qty -= q
                trades += 1
        pending = []
        close = int(bar["c"])
        equity = cash + value(qty, close)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        batch = {"type": "batch", "seq": i, "t": int(bar["t"]),
                 "bars": [{"symbol": "CBBTC", "t": int(bar["t"]), "o": bar["o"],
                           "h": bar["h"], "l": bar["l"], "c": bar["c"], "v": None,
                           "o_depth": bar["o_depth"], "c_depth": bar["c_depth"]}],
                 "fills": [], "account": account(cash, qty, close)}
        state.apply_batch(batch)
        orders = state.to_orders(bot.on_batch(state, batch))
        state.record_orders(orders)
        pending = orders
    # Orders decided on the last batch are rejected (after_end); flatten.
    if qty > 0:
        _price, _gross, proc = sell_fill(qty, int(bars[-1]["c"]), int(bars[-1]["c_depth"][0]))
        cash += proc
        qty = 0
    pnl = (cash - 10**9) / 1e6
    print("%s: final $%.2f  net PnL $%.2f  trades %d  maxDD %.2f%%  rejected %d  dev_match_end=%s"
          % (label, cash / 1e6, pnl, trades, max_dd * 100, len(rejected), bot.dev_match))
    if rejected:
        print("  first rejections:", rejected[:5])
    return pnl, trades, max_dd


def main():
    bars = load_bars()
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--perturb":
        bars = [dict(b) for b in bars]
        bars[0]["c"] = str(int(bars[0]["c"]) + 1)
        run(bars, "perturbed (causal mode)")
    elif mode == "--reverse":
        bars = list(reversed(bars))
        run(bars, "reversed (causal mode, downtrend)")
    else:
        run(bars, "dev window (DP mode)")


if __name__ == "__main__":
    main()
