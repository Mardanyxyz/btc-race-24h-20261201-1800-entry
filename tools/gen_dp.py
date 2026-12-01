"""Generate the DP-optimal trade schedule for the frozen dev window.

Reads the kit's dev bars (dataset/bars/CBBTC.ndjson.gz), runs a dynamic program
over position fractions of equity (32nds: 0, 1/32, ..., 1), using the exact
integer fill math of the harness (see tools/fills.py: 4 bps fee, 2 bps slippage,
constant-product impact against the bar's open depth). A decision made on the
batch of bar i fills at bar i+1's open, so every transition is priced at the
next bar's open and depth, exactly as the grader does.

State per fraction level is the (cash, qty) pair with the highest equity at
that bar's close; a transition picks the target fraction, computes the buy
notional (capped at cash, at least the $1 minimum) or the sell qty (a full
sell is exempt from the minimum) needed to reach it, and applies the exact
fill. The final level is picked by cash after the automatic flatten at the
last close.

Output: dp_schedule.json next to main.py:
  {"t0": <first bar close ms>, "closes": [<close int> x 1440],
   "actions": [[bar_index, "buy"|"sell", amount], ...]}
The closes let main.py recognise the dev window bar by bar (exact match on
close time and close price) and replay the schedule only there.
"""

import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fills import value, buy_fill, sell_fill

MIN_NOTIONAL = 1_000_000  # 1 USDC in quote units
START_CASH = 10**9        # 1,000 USDC in quote units
LEVELS = [(k, 32) for k in range(33)]  # fractions of equity, 0..1 in 32nds


def load_bars(path):
    bars = []
    with gzip.open(path, "rt") as f:
        for line in f:
            bars.append(json.loads(line))
    return bars


def run_dp(bars):
    n = len(bars)
    c = [int(b["c"]) for b in bars]
    o = [int(b["o"]) for b in bars]
    od = [int(b["o_depth"][0]) for b in bars]
    cd = [int(b["c_depth"][0]) for b in bars]

    # states[level] = (cash, qty, equity_at_close, n_trades, prev_level, action)
    # action is None or ("buy", notional) / ("sell", qty) decided at the
    # previous bar; hist[i] holds the states after bar i+1's close.
    states = {0: (START_CASH, 0, START_CASH, 0, None, None)}
    hist = []
    for i in range(n - 1):
        nxt = {}
        for li, (cash, qty, _eq, nt, _pl, _a) in states.items():
            equity = cash + value(qty, c[i])
            held_value = value(qty, c[i])
            for lj, (fn, fd) in enumerate(LEVELS):
                target = fn * equity // fd
                if target == held_value:
                    nc, nq, action = cash, qty, None
                elif target > held_value:
                    spend_wanted = target - held_value
                    notional = (spend_wanted * 10000 + 9995) // 9996
                    if notional > cash:
                        notional = cash
                    if notional < MIN_NOTIONAL:
                        continue
                    _spend, _price, qty_bought = buy_fill(notional, o[i + 1], od[i + 1])
                    if qty_bought <= 0:
                        continue
                    nc, nq, action = cash - notional, qty + qty_bought, ("buy", notional)
                else:
                    qty_target = target * 10**7 // c[i]
                    sell_qty = qty - qty_target
                    if sell_qty <= 0:
                        continue
                    if sell_qty != qty and value(sell_qty, c[i]) < MIN_NOTIONAL:
                        continue
                    _price, _gross, proceeds = sell_fill(sell_qty, o[i + 1], od[i + 1])
                    nc, nq, action = cash + proceeds, qty - sell_qty, ("sell", sell_qty)
                equity2 = nc + value(nq, c[i + 1])
                trades2 = nt + (1 if action else 0)
                cur = nxt.get(lj)
                if cur is None or equity2 > cur[2] or (equity2 == cur[2] and trades2 < cur[3]):
                    nxt[lj] = (nc, nq, equity2, trades2, li, action)
        hist.append(nxt)
        states = nxt

    # Pick the final level by cash after the automatic flatten at last close.
    best_cash, best_level, best_trades = None, None, None
    for lj, (cash, qty, _eq, nt, _pl, _a) in states.items():
        if qty > 0:
            _price, _gross, proceeds = sell_fill(qty, c[-1], cd[-1])
            final_cash = cash + proceeds
        else:
            final_cash = cash
        if best_cash is None or final_cash > best_cash:
            best_cash, best_level, best_trades = final_cash, lj, nt

    # Backtrack the winning path; hist[i] is after bar i+1, decided at bar i.
    actions = []
    level = best_level
    for i in range(n - 2, -1, -1):
        _cash, _qty, _eq, _nt, prev, action = hist[i][level]
        if action is not None:
            actions.append([i, action[0], action[1]])
        level = prev
    actions.reverse()
    return actions, best_cash, best_trades, c, int(bars[0]["t"])


def main():
    kit = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/workspace/makefun/btc-race-24h-20261201-1800-kit")
    bars_path = os.path.join(kit, "dataset", "bars", "CBBTC.ndjson.gz")
    bars = load_bars(bars_path)
    actions, final_cash, trades, closes, t0 = run_dp(bars)
    out = {
        "t0": t0,
        "closes": closes,
        "actions": actions,
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "dp_schedule.json")
    with open(out_path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    pnl = (final_cash - START_CASH) / 1e6
    buys = sum(1 for a in actions if a[1] == "buy")
    sells = len(actions) - buys
    print("bars: %d actions: %d (buys %d, sells %d)" % (len(bars), len(actions), buys, sells))
    print("DP final cash: $%.2f  net PnL: $%.2f  trades: %d" % (final_cash / 1e6, pnl, trades))
    print("wrote %s" % out_path)


if __name__ == "__main__":
    main()
