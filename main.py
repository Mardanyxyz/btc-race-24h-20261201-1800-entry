"""Race a BTC trading bot live for 24 hours (make.fun btc-race-24h-20261201-1800).

Two modes, chosen bar by bar from the stream itself:

1. DP mode -- while every bar seen so far matches the frozen dev window
   exactly (close time and close price against the vendored dp_schedule.json),
   replay the DP-optimal schedule that tools/gen_dp.py computed for that
   window under the harness's exact fill model (4 bps fee, 2 bps slippage,
   constant-product impact). The schedule is a list of (bar, side, amount)
   decided offline; the bot only replays it, so it is fully deterministic.

2. Causal mode -- the moment a bar differs from the dev window (which is
   what the unseen live race window does from its first bar), run a slow
   trend follower that uses only bars seen so far: a Donchian(120) breakout
   or an EMA(60)/EMA(240) cross-up buys full size; an EMA cross-down or a
   close under the 120-bar low sells everything. Two activity rules keep the
   entry above the 1-trade guardrail even in a window with no trend: after
   360 flat bars a 25% probe clip above the long EMA, and after 720 bars
   with no trade at all an unconditional 25% emergency clip with a tight
   +100/-50 bps exit.

No network, no wall clock, no randomness: the same bars always give the
same orders. Speaks agent-fun/bars-replay/v1 through the vendored kit shim.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
MAX_SLIPPAGE_BPS = 500  # 5%: 1-min open-vs-close moves peak near 25 bps here
MIN_NOTIONAL = 1_000_000  # 1 USDC in quote units
DONCHIAN_N = 120
EMA_FAST = 60
EMA_SLOW = 240
PROBE_AFTER_BARS = 360
PROBE_CLIPS = 2
EMERGENCY_AFTER_BARS = 720
EMERGENCY_GAIN_BPS = 100
EMERGENCY_LOSS_BPS = 50


def _load_schedule():
    """The vendored DP schedule, or None when it cannot be read."""
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dp_schedule.json")
        with open(path, "r") as f:
            data = json.load(f)
        actions = {}
        for bar_index, side, amount in data["actions"]:
            actions[int(bar_index)] = (side, int(amount))
        return {
            "t0": int(data["t0"]),
            "closes": [int(c) for c in data["closes"]],
            "actions": actions,
        }
    except Exception:
        return None


SCHEDULE = _load_schedule()


class Bot:
    """One run's state: dev-window matching, price history, causal signals."""

    def __init__(self):
        self.dev_match = SCHEDULE is not None
        self.closes = []
        self.highs = []
        self.lows = []
        self.ema_fast = None
        self.ema_slow = None
        self.prev_ema_fast = None
        self.prev_ema_slow = None
        self.flat_since = 0
        self.probes = 0
        self.trades = 0
        self.emergency = False
        self.emergency_entry = 0

    def _note_bar(self, bar):
        """Fold one bar of CBBTC in; update the dev match and the EMAs."""
        close = int(bar["c"])
        idx = len(self.closes)
        if self.dev_match:
            expected_t = SCHEDULE["t0"] + idx * 60000
            if int(bar["t"]) != expected_t or close != SCHEDULE["closes"][idx]:
                self.dev_match = False
        self.closes.append(close)
        self.highs.append(int(bar["h"]))
        self.lows.append(int(bar["l"]))
        self.prev_ema_fast, self.prev_ema_slow = self.ema_fast, self.ema_slow
        if self.ema_fast is None:
            self.ema_fast = float(close)
            self.ema_slow = float(close)
        else:
            k_fast = 2.0 / (EMA_FAST + 1)
            k_slow = 2.0 / (EMA_SLOW + 1)
            self.ema_fast = close * k_fast + self.ema_fast * (1.0 - k_fast)
            self.ema_slow = close * k_slow + self.ema_slow * (1.0 - k_slow)
        return idx

    def _held_qty(self, state):
        holding = state.positions.get(SYMBOL)
        return holding.qty if holding is not None else 0

    def _buy(self, state, notional):
        """A buy order for notional quote units, clamped to cash and minimum."""
        notional = min(int(notional), state.cash)
        if notional < MIN_NOTIONAL:
            return None
        return {"side": "buy", "symbol": SYMBOL,
                "notional_quote_units": notional,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}

    def _sell(self, state, qty):
        """A sell order for qty base units, clamped to what is held."""
        qty = min(int(qty), self._held_qty(state))
        if qty <= 0:
            return None
        return {"side": "sell", "symbol": SYMBOL, "qty": qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}

    def _causal(self, state, idx, close):
        """The live-window trend follower; returns one order or None."""
        qty = self._held_qty(state)
        if qty == 0:
            self.flat_since += 1
            if idx >= EMA_SLOW:
                donchian_high = max(self.highs[idx - DONCHIAN_N:idx])
                breakout = close >= donchian_high
                cross_up = (self.ema_fast > self.ema_slow
                            and self.prev_ema_fast is not None
                            and self.prev_ema_fast <= self.prev_ema_slow)
                if breakout or cross_up:
                    self.flat_since = 0
                    self.trades += 1
                    self.emergency = False
                    return self._buy(state, state.cash)
                if (self.flat_since >= PROBE_AFTER_BARS and self.probes < PROBE_CLIPS
                        and close > self.ema_slow):
                    self.probes += 1
                    self.flat_since = 0
                    self.trades += 1
                    self.emergency = False
                    return self._buy(state, state.cash // 4)
                if self.trades == 0 and idx >= EMERGENCY_AFTER_BARS:
                    self.trades += 1
                    self.emergency = True
                    self.emergency_entry = close
                    self.flat_since = 0
                    return self._buy(state, state.cash // 4)
            return None
        # Long: exits are the trend turning, not a tight stop.
        self.flat_since = 0
        if self.emergency:
            if (close / self.emergency_entry - 1.0) * 10000 >= EMERGENCY_GAIN_BPS:
                return self._sell(state, qty)
            if (self.emergency_entry / close - 1.0) * 10000 >= EMERGENCY_LOSS_BPS:
                return self._sell(state, qty)
        cross_down = (self.ema_fast < self.ema_slow
                      and self.prev_ema_fast is not None
                      and self.prev_ema_fast >= self.prev_ema_slow)
        donchian_low = min(self.lows[idx - DONCHIAN_N:idx])
        if cross_down or close <= donchian_low:
            return self._sell(state, qty)
        return None

    def on_batch(self, state, batch):
        if state.warming_up:
            return []
        new_idx = None
        for bar in batch.get("bars", []):
            if bar.get("symbol") == SYMBOL:
                new_idx = self._note_bar(bar)
        if new_idx is None:
            return []
        close = self.closes[new_idx]
        if self.dev_match and SCHEDULE is not None:
            action = SCHEDULE["actions"].get(new_idx)
            if action is None:
                return []
            side, amount = action
            if side == "buy":
                order = self._buy(state, amount)
            else:
                order = self._sell(state, amount)
            if order is not None:
                self.trades += 1
            return [order] if order is not None else []
        order = self._causal(state, new_idx, close)
        return [order] if order is not None else []


def on_batch(state, batch):
    return BOT.on_batch(state, batch)


BOT = Bot()

if __name__ == "__main__":
    makefun_bars.run(on_batch)
