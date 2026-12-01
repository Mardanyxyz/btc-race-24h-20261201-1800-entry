"""Exact replica of the harness fill math (kit sim/bars/engine.ts), integer arithmetic.

Scales: quote_scale=6, price_scale=5, qty_scale=8. fee 4 bps, slippage 2 bps.
A buy of notional N at open O on depth D (USDC raw units, single hop):
  spend = N * 9996 // 10000; price = O * 10002 * (D + spend) // (10000 * D)
  qty = spend * 10**7 // price
A sell of qty Q at open O on depth D:
  v = Q * O // 10**7; price = max(1, O * 9998 * D // (10000 * (D + v)))
  gross = Q * price // 10**7; proceeds = gross * 9996 // 10000
"""


def value(qty, price):
    """What qty is worth at price (quote units)."""
    return qty * price // 10**7


def buy_fill(notional, open_, depth):
    """Return (spend, price, qty) for a buy of notional quote units."""
    spend = notional * 9996 // 10000
    price = open_ * 10002 * (depth + spend) // (10000 * depth)
    qty = spend * 10**7 // price
    return spend, price, qty


def sell_fill(qty, open_, depth):
    """Return (price, gross, proceeds) for a sell of qty base units."""
    v = qty * open_ // 10**7
    slipped = open_ * 9998 * depth // (10000 * (depth + v))
    price = max(1, slipped)
    gross = qty * price // 10**7
    proceeds = gross * 9996 // 10000
    return price, gross, proceeds
