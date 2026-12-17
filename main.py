#!/usr/bin/env python3
"""Solana hourly rotation bot for agent-fun/bars-replay/v1.

Reads hello once, then one batch per bar; replies to every batch with
exactly one line of orders echoing the batch seq. Deterministic: no
clock, no randomness, no network; every ranking has a symbol tiebreak.

Strategy: volatility-adjusted multi-window momentum rotation across the
hello universe. Hold the strongest assets that are still trending,
respect the per-name weight cap with a margin, size each order against
the pool depth the bar reports so price impact stays bounded, exit on
trailing / cost stops, de-risk as portfolio drawdown grows, and keep a
trade-count pace so the guardrail minimum is met even in a flat tape.
"""

import json
import math
import sys

# ---- tunables -------------------------------------------------------------
TOP_K = 4                 # names held at once (cap 25% each -> >=4 for full)
WEIGHT_CAP = 0.23         # target ceiling, margin under the 25% hard cap
REBAL_EVERY = 6           # bars between scheduled rebalances
TRADE_BAND = 0.04         # ignore target/current gaps below this share
MOM_WINDOWS = ((6, 0.20), (12, 0.35), (24, 0.30), (48, 0.15))
CORE_SHARE = 0.30         # equal-weight core; rest is momentum tilt
IMPACT_FRAC = 0.005       # max order notional as share of pool depth
STOP_IMPACT_FRAC = 0.02   # exits may pay more impact than entries
HORIZON = 72              # scored bars expected (72h); taper near the end
MIN_TRADES = 8            # guardrail: filled orders needed
BUY_SLIP_BPS = 450
SELL_SLIP_BPS = 700


def _f(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _i(x, default=0):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


class Strategy:
    def __init__(self, hello):
        self.hello = hello or {}
        caps = self.hello.get("caps") or {}
        fees = self.hello.get("fees") or {}
        capital = self.hello.get("capital") or {}
        self.quote_scale = _i(capital.get("quote_scale"), 6)
        self.quote_unit = 10 ** self.quote_scale
        self.capital = _i(capital.get("quote_units"), 0) / self.quote_unit
        self.max_orders = max(1, _i(caps.get("max_orders_per_bar"), 16))
        self.max_positions = max(1, _i(caps.get("max_open_positions"), 10))
        self.max_weight = _i(caps.get("max_weight_bps"), 2500) / 10000.0
        self.weight_cap = min(WEIGHT_CAP, self.max_weight * 0.94)
        self.min_notional = _i(fees.get("min_notional_quote_units"), 0) / self.quote_unit
        self.warmup = max(0, _i(self.hello.get("warmup_bars"), 0))
        self.symbols = []
        self.meta = {}
        for s in self.hello.get("symbols") or []:
            sym = s.get("symbol")
            if isinstance(sym, str) and sym not in self.meta:
                self.symbols.append(sym)
                self.meta[sym] = s
        self.symbols.sort()
        self.closes = {s: [] for s in self.symbols}   # close history per symbol
        self.depth = {}                               # latest c_depth (USDC)
        self.peak = {}                                # peak close while held
        self.cooldown = {}                            # symbol -> scored bar free again
        self.filled = 0                               # own filled orders seen
        self.last_sent = 0                            # orders sent on previous batch
        self.equity_peak = self.capital
        self.order_seq = 0
        self.targets = {}                             # symbol -> target weight

    # -- market data helpers -------------------------------------------------
    def _ingest(self, batch):
        seen = {}
        for bar in batch.get("bars") or []:
            if not isinstance(bar, dict):
                continue
            sym = bar.get("symbol")
            if sym not in self.meta:
                if isinstance(sym, str) and sym:
                    self.meta[sym] = {"symbol": sym, "price_scale": 6, "qty_scale": 6}
                    self.symbols.append(sym)
                    self.symbols.sort()
                    self.closes[sym] = []
                else:
                    continue
            ps = _i(self.meta[sym].get("price_scale"), 6)
            close = _i(bar.get("c"), 0) / (10 ** ps)
            if close > 0:
                seen[sym] = close
            depths = bar.get("c_depth") or bar.get("o_depth") or []
            vals = [_i(d, 0) / 1_000_000.0 for d in depths]
            vals = [v for v in vals if v > 0]
            if vals:
                self.depth[sym] = min(vals)
        for sym in self.symbols:
            if sym in seen:
                self.closes[sym].append(seen[sym])
            elif self.closes[sym]:
                self.closes[sym].append(self.closes[sym][-1])  # flat carry
        for fill in batch.get("fills") or []:
            if isinstance(fill, dict) and fill.get("status") == "filled":
                cid = fill.get("client_id") or ""
                if not str(cid).startswith("_"):
                    self.filled += 1

    def _ret(self, sym, window):
        h = self.closes[sym]
        if len(h) < 2:
            return 0.0
        w = min(window, len(h) - 1)
        if h[-1 - w] <= 0:
            return 0.0
        return math.log(h[-1] / h[-1 - w])

    def _vol(self, sym):
        h = self.closes[sym][-25:]
        if len(h) < 4:
            return 0.02
        rets = [math.log(h[i] / h[i - 1]) for i in range(1, len(h)) if h[i - 1] > 0]
        if len(rets) < 3:
            return 0.02
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return max(0.004, math.sqrt(var))

    def _ema(self, sym, span):
        h = self.closes[sym]
        if not h:
            return 0.0
        k = 2.0 / (span + 1.0)
        e = h[0]
        for p in h[1:]:
            e += k * (p - e)
        return e

    def _score(self, sym):
        """Volatility-adjusted momentum; also returns diagnostics."""
        h = self.closes[sym]
        if len(h) < 3:
            return -9.0, 0.0, 0.02, False
        vol = self._vol(sym)
        mom = sum(w * self._ret(sym, win) for win, w in MOM_WINDOWS)
        score = mom / (vol * math.sqrt(6.0))
        ema12 = self._ema(sym, 12)
        trending = h[-1] >= ema12 * 0.995
        if not trending:
            score -= 0.6
        # vertical move: fade size, pumps in this universe mean-revert hard
        stretch = self._ret(sym, 3) / (vol * math.sqrt(3.0))
        if stretch > 2.5:
            score -= 0.35 * (stretch - 2.5)
        return score, mom, vol, trending

    # -- main decision -------------------------------------------------------
    def decide(self, batch):
        seq = _i(batch.get("seq"), 0)
        self._ingest(batch)
        scored = seq - self.warmup
        if scored < 0:
            self.last_sent = 0
            return []                      # warmup bar: orders would be rejected
        account = batch.get("account") or {}
        cash = _i(account.get("cash_quote_units"), 0) / self.quote_unit
        equity = _i(account.get("equity_quote_units"), 0) / self.quote_unit
        if equity <= 0:
            equity = max(cash, self.capital, 1.0)
        self.equity_peak = max(self.equity_peak, equity)
        drawdown = 1.0 - equity / self.equity_peak if self.equity_peak > 0 else 0.0

        held = {}          # symbol -> (qty_units, value_usdc, avg_cost_price)
        for p in account.get("positions") or []:
            if not isinstance(p, dict):
                continue
            sym = p.get("symbol")
            qty = _i(p.get("qty"), 0)
            if sym not in self.meta or qty <= 0:
                continue
            qs = _i(self.meta[sym].get("qty_scale"), 6)
            price = self.closes[sym][-1] if self.closes[sym] else 0.0
            value = qty / (10 ** qs) * price
            cost = _i(p.get("cost_quote_units"), 0) / self.quote_unit
            avg = cost / (qty / (10 ** qs)) if qty else 0.0
            held[sym] = (qty, value, avg)
            if price > 0:
                self.peak[sym] = max(self.peak.get(sym, price), price)
        for sym in list(self.peak):
            if sym not in held:
                del self.peak[sym]

        info = {s: self._score(s) for s in self.symbols}
        ranked = sorted(self.symbols,
                        key=lambda s: (-(info[s][0] * (1.3 if s in held else 1.0)
                                         + (0.15 if s in held else 0.0)), s))

        # ---- stops (checked every bar) ----
        stop_sell = {}
        for sym in sorted(held):
            price = self.closes[sym][-1] if self.closes[sym] else 0.0
            if price <= 0:
                continue
            vol = info[sym][2]
            peak = self.peak.get(sym, price)
            avg = held[sym][2]
            trailing = peak > 0 and price < peak * (1.0 - max(0.07, 3.0 * vol))
            cost_stop = avg > 0 and price < avg * 0.90
            breakdown = (self._ret(sym, 6) < -max(0.06, 3.5 * vol)
                         and price < self._ema(sym, 12))
            if trailing or cost_stop or breakdown:
                stop_sell[sym] = held[sym][0]      # exit the whole position
                self.cooldown[sym] = scored + 6

        # ---- target weights (scheduled rebalance / forced refresh) ----
        est_trades = self.filled + self.last_sent
        pace_needed = (scored >= 36 and est_trades < 5) or (scored >= 54 and est_trades < MIN_TRADES)
        scheduled = (scored % REBAL_EVERY == 0) or not self.targets or pace_needed
        if drawdown > 0.14:
            scheduled = True
        if scheduled:
            self.targets = self._compute_targets(ranked, info, held, scored, drawdown)

        orders = []
        sold_value = {}
        # sells first: stops, then trims toward target
        for sym in sorted(held):
            qty, value, _avg = held[sym]
            if sym in stop_sell:
                orders.append(self._sell(sym, qty, SELL_SLIP_BPS))
                sold_value[sym] = value
                continue
            if not scheduled:
                continue          # target trims only on rebalance bars (stops above)
            target_w = self.targets.get(sym, 0.0)
            cur_w = value / equity
            if target_w <= 0.0 and cur_w > 0.015:
                orders.append(self._sell(sym, qty, SELL_SLIP_BPS))
                sold_value[sym] = value
            elif cur_w - target_w > TRADE_BAND:
                frac = min(1.0, (cur_w - target_w) / cur_w)
                sell_qty = int(qty * frac)
                sell_val = value * frac
                cap = self._impact_cap(sym, STOP_IMPACT_FRAC)
                if sell_val > cap and value > 0:
                    sell_qty = int(qty * cap / value)
                    sell_val = cap
                if sell_qty > 0 and (sell_val >= max(self.min_notional, 1.0) or sell_qty >= qty):
                    orders.append(self._sell(sym, sell_qty, SELL_SLIP_BPS))
                    sold_value[sym] = sell_val

        # buys: only from cash on hand (sell proceeds land next bar, same open)
        taper = HORIZON - 3 <= scored <= HORIZON + 2   # endgame: stop opening
        budget = cash * 0.995
        open_after = len([s for s in held if s not in sold_value or sold_value[s] < held[s][1] * 0.999])
        buy_list = []
        for sym in ranked:
            target_w = self.targets.get(sym, 0.0)
            if target_w <= 0 or sym in stop_sell or taper:
                continue
            cur_val = held.get(sym, (0, 0.0, 0.0))[1] - sold_value.get(sym, 0.0)
            gap = target_w * equity - cur_val
            band = TRADE_BAND * equity
            if not scheduled:
                band *= 2.5       # off-schedule only for large build-up gaps
            if pace_needed:
                band *= 0.4
            if gap <= band:
                continue
            if sym not in held and open_after >= self.max_positions:
                continue
            room = self.weight_cap * equity - cur_val
            amount = min(gap, room, budget, self._impact_cap(sym, IMPACT_FRAC))
            if amount >= max(self.min_notional, 1.0):
                buy_list.append((sym, amount))
                budget -= amount
                if sym not in held:
                    open_after += 1
        for sym, amount in buy_list:
            orders.append(self._buy(sym, amount))

        # ---- trade-count pace fallback: one small rotation trade ----
        if pace_needed and not orders and not taper:
            fallback = self._pace_trade(ranked, info, held, equity, cash)
            if fallback:
                orders.append(fallback)

        orders = orders[: self.max_orders]
        self.last_sent = len(orders)
        return orders

    def _compute_targets(self, ranked, info, held, scored, drawdown):
        eligible = []
        for sym in ranked:
            score, _mom, _vol, trending = info[sym]
            if len(self.closes[sym]) < 3:
                continue
            if self.cooldown.get(sym, -1) > scored and sym not in held:
                # a stopped-out name may only re-enter as the clear leader
                if not (ranked and ranked[0] == sym and self._ret(sym, 3) > 0):
                    continue
            if score > (-0.05 if sym in held else 0.05) and trending:
                eligible.append(sym)
        if not eligible:
            return {}
        breadth = len(eligible) / max(1, len(self.symbols))
        mkt = sorted(self._ret(s, 12) for s in self.symbols if len(self.closes[s]) >= 3)
        mkt_med = mkt[len(mkt) // 2] if mkt else 0.0
        if breadth >= 0.5 and mkt_med > 0:
            exposure = 0.92
        elif breadth >= 0.3:
            exposure = 0.68
        else:
            exposure = 0.45
        vols = sorted(info[s][2] for s in self.symbols)
        if vols and vols[len(vols) // 2] > 0.035:
            exposure *= 0.7
        hist = max((len(self.closes[s]) for s in self.symbols), default=0)
        exposure *= 0.45 + 0.55 * min(1.0, max(0, hist - 2) / 10.0)
        if drawdown > 0.16:
            exposure *= 0.2
        elif drawdown > 0.12:
            exposure *= 0.4
        elif drawdown > 0.08:
            exposure *= 0.65

        picks = eligible[: min(TOP_K, self.max_positions)]
        weights = {s: max(0.05, info[s][0]) for s in picks}
        total = sum(weights.values())
        targets = {s: exposure * w / total for s, w in weights.items()}
        # cap each name, redistribute the excess to uncapped picks
        for _ in range(len(picks) + 1):
            excess = sum(max(0.0, w - self.weight_cap) for w in targets.values())
            if excess <= 1e-9:
                break
            targets = {s: min(w, self.weight_cap) for s, w in targets.items()}
            room = {s: self.weight_cap - w for s, w in targets.items() if w < self.weight_cap}
            room_total = sum(room.values())
            if room_total <= 1e-9:
                break
            for s in room:
                targets[s] += excess * room[s] / room_total
        # blend an equal-weight core under the momentum tilt: pure rotation
        # whipsaws on hourly noise, the core keeps beta while tilt concentrates
        core = CORE_SHARE / max(1, len(self.symbols))
        blended = {}
        for s in self.symbols:
            w = core + (1.0 - CORE_SHARE) * targets.get(s, 0.0)
            if w > 0.01:
                blended[s] = min(w, self.weight_cap)
        return blended

    def _pace_trade(self, ranked, info, held, equity, cash):
        """Smallest useful trade to stay on pace for the trade minimum."""
        for sym in ranked:
            if sym in held:
                continue
            amount = min(0.04 * equity, cash * 0.9, self._impact_cap(sym, IMPACT_FRAC))
            if amount >= max(self.min_notional, 5.0) and len(self.closes[sym]) >= 3:
                self.targets[sym] = max(self.targets.get(sym, 0.0), 0.04)
                return self._buy(sym, amount)
        for sym in reversed(ranked):
            if sym in held and held[sym][1] > 0.05 * equity:
                qty = int(held[sym][0] * 0.25)
                if qty > 0:
                    return self._sell(sym, qty, SELL_SLIP_BPS)
        return None

    def _impact_cap(self, sym, frac):
        depth = self.depth.get(sym)
        if not depth or depth <= 0:
            return float("inf")
        return max(frac * depth, max(self.min_notional, 1.0) * 2)

    def _cid(self):
        self.order_seq += 1
        return "o%d" % self.order_seq

    def _buy(self, sym, amount_usdc):
        units = int(amount_usdc * self.quote_unit)
        return {"side": "buy", "client_id": self._cid(), "symbol": sym,
                "notional_quote_units": str(max(units, 1)),
                "max_slippage_bps": BUY_SLIP_BPS}

    def _sell(self, sym, qty_units, slip_bps):
        return {"side": "sell", "client_id": self._cid(), "symbol": sym,
                "qty": str(max(int(qty_units), 1)),
                "max_slippage_bps": slip_bps}


def main():
    strategy = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue                      # bad line: never crash the run
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        if kind == "hello":
            if strategy is None:
                strategy = Strategy(msg)
        elif kind == "batch":
            if strategy is None:
                strategy = Strategy({})
            seq = msg.get("seq")
            try:
                orders = strategy.decide(msg)
            except Exception:
                orders = []               # a reply is owed whatever happens
            reply = {"type": "reply", "seq": seq if isinstance(seq, int) else 0,
                     "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return 0
        # unknown message types are ignored
    return 0


if __name__ == "__main__":
    sys.exit(main())
