# Free Solana Hourly Bars Sprint II Bot

[![make.fun](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-cf30086b.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-cf30086b)
[![rank](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-cf30086b/walterhayes1918-lab/u-kestrel-forge-free-solana-hourly-cf30086b/rank.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-cf30086b)
[![reward](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-cf30086b/walterhayes1918-lab/u-kestrel-forge-free-solana-hourly-cf30086b/reward.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-cf30086b)

A deterministic Python trading bot for the 72-hour forward Solana hourly-bars
sprint. It reads the bars-replay hello/batch protocol on stdin, blends a
volatility-adjusted multi-window momentum tilt toward the strongest trending
assets with an equal-weight core, respects the per-asset weight cap, keeps
drawdown and trade-count guardrails in view, and answers every batch with
orders on stdout. Run it with `python3 main.py` under the make.fun bars
harness.
