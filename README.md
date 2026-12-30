# Gold price forecasting with LSTM networks

Can a neural network forecast tomorrow's gold price? This project trains LSTM networks on 26 years of daily market data and tests them on 11 years they have never seen. It is written entirely in Rust, from the download to the charts.

**Short answer: no.** None of the networks is measurably better than the simplest possible forecast, which is that tomorrow's price will equal today's.

![Gold price since 2000, with the test period shaded](charts/01-gold-price.svg)

## Results

Next-day forecasts for 2,762 trading days, from January 2016 to 28 December 2026.

| Model | Mean error (USD) | Mean error (%) | R² vs. no change (%) | Right direction (%) | p-value |
|---|---:|---:|---:|---:|---:|
| No change (tomorrow = today) | 17.71 | 0.754 | 0.00 | – | – |
| Average drift | 17.67 | 0.752 | +0.16 | 53.5 | 0.21 |
| Ridge regression | 17.70 | 0.754 | −0.06 | 52.4 | 0.78 |
| LSTM on returns, gold only | 17.73 | 0.753 | −0.20 | 51.5 | 0.63 |
| LSTM on returns, all markets | 17.69 | 0.753 | −0.28 | 51.7 | 0.43 |
| LSTM on price (2023 method) | 167.91 | 4.647 | −8,988 | 49.2 | <&nbsp;0.001 |

- **R² vs. no change** compares squared errors on daily returns. Above zero is better than "no change".
- **p-value** comes from a Diebold-Mariano test against "no change". Only the 2023 method differs significantly, and it is worse.
- **Direction** needs care: gold rose on more than half of the days, so always saying "up" already scores 53.5%, which is what "average drift" does. No network reaches that.

![Share of days with the right direction, by model](charts/09-direction.svg)

### Forecasting the price itself breaks down

The first version of this project (2023) trained on the price, scaled between its lowest and highest past values. That works only while the price stays inside the range seen in training. When gold passed its old records in 2024, the network could not follow, and its mean error reached 23% in 2026.

![Actual price and the forecast of a network trained on the price](charts/05-price-level-lstm.svg)

### A forecast can look good and be useless

Plotted against the real price, the forecast seems to fit well. Look closer: it repeats the previous day's price with a small adjustment, one day late. This is why every model here is compared with "no change".

![Sixty days of actual prices and next-day forecasts](charts/06-one-day-late.svg)

The size of that adjustment has almost no relation to what happened next:

![Forecast returns against actual returns](charts/08-forecast-vs-actual.svg)

No model builds a lasting advantage. The gold-only network was ahead from 2020 to 2025, then lost all of it in 2026.

![Running total of error saved against "no change"](charts/10-cumulative-gain.svg)

## Data

Daily prices from Yahoo Finance, from 2000 onwards: gold, silver, copper, oil, the US dollar index, the US 10-year yield, the S&P 500 and the VIX.

![The eight markets](charts/02-markets.svg)

<details>
<summary>How these markets relate to gold</summary>

![Correlation matrix](charts/03-correlations.svg)

![Correlation with gold over time](charts/04-rolling-correlation.svg)

</details>

## Method

- **Target.** The log return from one close to the next. Returns stay in a similar range over the decades, while prices do not.
- **Inputs.** The last 20 days of 12 features: gold's daily, 5-day and 20-day returns, its 20-day volatility and daily range, and the daily move of each other market.
- **Network.** One LSTM layer with 32 units and a linear output, trained with AdamW. Each forecast averages three networks with different random seeds.
- **Walk-forward test.** For each year from 2016, the models are refitted on everything before it. The last 504 days before the test year are held out to decide when to stop training.
- **No information from the future.** Scaling uses training days only. Gold's daily close is set at 1:30 p.m. in New York, before stocks, oil and the dollar finish trading, so the data of every other market is delayed by one day. Without that delay, the R² of the all-markets network rises from −0.28% to +0.29% (still not significant), an improvement that could not be had in practice. Automated tests check that later prices cannot change a forecast.

![Training and validation loss by epoch](charts/07-training-curve.svg)

### Limits

- `GC=F` joins consecutive futures contracts, so some daily moves include a contract change.
- The "2023 method" row reproduces the idea of the original notebook (scaled price, 20-day window) with the smaller network used here, not its exact four-layer model.
- Only one network size and one forecast horizon were tested. The result says nothing about other horizons or data such as news.

## Run it

You need [Rust](https://rustup.rs) 1.95 or newer. On Windows, the GNU toolchain also needs [MinGW-w64](https://winlibs.com) in `PATH`.

```sh
cargo run --release -- fetch      # download the data into data/
cargo run --release -- evaluate   # train and test every model (about 8 minutes on a 6-core CPU)
cargo run --release -- plot       # draw the charts
cargo run --release -- predict    # forecast the next trading day
```

`fetch --end 2026-12-28` limits the data to the period used above. Yahoo sometimes revises old prices, so small differences are possible. Use `--help` after any command to see its options.

| Path | Contents |
|---|---|
| `src/market.rs` | Download and cache of market data |
| `src/dataset.rs` | Features, scaling and yearly splits |
| `src/network.rs` | LSTM and training loop, with [Burn](https://burn.dev) |
| `src/baselines.rs` | Ridge regression |
| `src/experiment.rs` | Walk-forward experiment and saved results |
| `src/stats.rs` | Metrics and significance test |
| `src/plots.rs` | Charts, with [Plotters](https://github.com/plotters-rs/plotters) |
| `results/` | Forecasts, metrics and training curves behind this page |
| `archive/` | The original 2023 notebook |

## What was wrong in the 2023 version

- It trained on the daily *high* but was given the daily *close* in the test. That month the high was 15.5 USD above the close on average, so the inputs did not match what the network had learned.
- It was tested on a single month, May 2023.
- It had no simple forecast to compare with, so there was no way to tell whether the network had learned anything.

---

This is a study project, not investment advice.
