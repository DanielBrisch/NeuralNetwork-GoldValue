//! Downloading and caching daily market data from Yahoo Finance.

use std::{fs, path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use chrono::{DateTime, NaiveDate, Utc};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// A market series used by the project.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asset {
    /// Yahoo Finance symbol.
    pub symbol: &'static str,
    /// Name used for cache files and feature columns.
    pub id: &'static str,
    /// Name shown in charts.
    pub label: &'static str,
}

pub const GOLD: Asset = Asset { symbol: "GC=F", id: "gold", label: "Gold futures (USD/oz)" };

/// Markets that are usually linked to gold.
pub const DRIVERS: [Asset; 7] = [
    Asset { symbol: "SI=F", id: "silver", label: "Silver futures (USD/oz)" },
    Asset { symbol: "HG=F", id: "copper", label: "Copper futures (USD/lb)" },
    Asset { symbol: "CL=F", id: "oil", label: "WTI crude oil (USD/bbl)" },
    Asset { symbol: "DX-Y.NYB", id: "dollar", label: "US dollar index" },
    Asset { symbol: "^TNX", id: "yield10y", label: "US 10-year yield (%)" },
    Asset { symbol: "^GSPC", id: "sp500", label: "S&P 500" },
    Asset { symbol: "^VIX", id: "vix", label: "VIX volatility index" },
];

/// One daily bar. Days without a closing price are dropped on download.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bar {
    pub date: NaiveDate,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

#[derive(Deserialize)]
struct Response {
    chart: Chart,
}
#[derive(Deserialize)]
struct Chart {
    result: Option<Vec<Series>>,
}
#[derive(Deserialize)]
struct Series {
    timestamp: Vec<i64>,
    indicators: Indicators,
}
#[derive(Deserialize)]
struct Indicators {
    quote: Vec<Quote>,
}
#[derive(Deserialize)]
struct Quote {
    high: Vec<Option<f64>>,
    low: Vec<Option<f64>>,
    close: Vec<Option<f64>>,
}

/// Parses a Yahoo chart response, keeping only complete bars dated `end` or earlier.
fn parse(json: &str, end: NaiveDate) -> Result<Vec<Bar>> {
    let response: Response = serde_json::from_str(json)?;
    let series = response.chart.result.and_then(|r| r.into_iter().next()).context("the response has no data")?;
    let quote = series.indicators.quote.into_iter().next().context("the response has no quotes")?;

    let mut bars: Vec<Bar> = Vec::with_capacity(series.timestamp.len());
    for (i, &timestamp) in series.timestamp.iter().enumerate() {
        let date = DateTime::from_timestamp(timestamp, 0).context("invalid timestamp")?.date_naive();
        let (Some(Some(high)), Some(Some(low)), Some(Some(close))) =
            (quote.high.get(i), quote.low.get(i), quote.close.get(i))
        else {
            continue;
        };
        if date > end {
            continue;
        }
        let bar = Bar { date, high: *high, low: *low, close: *close };
        // Yahoo may repeat the most recent day; the later entry is the fresher one.
        match bars.last_mut() {
            Some(last) if last.date == date => *last = bar,
            _ => bars.push(bar),
        }
    }
    ensure!(!bars.is_empty(), "the response has no usable bars");
    ensure!(bars.is_sorted_by(|a, b| a.date < b.date), "dates are not in order");
    Ok(bars)
}

fn download(agent: &ureq::Agent, asset: Asset, end: NaiveDate) -> Result<Vec<Bar>> {
    let start = NaiveDate::from_ymd_opt(2000, 1, 1).unwrap();
    let seconds = |d: NaiveDate| d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
    let symbol = asset.symbol.replace('^', "%5E").replace('=', "%3D");
    let url = format!(
        "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={}&period2={}&interval=1d",
        seconds(start),
        seconds(end) + 2 * 86_400,
    );
    let body = agent.get(&url).header("User-Agent", "Mozilla/5.0").call()?.body_mut().read_to_string()?;
    parse(&body, end)
}

/// Downloads every series into `dir`, one CSV per asset.
///
/// The current UTC day is always left out, because its bar is still changing.
pub fn fetch_all(dir: &Path, end: Option<NaiveDate>) -> Result<()> {
    let yesterday = Utc::now().date_naive().pred_opt().unwrap();
    let end = end.map_or(yesterday, |d| d.min(yesterday));
    fs::create_dir_all(dir)?;
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(60))).build().into();

    let assets: Vec<Asset> = std::iter::once(GOLD).chain(DRIVERS).collect();
    assets.par_iter().try_for_each(|&asset| {
        let bars = download(&agent, asset, end).with_context(|| format!("could not download {}", asset.symbol))?;
        let mut writer = csv::Writer::from_path(dir.join(format!("{}.csv", asset.id)))?;
        for bar in &bars {
            writer.serialize(bar)?;
        }
        writer.flush()?;
        println!("{:<9} {} bars, {} to {}", asset.symbol, bars.len(), bars[0].date, bars[bars.len() - 1].date);
        Ok(())
    })
}

/// Reads a cached series.
pub fn load(dir: &Path, asset: Asset) -> Result<Vec<Bar>> {
    let path = dir.join(format!("{}.csv", asset.id));
    csv::Reader::from_path(&path)
        .with_context(|| format!("cannot read {}; run `gold fetch` first", path.display()))?
        .deserialize()
        .map(|row| row.map_err(Into::into))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_drops_gaps_future_days_and_duplicates() {
        // 2024-01-01, 2024-01-02 (no close), 2024-01-03 twice, 2024-01-04 (after `end`).
        let json = r#"{"chart":{"result":[{"timestamp":[1704085200,1704171600,1704258000,1704290000,1704344400],
            "indicators":{"quote":[{"high":[2,2,2,3,2],"low":[1,1,1,1,1],"close":[1.5,null,1.6,1.7,1.8]}]}}]}}"#;
        let bars = parse(json, NaiveDate::from_ymd_opt(2024, 1, 3).unwrap()).unwrap();
        assert_eq!(bars.iter().map(|b| b.close).collect::<Vec<_>>(), [1.5, 1.7]);
    }

    #[test]
    fn parse_reports_an_empty_response() {
        assert!(parse(r#"{"chart":{"result":null}}"#, NaiveDate::MAX).is_err());
    }
}
