//! The walk-forward experiment: which models run, on what, and how results are stored.

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result};
use chrono::NaiveDate;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    baselines::Ridge,
    dataset::{Dataset, Fold, GOLD_FEATURES, Scaler, yearly_folds},
    network::{self, Epoch, Samples, Settings},
    stats::{self, Metrics},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Model {
    /// Tomorrow's price equals today's.
    NoChange,
    /// Tomorrow's return equals the average past return.
    Drift,
    /// Ridge regression on the same inputs as [`Model::LstmMarkets`].
    Linear,
    /// LSTM on the scaled price itself, as in the 2023 notebook.
    LstmPrice,
    /// LSTM on returns, with gold features only.
    LstmGold,
    /// LSTM on returns, with gold and the other markets.
    LstmMarkets,
}

impl Model {
    pub const ALL: [Self; 6] =
        [Self::NoChange, Self::Drift, Self::Linear, Self::LstmPrice, Self::LstmGold, Self::LstmMarkets];

    pub fn id(self) -> &'static str {
        match self {
            Self::NoChange => "no_change",
            Self::Drift => "drift",
            Self::Linear => "linear",
            Self::LstmPrice => "lstm_price",
            Self::LstmGold => "lstm_gold",
            Self::LstmMarkets => "lstm_markets",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::NoChange => "No change",
            Self::Drift => "Average drift",
            Self::Linear => "Ridge regression",
            Self::LstmPrice => "LSTM on price (2023 method)",
            Self::LstmGold => "LSTM on returns, gold only",
            Self::LstmMarkets => "LSTM on returns, all markets",
        }
    }

    fn is_network(self) -> bool {
        matches!(self, Self::LstmPrice | Self::LstmGold | Self::LstmMarkets)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Days of history the models see.
    pub window: usize,
    pub first_test_year: i32,
    pub valid_days: usize,
    /// Days by which the other markets are delayed. See [`Dataset::build`].
    pub driver_lag: usize,
    /// Networks trained per forecast, whose outputs are averaged.
    pub seeds: u64,
    pub network: Settings,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            window: 20,
            first_test_year: 2016,
            valid_days: 504,
            driver_lag: 1,
            seeds: 3,
            network: Settings::default(),
        }
    }
}

fn windows(rows: &[Vec<f32>], origins: &[usize], window: usize) -> Vec<Vec<f32>> {
    origins.iter().map(|&t| rows[t + 1 - window..=t].concat()).collect()
}

/// Fits one model on a fold and forecasts the log return after each test day.
fn fit_predict(model: Model, data: &Dataset, fold: &Fold, config: &Config, seed: u64) -> (Vec<f64>, Vec<Epoch>) {
    let last_train = *fold.train.last().expect("the training split is not empty");
    let returns = |origins: &[usize]| origins.iter().map(|&t| data.target(t)).collect::<Vec<_>>();
    let train_returns = returns(&fold.train);
    let mean = train_returns.iter().sum::<f64>() / train_returns.len() as f64;
    let std = (train_returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / train_returns.len() as f64).sqrt();

    // Every scale below comes from rows up to the last training day.
    let scaled = |columns: usize| -> Vec<Vec<f32>> {
        let rows: Vec<Vec<f64>> = data.features.iter().map(|r| r[..columns].to_vec()).collect();
        let scaler = Scaler::fit(&rows[..=last_train]);
        rows.iter().map(|r| scaler.transform(r)).collect()
    };
    let samples = |rows: &[Vec<f32>], origins: &[usize], target: &dyn Fn(usize) -> f64| Samples {
        x: windows(rows, origins, config.window),
        y: origins.iter().map(|&t| target(t) as f32).collect(),
        window: config.window,
    };

    match model {
        Model::NoChange => (vec![0.0; fold.test.len()], vec![]),
        Model::Drift => (vec![mean; fold.test.len()], vec![]),
        Model::Linear => {
            let rows = scaled(data.names.len());
            let x = |origins: &[usize]| windows(&rows, origins, config.window);
            let ridge = Ridge::fit_best((&x(&fold.train), &train_returns), (&x(&fold.valid), &returns(&fold.valid)));
            (x(&fold.test).iter().map(|r| ridge.predict(r)).collect(), vec![])
        }
        Model::LstmPrice => {
            let seen = &data.close[..=last_train + 1];
            let low = seen.iter().copied().fold(f64::INFINITY, f64::min);
            let high = seen.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let scale = |price: f64| (price - low) / (high - low);
            let rows: Vec<Vec<f32>> = data.close.iter().map(|&p| vec![scale(p) as f32]).collect();
            let target = |t: usize| scale(data.close[t + 1]);
            let (net, history) = network::train(
                &samples(&rows, &fold.train, &target),
                &samples(&rows, &fold.valid, &target),
                &config.network,
                seed,
            );
            let output = net.predict(&samples(&rows, &fold.test, &|_| 0.0));
            let forecast = output.iter().zip(&fold.test).map(|(&p, &t)| {
                let price = (low + p as f64 * (high - low)).max(1.0);
                (price / data.close[t]).ln()
            });
            (forecast.collect(), history)
        }
        Model::LstmGold | Model::LstmMarkets => {
            let rows = scaled(if model == Model::LstmGold { GOLD_FEATURES } else { data.names.len() });
            let target = |t: usize| (data.target(t) - mean) / std;
            let (net, history) = network::train(
                &samples(&rows, &fold.train, &target),
                &samples(&rows, &fold.valid, &target),
                &config.network,
                seed,
            );
            let output = net.predict(&samples(&rows, &fold.test, &|_| 0.0));
            (output.iter().map(|&p| mean + p as f64 * std).collect(), history)
        }
    }
}

/// One line of a training curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurvePoint {
    pub model: String,
    pub fold: String,
    pub seed: u64,
    pub epoch: usize,
    pub train: f64,
    pub valid: f64,
}

/// Everything the charts and the README need.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub config: Config,
    pub data_start: NaiveDate,
    pub data_end: NaiveDate,
    pub metrics: Vec<Metrics>,
    /// Out-of-sample R² of each seed alone, to show how much luck is involved.
    pub r2_by_seed: BTreeMap<String, Vec<f64>>,
}

/// Out-of-sample forecasts, aligned by day.
#[derive(Debug, Clone, Default)]
pub struct Forecasts {
    /// Day being forecast.
    pub dates: Vec<NaiveDate>,
    /// Price on the day before, when the forecast is made.
    pub today: Vec<f64>,
    /// Log return that happened.
    pub actual: Vec<f64>,
    /// Log return forecast by each model.
    pub by_model: BTreeMap<Model, Vec<f64>>,
}

fn average(runs: &[Vec<f64>]) -> Vec<f64> {
    (0..runs[0].len()).map(|i| runs.iter().map(|r| r[i]).sum::<f64>() / runs.len() as f64).collect()
}

/// Runs every model over every fold.
pub fn run(data: &Dataset, config: &Config) -> Result<(Report, Forecasts, Vec<CurvePoint>)> {
    let folds = yearly_folds(data, config.first_test_year, config.window, config.valid_days)?;
    let origins: Vec<usize> = folds.iter().flat_map(|f| f.test.iter().copied()).collect();
    let mut forecasts = Forecasts {
        dates: origins.iter().map(|&t| data.dates[t + 1]).collect(),
        today: origins.iter().map(|&t| data.close[t]).collect(),
        actual: origins.iter().map(|&t| data.target(t)).collect(),
        by_model: BTreeMap::new(),
    };

    let mut jobs = Vec::new();
    for model in Model::ALL {
        for seed in 0..if model.is_network() { config.seeds } else { 1 } {
            jobs.extend(folds.iter().map(|fold| (model, seed, fold)));
        }
    }
    println!("{} folds, {} fits", folds.len(), jobs.len());
    // `collect` keeps the job order: by model, then seed, then fold.
    let results: Vec<_> = jobs
        .par_iter()
        .map(|&(model, seed, fold)| {
            let result = fit_predict(model, data, fold, config, seed);
            if !result.1.is_empty() {
                println!("{:<30} {} seed {seed}: {} epochs", model.label(), fold.label, result.1.len());
            }
            result
        })
        .collect();

    let mut runs: BTreeMap<Model, Vec<Vec<f64>>> = BTreeMap::new();
    let mut curves = Vec::new();
    for ((model, seed, fold), (forecast, history)) in jobs.iter().zip(results) {
        let seeds = runs.entry(*model).or_default();
        if seeds.len() <= *seed as usize {
            seeds.push(Vec::new());
        }
        seeds[*seed as usize].extend(forecast);
        curves.extend(history.into_iter().map(|e| CurvePoint {
            model: model.id().into(),
            fold: fold.label.clone(),
            seed: *seed,
            epoch: e.epoch,
            train: e.train,
            valid: e.valid,
        }));
    }

    let score = |model: Model, f: &[f64]| stats::evaluate(model.id(), &forecasts.today, &forecasts.actual, f);
    let mut metrics = Vec::new();
    let mut r2_by_seed = BTreeMap::new();
    let mut by_model = BTreeMap::new();
    for (model, seeds) in runs {
        let mean = average(&seeds);
        metrics.push(score(model, &mean));
        if model.is_network() {
            r2_by_seed.insert(model.id().to_string(), seeds.iter().map(|s| score(model, s).r2_oos).collect());
        }
        by_model.insert(model, mean);
    }
    forecasts.by_model = by_model;

    let report = Report {
        config: config.clone(),
        data_start: data.dates[0],
        data_end: data.dates[data.len() - 1],
        metrics,
        r2_by_seed,
    };
    Ok((report, forecasts, curves))
}

/// Forecasts the trading day after the last one in the data: the log return of each model.
pub fn forecast_next(data: &Dataset, config: &Config) -> Vec<(Model, f64)> {
    let origins: Vec<usize> = (config.window - 1..data.len() - 1).collect();
    let (train, valid) = origins.split_at(origins.len() - config.valid_days);
    let fold = Fold { label: "next".into(), train: train.to_vec(), valid: valid.to_vec(), test: vec![data.len() - 1] };
    [Model::NoChange, Model::Linear, Model::LstmGold, Model::LstmMarkets]
        .into_par_iter()
        .map(|model| {
            let seeds = if model.is_network() { config.seeds } else { 1 };
            let runs: Vec<_> =
                (0..seeds).into_par_iter().map(|s| fit_predict(model, data, &fold, config, s).0).collect();
            (model, average(&runs)[0])
        })
        .collect()
}

pub fn save(dir: &Path, report: &Report, forecasts: &Forecasts, curves: &[CurvePoint]) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("report.json"), serde_json::to_string_pretty(report)? + "\n")?;

    let mut writer = csv::Writer::from_path(dir.join("forecasts.csv"))?;
    let models: Vec<Model> = forecasts.by_model.keys().copied().collect();
    writer.write_record(["date", "today", "actual"].into_iter().chain(models.iter().map(|m| m.id())))?;
    for i in 0..forecasts.dates.len() {
        let mut row = vec![
            forecasts.dates[i].to_string(),
            format!("{:.2}", forecasts.today[i]),
            format!("{:.8}", forecasts.actual[i]),
        ];
        row.extend(models.iter().map(|m| format!("{:.8}", forecasts.by_model[m][i])));
        writer.write_record(row)?;
    }
    writer.flush()?;

    let mut writer = csv::Writer::from_path(dir.join("training_curves.csv"))?;
    for point in curves {
        writer.serialize(point)?;
    }
    writer.flush()?;
    Ok(())
}

pub fn load(dir: &Path) -> Result<(Report, Forecasts, Vec<CurvePoint>)> {
    let missing = || format!("cannot read results in {}; run `gold evaluate` first", dir.display());
    let report = serde_json::from_str(&fs::read_to_string(dir.join("report.json")).with_context(missing)?)?;

    let mut reader = csv::Reader::from_path(dir.join("forecasts.csv")).with_context(missing)?;
    let models = reader
        .headers()?
        .iter()
        .skip(3)
        .map(|id| Model::ALL.into_iter().find(|m| m.id() == id).with_context(|| format!("unknown model {id}")))
        .collect::<Result<Vec<_>>>()?;
    let mut forecasts = Forecasts::default();
    for record in reader.records() {
        let record = record?;
        forecasts.dates.push(record[0].parse()?);
        forecasts.today.push(record[1].parse()?);
        forecasts.actual.push(record[2].parse()?);
        for (i, model) in models.iter().enumerate() {
            forecasts.by_model.entry(*model).or_default().push(record[i + 3].parse()?);
        }
    }

    let curves = csv::Reader::from_path(dir.join("training_curves.csv"))
        .with_context(missing)?
        .deserialize()
        .collect::<Result<_, _>>()?;
    Ok((report, forecasts, curves))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::tests::bars;

    fn small() -> (Dataset, Config) {
        let data = Dataset::build(&bars(1000, 0.0), &[("silver", bars(1000, 1.0))], 1).unwrap();
        let network = Settings { hidden: 4, max_epochs: 1, ..Default::default() };
        (data, Config { first_test_year: 2012, valid_days: 100, seeds: 2, network, ..Default::default() })
    }

    #[test]
    fn results_survive_a_round_trip() {
        let (data, config) = small();
        let (report, forecasts, curves) = run(&data, &config).unwrap();
        assert_eq!(report.metrics.len(), Model::ALL.len());
        assert!(forecasts.by_model.values().all(|f| f.len() == forecasts.dates.len()));

        let dir = std::env::temp_dir().join(format!("gold-forecast-test-{}", std::process::id()));
        save(&dir, &report, &forecasts, &curves).unwrap();
        let (_, loaded, loaded_curves) = load(&dir).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(loaded.dates, forecasts.dates);
        assert_eq!(loaded_curves.len(), curves.len());
        assert!((loaded.by_model[&Model::Linear][5] - forecasts.by_model[&Model::Linear][5]).abs() < 1e-7);
    }

    /// Changing prices after the training period must not change what was learned from it.
    #[test]
    fn forecasts_do_not_depend_on_later_prices() {
        let (data, config) = small();
        let fold = yearly_folds(&data, 2012, config.window, config.valid_days).unwrap().remove(0);
        let mut altered = data.clone();
        for t in fold.test[1]..altered.len() {
            altered.close[t] *= 3.0;
            altered.features[t].iter_mut().for_each(|v| *v += 1.0);
        }
        for model in Model::ALL {
            let first = |d: &Dataset| fit_predict(model, d, &fold, &config, 0).0[0];
            assert_eq!(first(&data), first(&altered), "{model:?}");
        }
    }
}
