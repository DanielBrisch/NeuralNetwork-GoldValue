use std::path::PathBuf;

use anyhow::Result;
use chrono::NaiveDate;
use clap::{Args, Parser, Subcommand};
use gold_forecast::{
    dataset::Dataset,
    experiment::{self, Config, Model, Report},
    market, plots,
};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    #[arg(long, global = true, default_value = "data", help = "Folder for downloaded market data")]
    data: PathBuf,
    #[arg(long, global = true, default_value = "results", help = "Folder for forecasts and metrics")]
    results: PathBuf,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Download daily prices from Yahoo Finance")]
    Fetch {
        #[arg(long, help = "Last day to keep. Defaults to yesterday (UTC)")]
        end: Option<NaiveDate>,
    },
    #[command(about = "Train and test every model year by year")]
    Evaluate(Training),
    #[command(about = "Draw the charts from saved results")]
    Plot {
        #[arg(long, default_value = "charts")]
        out: PathBuf,
    },
    #[command(about = "Forecast the next trading day")]
    Predict(Training),
}

#[derive(Args)]
struct Training {
    #[arg(
        long,
        default_value_t = Config::default().seeds,
        value_parser = clap::value_parser!(u64).range(1..),
        help = "Networks averaged per forecast"
    )]
    seeds: u64,
    #[arg(
        long,
        default_value_t = Config::default().driver_lag,
        help = "Days by which the other markets are delayed. Zero leaks later information"
    )]
    driver_lag: usize,
    #[arg(long, help = "Networks trained at the same time. Defaults to half of the logical cores")]
    jobs: Option<usize>,
}

impl Training {
    fn prepare(&self) -> Result<Config> {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        let jobs = self.jobs.unwrap_or(cores.div_ceil(2));
        rayon::ThreadPoolBuilder::new().num_threads(jobs).build_global()?;
        Ok(Config { seeds: self.seeds, driver_lag: self.driver_lag, ..Default::default() })
    }
}

fn print_table(report: &Report) {
    println!(
        "\n{:<30} {:>8} {:>8} {:>7} {:>9} {:>10} {:>7}",
        "Model", "MAE $", "RMSE $", "MAPE %", "R2 oos %", "Direction", "DM p"
    );
    let optional = |v: Option<f64>, digits: usize| v.map_or("-".to_string(), |v| format!("{v:.digits$}"));
    for m in &report.metrics {
        let label = Model::ALL.into_iter().find(|x| x.id() == m.model).map_or("?", Model::label);
        println!(
            "{label:<30} {:>8.2} {:>8.2} {:>7.3} {:>9.2} {:>10} {:>7}",
            m.mae_usd,
            m.rmse_usd,
            m.mape,
            m.r2_oos,
            optional(m.direction, 1),
            optional(m.dm_p, 3),
        );
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Fetch { end } => market::fetch_all(&cli.data, end)?,
        Command::Evaluate(training) => {
            let config = training.prepare()?;
            let data = Dataset::load(&cli.data, config.driver_lag)?;
            let (report, forecasts, curves) = experiment::run(&data, &config)?;
            experiment::save(&cli.results, &report, &forecasts, &curves)?;
            print_table(&report);
        }
        Command::Plot { out } => {
            let (report, forecasts, curves) = experiment::load(&cli.results)?;
            let data = Dataset::load(&cli.data, report.config.driver_lag)?;
            plots::draw_all(&out, &cli.data, &data, &report, &forecasts, &curves)?;
        }
        Command::Predict(training) => {
            let config = training.prepare()?;
            let data = Dataset::load(&cli.data, config.driver_lag)?;
            let last = data.len() - 1;
            println!("Last close: {:.2} on {}\n", data.close[last], data.dates[last]);
            for (model, change) in experiment::forecast_next(&data, &config) {
                println!(
                    "{:<30} {:>9.2} ({:+.2}%)",
                    model.label(),
                    data.close[last] * change.exp(),
                    100.0 * change.exp_m1()
                );
            }
            println!("\nThis is a research project, not investment advice.");
        }
    }
    Ok(())
}
