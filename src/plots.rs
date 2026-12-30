//! Charts for the README, drawn from saved results.

use std::{fs, ops::Range, path::Path};

use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate, Weekday};
use plotters::{
    coord::{Shift, combinators::BindKeyPoints},
    prelude::*,
    style::text_anchor::{HPos, Pos, VPos},
};

use crate::{
    dataset::Dataset,
    experiment::{CurvePoint, Forecasts, Model, Report},
    market::{self, DRIVERS, GOLD},
    stats,
};

const SURFACE: RGBColor = RGBColor(255, 255, 255);
const INK: RGBColor = RGBColor(25, 25, 25);
const MUTED: RGBColor = RGBColor(102, 102, 102);
const GRID: RGBColor = RGBColor(230, 230, 230);
const BLUE: RGBColor = RGBColor(37, 125, 224);
const ORANGE: RGBColor = RGBColor(244, 114, 48);
const AQUA: RGBColor = RGBColor(0, 184, 148);
const VIOLET: RGBColor = RGBColor(106, 76, 226);
const FONT: &str = "sans-serif";

/// Each model keeps its colour in every chart.
fn color(model: Model) -> RGBColor {
    match model {
        Model::NoChange | Model::Drift => MUTED,
        Model::Linear => AQUA,
        Model::LstmPrice => VIOLET,
        Model::LstmGold => ORANGE,
        Model::LstmMarkets => BLUE,
    }
}

type Area<'a> = DrawingArea<SVGBackend<'a>, Shift>;
type Points = Vec<(NaiveDate, f64)>;

struct Line {
    label: &'static str,
    color: RGBColor,
    points: Points,
}

fn text(size: i32, color: RGBColor) -> TextStyle<'static> {
    (FONT, size).into_font().color(&color)
}

fn anchored(size: i32, color: RGBColor, h: HPos, v: VPos) -> TextStyle<'static> {
    text(size, color).pos(Pos::new(h, v))
}

/// Draws the title, subtitle and legend, and returns the space left for the plot.
fn canvas<'a>(
    path: &'a Path,
    size: (u32, u32),
    title: &str,
    subtitle: &str,
    legend: &[(&str, RGBColor)],
) -> Result<Area<'a>> {
    let root = SVGBackend::new(path, size).into_drawing_area();
    root.fill(&SURFACE)?;
    root.draw(&Text::new(title.to_string(), (40, 28), text(38, INK)))?;
    root.draw(&Text::new(subtitle.to_string(), (40, 76), text(25, MUTED)))?;
    let mut x = 40;
    for (label, color) in legend {
        root.draw(&PathElement::new([(x, 134), (x + 34, 134)], color.stroke_width(5)))?;
        root.draw(&Text::new(label.to_string(), (x + 46, 134), anchored(25, INK, HPos::Left, VPos::Center)))?;
        // Text width is only estimated here, so leave a generous gap.
        x += 100 + 13 * label.chars().count() as i32;
    }
    Ok(root.margin(if legend.is_empty() { 120 } else { 165 }, 24, 28, 40))
}

fn legend(lines: &[Line]) -> Vec<(&'static str, RGBColor)> {
    lines.iter().map(|l| (l.label, l.color)).collect()
}

/// Axis ticks: 1 January of evenly spaced years, or every other Monday for short periods.
fn ticks(first: NaiveDate, last: NaiveDate) -> Vec<NaiveDate> {
    let years = last.year() - first.year();
    if years < 2 {
        return first
            .iter_days()
            .take_while(|d| *d <= last)
            .filter(|d| d.weekday() == Weekday::Mon)
            .step_by(2)
            .collect();
    }
    let step = if years > 12 { 3 } else { 1 };
    (first.year()..=last.year())
        .filter(|y| y % step == 0)
        .filter_map(|y| NaiveDate::from_ymd_opt(y, 1, 1))
        .filter(|d| *d >= first)
        .collect()
}

/// Smallest range that holds every value, with some padding.
fn span<'a>(values: impl Iterator<Item = &'a f64>) -> Range<f64> {
    let (low, high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
    let pad = ((high - low) * 0.06).max(1e-9);
    low - pad..high + pad
}

/// Line chart over time. `band` shades a period and `zero` draws a reference line there.
fn time_chart(
    area: &Area,
    lines: &[Line],
    y_label: &str,
    x_format: &str,
    zero: Option<f64>,
    band: Option<(NaiveDate, NaiveDate)>,
) -> Result<()> {
    let first = lines.iter().map(|l| l.points[0].0).min().context("no lines")?;
    let last = lines.iter().map(|l| l.points[l.points.len() - 1].0).max().context("no lines")?;
    let range = span(lines.iter().flat_map(|l| l.points.iter().map(|p| &p.1)).chain(zero.iter()));

    let mut chart = ChartBuilder::on(area)
        .x_label_area_size(44)
        .y_label_area_size(110)
        .build_cartesian_2d((first..last).with_key_points(ticks(first, last)), range.clone())?;
    if let Some((from, to)) = band {
        let corners = [(from, range.start), (to, range.end)];
        chart.draw_series([Rectangle::new(corners, BLUE.mix(0.07).filled())])?;
    }
    chart
        .configure_mesh()
        .disable_x_mesh()
        .bold_line_style(GRID)
        .light_line_style(TRANSPARENT)
        .axis_style(GRID)
        .label_style(text(23, MUTED))
        .axis_desc_style(text(24, MUTED))
        .y_desc(y_label)
        .x_labels(12)
        .y_labels(6)
        .x_label_formatter(&|d| d.format(x_format).to_string())
        .y_label_formatter(&|v| number(*v))
        .draw()?;
    if let Some(level) = zero {
        chart.draw_series([PathElement::new([(first, level), (last, level)], MUTED.stroke_width(2))])?;
    }
    for line in lines {
        chart.draw_series(LineSeries::new(line.points.iter().copied(), line.color.stroke_width(2)))?;
    }
    Ok(())
}

/// Axis number with thousands separators and only the decimals it needs.
fn number(v: f64) -> String {
    if v.abs() < 1000.0 {
        let s = format!("{v:.3}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        return if s == "-0" { "0".into() } else { s.into() };
    }
    let digits = format!("{:.0}", v.abs());
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if v < 0.0 { format!("-{out}") } else { out }
}

/// Prices implied by return forecasts.
fn prices(forecasts: &Forecasts, returns: &[f64]) -> Points {
    (0..returns.len()).map(|i| (forecasts.dates[i], forecasts.today[i] * returns[i].exp())).collect()
}

fn gold_history(path: &Path, data: &Dataset, forecasts: &Forecasts) -> Result<()> {
    let from = forecasts.dates[0];
    let to = forecasts.dates[forecasts.dates.len() - 1];
    let subtitle = format!("Daily close, USD per ounce. The shaded years, from {}, are the test period.", from.year());
    let area = canvas(path, (1600, 800), "Gold price", &subtitle, &[])?;
    let points = data.dates.iter().copied().zip(data.close.iter().copied()).collect();
    time_chart(&area, &[Line { label: "Gold", color: INK, points }], "USD / oz", "%Y", None, Some((from, to)))?;
    Ok(area.present()?)
}

fn markets(path: &Path, data_dir: &Path) -> Result<()> {
    let area = canvas(
        path,
        (1600, 1500),
        "The eight markets in the data set",
        "Daily close. Each panel has its own scale.",
        &[],
    )?;
    for (asset, cell) in std::iter::once(GOLD).chain(DRIVERS).zip(area.split_evenly((4, 2))) {
        let points: Points = market::load(data_dir, asset)?.iter().map(|b| (b.date, b.close)).collect();
        cell.draw(&Text::new(asset.label, (30, 14), text(27, INK)))?;
        let line = Line { label: asset.label, color: BLUE, points };
        time_chart(&cell.margin(52, 14, 0, 24), &[line], "", "%Y", None, None)?;
    }
    Ok(area.present()?)
}

/// Blue to white to orange, for values from -1 to 1.
fn diverging(v: f64) -> RGBColor {
    let pole = if v < 0.0 { ORANGE } else { BLUE };
    let mix = |p: u8| (242.0 + (p as f64 - 242.0) * v.abs().min(1.0)) as u8;
    RGBColor(mix(pole.0), mix(pole.1), mix(pole.2))
}

fn correlations(path: &Path, data: &Dataset) -> Result<()> {
    let names: Vec<&str> =
        std::iter::once("Gold").chain(["Silver", "Copper", "Oil", "Dollar", "10y yield", "S&P 500", "VIX"]).collect();
    let columns: Vec<Vec<f64>> = (0..names.len()).map(|c| data.moves.iter().map(|r| r[c]).collect()).collect();
    let area = canvas(
        path,
        (1300, 1180),
        "How the markets move together",
        "Correlation of same-day moves over the whole sample.",
        &[],
    )?;
    let (left, top, cell_w, cell_h) = (150, 10, 134, 114);
    for (r, name) in names.iter().enumerate() {
        let y = top + r as i32 * cell_h;
        area.draw(&Text::new(*name, (left - 16, y + cell_h / 2), anchored(25, INK, HPos::Right, VPos::Center)))?;
        let x = left + r as i32 * cell_w + cell_w / 2;
        let below = top + names.len() as i32 * cell_h + 12;
        area.draw(&Text::new(*name, (x, below), anchored(25, INK, HPos::Center, VPos::Top)))?;
        for c in 0..=r {
            let v = stats::correlation(&columns[r], &columns[c]);
            let x = left + c as i32 * cell_w;
            area.draw(&Rectangle::new([(x, y), (x + cell_w - 3, y + cell_h - 3)], diverging(v).filled()))?;
            let ink = if v.abs() > 0.75 { SURFACE } else { INK };
            let label = Text::new(
                format!("{v:.2}"),
                (x + cell_w / 2, y + cell_h / 2),
                anchored(27, ink, HPos::Center, VPos::Center),
            );
            area.draw(&label)?;
        }
    }
    Ok(area.present()?)
}

fn rolling_correlation(path: &Path, data: &Dataset) -> Result<()> {
    const DAYS: usize = 252;
    let gold: Vec<f64> = data.moves.iter().map(|r| r[0]).collect();
    let line = |label, id: &str, color| {
        let column = 1 + DRIVERS.iter().position(|a| a.id == id).expect("known market");
        let other: Vec<f64> = data.moves.iter().map(|r| r[column]).collect();
        let points = (DAYS..=gold.len())
            .map(|end| (data.dates[end - 1], stats::correlation(&gold[end - DAYS..end], &other[end - DAYS..end])))
            .collect();
        Line { label, color, points }
    };
    let lines =
        [line("US dollar", "dollar", BLUE), line("10-year yield", "yield10y", ORANGE), line("S&P 500", "sp500", AQUA)];
    let area = canvas(
        path,
        (1600, 800),
        "Gold's links to other markets change over time",
        "Correlation of same-day moves over the previous 252 trading days.",
        &legend(&lines),
    )?;
    time_chart(&area, &lines, "Correlation", "%Y", Some(0.0), None)?;
    Ok(area.present()?)
}

fn price_level(path: &Path, forecasts: &Forecasts) -> Result<()> {
    let lines = [
        Line { label: "Actual price", color: INK, points: prices(forecasts, &forecasts.actual) },
        Line {
            label: "LSTM trained on the price (2023 method)",
            color: color(Model::LstmPrice),
            points: prices(forecasts, &forecasts.by_model[&Model::LstmPrice]),
        },
    ];
    let area = canvas(
        path,
        (1600, 800),
        "Learning the price itself",
        "Next-day forecasts, refitted every January on all earlier data.",
        &legend(&lines),
    )?;
    time_chart(&area, &lines, "USD / oz", "%Y", None, None)?;
    Ok(area.present()?)
}

fn zoom(path: &Path, forecasts: &Forecasts) -> Result<()> {
    let start = forecasts.dates.len().saturating_sub(60);
    let last_days = |returns: &[f64]| prices(forecasts, returns).split_off(start);
    let lines = [
        Line { label: "Actual price", color: INK, points: last_days(&forecasts.actual) },
        Line {
            label: "Next-day forecast (LSTM on returns, all markets)",
            color: color(Model::LstmMarkets),
            points: last_days(&forecasts.by_model[&Model::LstmMarkets]),
        },
    ];
    let area = canvas(
        path,
        (1600, 800),
        "Why a close fit proves little",
        "Last 60 days of the test. The forecast is close to the previous day's price, so it follows one day late.",
        &legend(&lines),
    )?;
    time_chart(&area, &lines, "USD / oz", "%d %b", None, None)?;
    Ok(area.present()?)
}

fn scatter(path: &Path, forecasts: &Forecasts) -> Result<()> {
    let forecast: Vec<f64> = forecasts.by_model[&Model::LstmMarkets].iter().map(|v| 100.0 * v).collect();
    let actual: Vec<f64> = forecasts.actual.iter().map(|v| 100.0 * v).collect();
    let subtitle = format!(
        "LSTM on returns, all markets. One dot per test day. Correlation {:.3}.",
        stats::correlation(&forecast, &actual)
    );
    let area = canvas(path, (1200, 1000), "Forecast and actual daily returns", &subtitle, &[])?;
    let (x, y) = (span(forecast.iter()), span(actual.iter()));
    let mut chart = ChartBuilder::on(&area)
        .x_label_area_size(80)
        .y_label_area_size(100)
        .build_cartesian_2d(x.clone(), y.clone())?;
    chart
        .configure_mesh()
        .bold_line_style(GRID)
        .light_line_style(TRANSPARENT)
        .axis_style(GRID)
        .label_style(text(23, MUTED))
        .axis_desc_style(text(24, MUTED))
        .x_desc("Forecast return (%), stretched scale")
        .y_desc("Actual return (%)")
        .x_labels(7)
        .y_labels(8)
        .x_label_formatter(&|v| number(*v))
        .y_label_formatter(&|v| number(*v))
        .draw()?;
    let axis = MUTED.stroke_width(2);
    chart.draw_series([
        PathElement::new([(x.start, 0.0), (x.end, 0.0)], axis),
        PathElement::new([(0.0, y.start), (0.0, y.end)], axis),
    ])?;
    let dots = forecast.iter().zip(&actual).map(|(&f, &a)| Circle::new((f, a), 5, BLUE.mix(0.35).filled()));
    chart.draw_series(dots)?;
    Ok(area.present()?)
}

fn cumulative_gain(path: &Path, forecasts: &Forecasts) -> Result<()> {
    let line = |model: Model| {
        let total: f64 = forecasts.actual.iter().map(|a| a * a).sum();
        let mut gain = 0.0;
        let points = forecasts.by_model[&model]
            .iter()
            .zip(&forecasts.actual)
            .zip(&forecasts.dates)
            .map(|((f, a), date)| {
                gain += 100.0 * (a * a - (f - a).powi(2)) / total;
                (*date, gain)
            })
            .collect();
        Line { label: model.label(), color: color(model), points }
    };
    let lines = [line(Model::LstmMarkets), line(Model::LstmGold), line(Model::Linear)];
    let area = canvas(
        path,
        (1600, 850),
        "Accuracy gained or lost against \"no change\"",
        "Running total of squared error saved, as % of the \"no change\" error. Rising means beating it.",
        &legend(&lines),
    )?;
    time_chart(&area, &lines, "Error saved (%)", "%Y", Some(0.0), None)?;
    Ok(area.present()?)
}

fn direction(path: &Path, report: &Report) -> Result<()> {
    let rows: Vec<(Model, f64, (f64, f64))> = report
        .metrics
        .iter()
        .filter_map(|m| {
            let model = Model::ALL.into_iter().find(|x| x.id() == m.model)?;
            Some((model, m.direction?, m.direction_ci?))
        })
        .collect();
    let bounds: Vec<f64> = rows.iter().flat_map(|r| [r.2.0, r.2.1]).chain([50.0]).collect();
    let range = span(bounds.iter());
    let area = canvas(
        path,
        (1600, 720),
        "How often each model gets the direction right",
        "Share of test days, with 95% confidence interval. The line at 50% is a coin flip.",
        &[],
    )?;
    let mut chart = ChartBuilder::on(&area)
        .x_label_area_size(80)
        .y_label_area_size(420)
        .margin_right(30)
        .build_cartesian_2d(range, 0.0..rows.len() as f64)?;
    chart
        .configure_mesh()
        .disable_y_mesh()
        .disable_y_axis()
        .bold_line_style(GRID)
        .light_line_style(TRANSPARENT)
        .axis_style(GRID)
        .label_style(text(23, MUTED))
        .axis_desc_style(text(24, MUTED))
        .x_desc("Days with the right direction (%)")
        .x_label_formatter(&|v| number(*v))
        .draw()?;
    chart.draw_series([PathElement::new([(50.0, 0.0), (50.0, rows.len() as f64)], MUTED.stroke_width(2))])?;
    for (i, (model, share, (low, high))) in rows.iter().enumerate() {
        let y = rows.len() as f64 - i as f64 - 0.5;
        chart.draw_series([PathElement::new([(*low, y), (*high, y)], BLUE.stroke_width(4))])?;
        chart.draw_series([Circle::new((*share, y), 9, BLUE.filled())])?;
        chart.draw_series([Text::new(
            format!("{share:.1}%"),
            (*share, y + 0.16),
            anchored(25, INK, HPos::Center, VPos::Bottom),
        )])?;
        let (_, py) = chart.backend_coord(&(*share, y));
        let (_, y0) = area.get_base_pixel();
        area.draw(&Text::new(model.label(), (400, py - y0), anchored(26, INK, HPos::Right, VPos::Center)))?;
    }
    Ok(area.present()?)
}

fn training_curve(path: &Path, curves: &[CurvePoint]) -> Result<()> {
    let id = Model::LstmMarkets.id();
    let fold = &curves.iter().rev().find(|p| p.model == id).context("no training curves")?.fold;
    let run: Vec<&CurvePoint> = curves.iter().filter(|p| p.model == id && p.fold == *fold && p.seed == 0).collect();
    let subtitle =
        format!("LSTM on returns, all markets, {fold} fold, first seed. A loss of 1 means no better than the average.");
    let area = canvas(
        path,
        (1400, 800),
        "Training stops when validation stops improving",
        &subtitle,
        &[("Training", BLUE), ("Validation", ORANGE)],
    )?;
    let all_losses: Vec<f64> = run.iter().flat_map(|p| [p.train, p.valid]).collect();
    let best = run.iter().min_by(|a, b| a.valid.total_cmp(&b.valid)).context("empty curve")?;
    let mut chart = ChartBuilder::on(&area)
        .x_label_area_size(80)
        .y_label_area_size(110)
        .margin_right(30)
        .build_cartesian_2d(1..run.len(), span(all_losses.iter()))?;
    chart
        .configure_mesh()
        .disable_x_mesh()
        .bold_line_style(GRID)
        .light_line_style(TRANSPARENT)
        .axis_style(GRID)
        .label_style(text(23, MUTED))
        .axis_desc_style(text(24, MUTED))
        .x_desc("Epoch")
        .y_desc("Mean squared error (scaled)")
        .x_labels(run.len().min(12))
        .y_label_formatter(&|v| number(*v))
        .draw()?;
    let losses = |value: fn(&CurvePoint) -> f64| run.iter().map(|p| (p.epoch, value(p))).collect::<Vec<_>>();
    let lines = [(BLUE, losses(|p| p.train)), (ORANGE, losses(|p| p.valid))];
    for (color, points) in lines {
        chart.draw_series(LineSeries::new(points, color.stroke_width(3)))?;
    }
    chart.draw_series([Circle::new((best.epoch, best.valid), 9, ORANGE.filled())])?;
    chart.draw_series([Text::new(
        "Weights kept",
        (best.epoch, best.valid - 0.006),
        anchored(25, INK, HPos::Center, VPos::Top),
    )])?;
    Ok(area.present()?)
}

/// Draws every chart into `out`.
pub fn draw_all(
    out: &Path,
    data_dir: &Path,
    data: &Dataset,
    report: &Report,
    forecasts: &Forecasts,
    curves: &[CurvePoint],
) -> Result<()> {
    fs::create_dir_all(out)?;
    gold_history(&out.join("01-gold-price.svg"), data, forecasts)?;
    markets(&out.join("02-markets.svg"), data_dir)?;
    correlations(&out.join("03-correlations.svg"), data)?;
    rolling_correlation(&out.join("04-rolling-correlation.svg"), data)?;
    price_level(&out.join("05-price-level-lstm.svg"), forecasts)?;
    zoom(&out.join("06-one-day-late.svg"), forecasts)?;
    training_curve(&out.join("07-training-curve.svg"), curves)?;
    scatter(&out.join("08-forecast-vs-actual.svg"), forecasts)?;
    direction(&out.join("09-direction.svg"), report)?;
    cumulative_gain(&out.join("10-cumulative-gain.svg"), forecasts)?;
    println!("10 charts written to {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::number;

    #[test]
    fn numbers_are_readable() {
        assert_eq!(number(1234567.0), "1,234,567");
        assert_eq!(number(-1500.0), "-1,500");
        assert_eq!(number(0.25), "0.25");
        assert_eq!(number(100.0), "100");
        assert_eq!(number(-0.00001), "0");
    }
}
