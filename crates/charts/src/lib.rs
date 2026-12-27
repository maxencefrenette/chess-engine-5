//! Dedicated SVG charts for experiment reports.
mod style;

use std::{error::Error, ops::Range, path::Path};

use plotters::{
    prelude::*,
    style::text_anchor::{HPos, Pos, VPos},
};
use serde::Deserialize;
use style::{FONT, INK, LINE_WIDTH, color, frame};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Deserialize)]
pub struct NumericNelo {
    pub x: f64,
    pub nelo: f64,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Deserialize)]
pub struct CategoricalNelo {
    pub label: String,
    pub nelo: f64,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Deserialize)]
pub struct NumericLoss {
    pub x: f64,
    pub loss: f64,
}

#[derive(Deserialize)]
pub struct CategoricalLoss {
    pub label: String,
    pub loss: f64,
}

#[derive(Clone, Copy)]
pub enum Gauntlet {
    Model,
    Search,
}

#[derive(Deserialize, chess_config::TomlConfig)]
pub struct Calibration {
    pub loss_stddev: f64,
    pub training_nelo_stddev: f64,
}

impl Calibration {
    pub fn nelo_numeric(
        &self,
        path: &Path,
        x_label: &str,
        gauntlet: Gauntlet,
        rows: &[NumericNelo],
    ) -> Result<()> {
        let points = rows
            .iter()
            .map(|r| Point::nelo(r.x, r.nelo, r.lower, r.upper))
            .collect();
        draw(
            path,
            x_label,
            self.nelo_metric(gauntlet),
            Axis::Numeric,
            points,
        )
    }

    pub fn nelo_categorical(
        &self,
        path: &Path,
        x_label: &str,
        gauntlet: Gauntlet,
        rows: &[CategoricalNelo],
    ) -> Result<()> {
        categorical_nelo(path, x_label, self.nelo_metric(gauntlet), rows)
    }

    fn nelo_metric(&self, gauntlet: Gauntlet) -> Metric {
        Metric::Nelo(gauntlet, self.training_nelo_stddev)
    }
}

/// Each observation is a fixed checkpoint playing the same external opponent.
pub fn nelo_history(path: &Path, rows: &[CategoricalNelo]) -> Result<()> {
    categorical_nelo(path, "Benchmark date", Metric::History, rows)
}

fn categorical_nelo(
    path: &Path,
    x_label: &str,
    metric: Metric,
    rows: &[CategoricalNelo],
) -> Result<()> {
    let labels = rows.iter().map(|r| r.label.as_str()).collect();
    let points = rows
        .iter()
        .enumerate()
        .map(|(i, r)| Point::nelo(i as f64, r.nelo, r.lower, r.upper))
        .collect();
    draw(path, x_label, metric, Axis::Categories(labels), points)
}

fn margin(stddev: f64) -> Result<f64> {
    if !stddev.is_finite() || stddev < 0.0 {
        return Err("standard deviation must be finite and nonnegative".into());
    }
    Ok(1.96 * stddev)
}

impl Calibration {
    pub fn loss_numeric(&self, path: &Path, x_label: &str, rows: &[NumericLoss]) -> Result<()> {
        let margin = margin(self.loss_stddev)?;
        let points = rows
            .iter()
            .map(|r| Point::loss(r.x, r.loss, margin))
            .collect();
        draw(path, x_label, Metric::Loss, Axis::Numeric, points)
    }

    pub fn loss_categorical(
        &self,
        path: &Path,
        x_label: &str,
        rows: &[CategoricalLoss],
    ) -> Result<()> {
        let margin = margin(self.loss_stddev)?;
        let labels = rows.iter().map(|r| r.label.as_str()).collect();
        let points = rows
            .iter()
            .enumerate()
            .map(|(i, r)| Point::loss(i as f64, r.loss, margin))
            .collect();
        draw(
            path,
            x_label,
            Metric::Loss,
            Axis::Categories(labels),
            points,
        )
    }
}
struct Point {
    x: f64,
    y: f64,
    lower: f64,
    upper: f64,
}

impl Point {
    fn nelo(x: f64, y: f64, lower: f64, upper: f64) -> Self {
        Self { x, y, lower, upper }
    }

    // One independently trained candidate against a fixed checkpoint.
    fn include_training_noise(&mut self, training_margin: f64) {
        self.lower = self.y - (self.y - self.lower).hypot(training_margin);
        self.upper = self.y + (self.upper - self.y).hypot(training_margin);
    }

    fn loss(x: f64, y: f64, margin: f64) -> Self {
        Self {
            x,
            y,
            lower: y - margin,
            upper: y + margin,
        }
    }
}

enum Axis<'a> {
    Numeric,
    Categories(Vec<&'a str>),
}

enum Metric {
    Loss,
    Nelo(Gauntlet, f64),
    History,
}

fn range(values: impl Iterator<Item = f64>) -> Result<Range<f64>> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for value in values {
        if !value.is_finite() {
            return Err("chart values must be finite".into());
        }
        min = min.min(value);
        max = max.max(value);
    }
    let padding = if min == max {
        min.abs().max(1.0) * 0.05
    } else {
        (max - min) * 0.05
    };
    let bounds = min - padding..max + padding;
    if !(bounds.end - bounds.start).is_finite() {
        return Err("chart values exceed the axis range".into());
    }
    Ok(bounds)
}

fn numeric_ticks(points: &[Point], x: &Range<f64>) -> Vec<(f64, String)> {
    let mut ticks: Vec<_> = points.iter().map(|p| (p.x, p.x.to_string())).collect();
    ticks.dedup_by(|a, b| a.0 == b.0);
    // Fall back to evenly spaced numeric ticks when observed values would overlap.
    if ticks.array_windows().any(|[(a, first), (b, second)]| {
        (b - a) / (x.end - x.start) * 600.0 < (first.len() + second.len()) as f64 * 4.5 + 8.0
    }) {
        ticks.clear();
    }
    ticks
}

fn prepare_y_axis(points: &mut [Point], metric: &Metric) -> Result<Range<f64>> {
    if points.is_empty() {
        return Err("chart needs at least one point".into());
    }
    for point in points.iter() {
        if !(point.lower <= point.y && point.y <= point.upper) {
            return Err("expected lower <= estimate <= upper".into());
        }
    }
    if let Metric::Nelo(Gauntlet::Model, sd) = metric {
        let training_margin = margin(*sd)?;
        for point in points.iter_mut() {
            point.include_training_noise(training_margin);
        }
    }
    let zero = (!matches!(metric, Metric::Loss)).then_some(0.0);
    range(points.iter().flat_map(|p| [p.lower, p.upper]).chain(zero))
}

fn draw(
    path: &Path,
    x_label: &str,
    metric: Metric,
    axis: Axis,
    mut points: Vec<Point>,
) -> Result<()> {
    let y = prepare_y_axis(&mut points, &metric)?;

    let connected = matches!(axis, Axis::Numeric) || matches!(metric, Metric::History);
    let (x, width, ticks) = match axis {
        Axis::Numeric => {
            let x = range(points.iter().map(|p| p.x))?;
            points.sort_by(|a, b| a.x.total_cmp(&b.x));
            let ticks = numeric_ticks(&points, &x);
            (x, 720, ticks)
        }
        Axis::Categories(labels) => {
            if labels.iter().any(|s| s.trim().is_empty()) {
                return Err("category labels must not be empty".into());
            }
            let longest = labels.iter().map(|s| s.chars().count()).max().unwrap_or(0);
            let width = u32::try_from((120 + labels.len() * (9 * longest + 24)).max(720))?;
            let x = -0.5..labels.len() as f64 - 0.5;
            let ticks = labels
                .into_iter()
                .enumerate()
                .map(|(i, s)| (i as f64, s.to_owned()))
                .collect();
            (x, width, ticks)
        }
    };

    let (name, y_label) = match metric {
        Metric::Nelo(Gauntlet::Model, _) => ("nElo", "nElo (95% CI, match + training)"),
        Metric::Nelo(Gauntlet::Search, _) | Metric::History => {
            ("nElo", "nElo (95% CI, match only)")
        }
        Metric::Loss => ("Loss", "Loss (95% CI)"),
    };
    let root = SVGBackend::new(path, (width, 420)).into_drawing_area();
    root.fill(&WHITE)?;
    let mut chart = ChartBuilder::on(&root)
        .caption(
            format!("{name} vs {x_label}"),
            (FONT, 20).into_font().color(&INK),
        )
        .margin(24)
        .x_label_area_size(48)
        .y_label_area_size(72)
        .build_cartesian_2d(x.clone(), y.clone())?;
    let mut mesh = chart.configure_mesh();
    if !ticks.is_empty() {
        mesh.x_labels(0);
    }
    mesh.x_desc(x_label)
        .y_desc(y_label)
        .label_style((FONT, 15).into_font().color(&INK))
        .axis_desc_style((FONT, 17).into_font().color(&INK))
        .axis_style(INK)
        .disable_mesh()
        .draw()?;
    for (value, label) in ticks {
        let (px, py) = chart.backend_coord(&(value, y.start));
        root.draw(&PathElement::new([(px, py), (px, py - 4)], INK))?;
        root.draw(&Text::new(
            label,
            (px, py + 8),
            (FONT, 15)
                .into_font()
                .color(&INK)
                .pos(Pos::new(HPos::Center, VPos::Top)),
        ))?;
    }
    if !matches!(metric, Metric::Loss) {
        chart.draw_series([PathElement::new(
            [(x.start, 0.0), (x.end, 0.0)],
            INK.mix(0.4),
        )])?;
    }
    if connected {
        chart.draw_series(LineSeries::new(
            points.iter().map(|p| (p.x, p.y)),
            color(0, 1).stroke_width(LINE_WIDTH),
        ))?;
    }
    for (i, p) in points.iter().enumerate() {
        let ink = if connected {
            color(0, 1)
        } else {
            color(i, points.len())
        };
        chart.draw_series([ErrorBar::new_vertical(
            p.x,
            p.lower,
            p.y,
            p.upper,
            ink.filled().stroke_width(LINE_WIDTH),
            10,
        )])?;
    }
    frame(&root, chart.plotting_area())?;
    root.present()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_keeps_match_bounds() -> Result<()> {
        let mut points = [Point::nelo(1.0, 5.0, -10.0, 21.0)];
        prepare_y_axis(&mut points, &Metric::Nelo(Gauntlet::Search, 0.))?;
        assert_eq!((points[0].lower, points[0].upper), (-10.0, 21.0));
        Ok(())
    }

    #[test]
    fn model_margins_combine_independent_errors_on_each_side() {
        let mut point = Point::nelo(-10.0, -2.0, -5.0, 2.0);
        point.include_training_noise(4.0);
        assert_eq!(point.lower, -7.0);
        assert_eq!(point.y, -2.0);
        assert_eq!(point.upper, -2.0 + 32_f64.sqrt());
    }
}
