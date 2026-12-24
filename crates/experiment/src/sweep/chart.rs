use super::{Experiment, Result, Screening, Spec, Summary};
use chess_charts::{
    Calibration, CategoricalLoss, CategoricalNelo, Gauntlet, NumericLoss, NumericNelo,
};
use std::{collections::BTreeMap, fs, path::Path};
use toml::{Table, Value};

fn flatten(prefix: &str, table: &Table, out: &mut BTreeMap<String, Value>) {
    for (key, value) in table {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        if let Value::Table(child) = value {
            flatten(&path, child, out)
        } else {
            out.insert(path, value.clone());
        }
    }
}

fn axis(spec: &Spec) -> (String, Vec<Value>) {
    let rows: Vec<_> = spec
        .variants
        .values()
        .map(|v| {
            let mut fields = spec.treatment.clone().unwrap_or_default();
            super::overlay(&mut fields, v);
            let mut row = BTreeMap::new();
            flatten("", &fields, &mut row);
            row
        })
        .collect();
    let mut varied = rows[0]
        .keys()
        .filter(|k| rows.iter().any(|r| r.get(*k) != rows[0].get(*k)));
    if let Some(key) = varied.next()
        && varied.next().is_none()
        && rows.iter().all(|r| r.keys().eq(rows[0].keys()))
    {
        return (key.clone(), rows.iter().map(|r| r[key].clone()).collect());
    }
    (
        "Variant".into(),
        spec.variants.keys().cloned().map(Value::String).collect(),
    )
}

pub(super) fn render(
    folder: &Path,
    spec: &Spec,
    summary: &Summary,
    plan: &Experiment,
) -> Result<()> {
    let (label, values) = axis(spec);
    let values: Vec<_> = values
        .into_iter()
        .zip(summary.variants.values())
        .filter_map(|(v, arm)| arm.failure.is_none().then_some(v))
        .collect();
    let path = folder.join("sweep.svg");
    if values.is_empty() {
        if path.try_exists()? {
            fs::remove_file(path)?;
        }
        return Ok(());
    }
    let numeric = values
        .iter()
        .map(|v| v.as_float().or_else(|| v.as_integer().map(|x| x as f64)))
        .collect::<Option<Vec<_>>>();
    let labels = values.iter().map(|v| {
        v.as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| v.to_string())
    });
    let c = Calibration {
        loss_stddev: plan.eval.loss_stddev,
        training_nelo_stddev: plan.eval.training_nelo_stddev,
    };
    let tmp = folder.join("sweep.tmp");
    let arms = summary
        .variants
        .values()
        .filter(|arm| arm.failure.is_none());
    match spec.screening {
        Screening::Loss { .. } => {
            let losses = arms.map(|arm| arm.treatment.as_ref().unwrap().test_loss);
            if let Some(xs) = numeric {
                let points: Vec<_> = xs
                    .into_iter()
                    .zip(losses)
                    .map(|(x, loss)| NumericLoss { x, loss })
                    .collect();
                c.loss_numeric(&tmp, &label, &points)?;
            } else {
                let points: Vec<_> = labels
                    .zip(losses)
                    .map(|(label, loss)| CategoricalLoss { label, loss })
                    .collect();
                c.loss_categorical(&tmp, &label, &points)?;
            }
        }
        Screening::Gauntlet { .. } => {
            let mode = if plan.effects.training {
                Gauntlet::Model
            } else {
                Gauntlet::Search
            };
            let scores = arms
                .map(|arm| {
                    let m = arm.comparison.as_ref()?;
                    Some((m.nelo?, m.ci95?))
                })
                .collect::<Option<Vec<_>>>();
            let Some(scores) = scores else {
                if path.try_exists()? {
                    fs::remove_file(path)?;
                }
                eprintln!("Cannot chart a match without a finite nElo interval");
                return Ok(());
            };
            if let Some(xs) = numeric {
                let points: Vec<_> = xs
                    .into_iter()
                    .zip(scores)
                    .map(|(x, (nelo, [lower, upper]))| NumericNelo {
                        x,
                        nelo,
                        lower,
                        upper,
                    })
                    .collect();
                c.nelo_numeric(&tmp, &label, mode, &points)?;
            } else {
                let points: Vec<_> = labels
                    .zip(scores)
                    .map(|(label, (nelo, [lower, upper]))| CategoricalNelo {
                        label,
                        nelo,
                        lower,
                        upper,
                    })
                    .collect();
                c.nelo_categorical(&tmp, &label, mode, &points)?;
            }
        }
    }
    fs::rename(tmp, path)?;
    Ok(())
}
