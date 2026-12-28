use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::Result;

const REPORTS: &str = "experiments";
const TEMPLATE: &str = r#"kind = "improvement"

[treatment.model]
# ffn_width = 192
"#;
pub(super) const SWEEP: &str = r#"kind = "improvement"
screening = { mode = "loss", require_gain = false }

[variants.low.training.optimizer]
learning_rate = 0.0015

[variants.high.training.optimizer]
learning_rate = 0.003
"#;
const MODELS: &str = "/data/chess/chess-engine-5/models";

pub fn slug(name: &str) -> std::result::Result<String, String> {
    let clean = name
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("-")
        .to_ascii_lowercase();
    if !clean.bytes().any(|b| b.is_ascii_alphanumeric())
        || !clean
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(
            "use an experiment name with letters, digits, spaces, hyphens or underscores".into(),
        );
    }
    Ok(clean)
}

pub fn create(name: &str, sweep: bool, timed: bool) -> Result<PathBuf> {
    if !timed {
        return create_plan(name, if sweep { SWEEP } else { TEMPLATE });
    }
    let arms = if sweep {
        r#"screening = { mode = "gauntlet", pairs = 100 }

[variants.small.uci]
batch_size = 8

[variants.large.uci]
batch_size = 16"#
    } else {
        "[treatment.uci]\nbatch_size = 8"
    };
    create_plan(
        name,
        &format!(
            "kind = \"improvement\"\nclock = {{ initial_ms = 3000, increment_ms = 30 }}\n{arms}\n"
        ),
    )
}

pub fn create_plan(name: &str, template: &str) -> Result<PathBuf> {
    let date = chrono::Local::now().format("%Y.%m.%d").to_string();
    allocate(Path::new(REPORTS), Path::new(MODELS), &date, name, template)
}

fn allocate(
    reports: &Path,
    models: &Path,
    date: &str,
    name: &str,
    template: &str,
) -> Result<PathBuf> {
    let prefix = format!("{date}-");
    let mut last = 0u32;
    for root in [reports, models] {
        fs::create_dir_all(root)?;
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            if let Some(suffix) = entry.file_name().to_string_lossy().strip_prefix(&prefix)
                && let Some((number, _)) = suffix.split_once('-')
                && let Ok(number) = number.parse::<u32>()
                && entry.file_type()?.is_dir()
            {
                last = last.max(number);
            }
        }
    }
    let id = format!(
        "{prefix}{}-{name}",
        last.checked_add(1).ok_or("experiment number overflow")?
    );
    let folder = reports.join(&id);
    fs::create_dir(&folder)?;
    let plan = folder.join("experiment.toml");
    fs::write(&plan, template)?;
    Ok(plan)
}

pub fn resolve(name: &str) -> Result<PathBuf> {
    find(Path::new(REPORTS), name)
}

fn find(reports: &Path, name: &str) -> Result<PathBuf> {
    let short = if name.contains('.') {
        None
    } else {
        Some(slug(name)?)
    };
    let mut found = None;
    for entry in fs::read_dir(reports)? {
        let entry = entry?;
        let id = entry.file_name();
        let id = id.to_string_lossy();
        let matches = match &short {
            Some(slug) => id.splitn(3, '-').nth(2) == Some(slug.as_str()),
            None => id == name,
        };
        if matches
            && entry.path().join("experiment.toml").is_file()
            && found.replace(entry.path()).is_some()
        {
            return Err(format!(
                "multiple experiments named {name}, use the full dated folder name"
            )
            .into());
        }
    }
    let folder = found.ok_or_else(|| format!("no experiment plan found for {name}"))?;
    Ok(folder)
}

pub fn artifacts(folder: &Path) -> Result<PathBuf> {
    Ok(Path::new(MODELS).join(folder.file_name().ok_or("missing experiment name")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_roots_share_the_next_daily_number() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let reports = tmp.path().join("experiments");
        let models = tmp.path().join("models");
        fs::create_dir_all(reports.join("2026.12.23-30-yesterday"))?;
        fs::create_dir_all(reports.join("2026.12.24-9-test"))?;
        fs::create_dir_all(models.join("2026.12.24-10-orphan"))?;
        let name = slug("Wider FFN")?;
        let plan = allocate(&reports, &models, "2026.12.24", &name, TEMPLATE)?;
        let id = "2026.12.24-11-wider-ffn";
        let report = reports.join(id);
        assert_eq!(plan, report.join("experiment.toml"));
        let _: crate::plan::Plan = toml::from_str(&fs::read_to_string(plan)?)?;
        assert!(!models.join(id).exists());
        assert_eq!(find(&reports, "Wider FFN")?, report);
        let next = allocate(&reports, &models, "2026.12.24", &name, TEMPLATE)?;
        assert!(find(&reports, &name).is_err());
        assert_eq!(
            find(&reports, "2026.12.24-12-wider-ffn")?,
            next.parent().unwrap()
        );
        assert!(slug("../escape").is_err());
        Ok(())
    }
}
