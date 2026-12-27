//! Check direct workspace edges, including renamed, optional, and target-specific dependencies.
use std::{collections::HashSet, error::Error, process::Command};

use serde::Deserialize;

fn allowed(package: &str) -> &'static [&'static str] {
    match package {
        "experiment" => &[
            "chess-charts",
            "chess-opening-book",
            "chess-config",
            "chess-engine",
            "chess-trainer",
            "chess-network",
        ],
        "chess-config" => &["chess-config-derive"],
        "chess-charts" => &["chess-config"],
        "chess-data" => &["chess-encoding"],
        "chess-network" => &["chess-encoding", "chess-config"],
        "chess-trainer" => &[
            "chess-network",
            "chess-data",
            "chess-encoding",
            "chess-config",
        ],
        "chess-engine" => &[
            "chess-network",
            "chess-data",
            "chess-encoding",
            "chess-config",
            "chess-opening-book",
        ],
        _ => &[],
    }
}

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    manifest_path: String,
    dependencies: Vec<Dependency>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
}

pub fn check() -> Result<bool, Box<dyn Error>> {
    let output = Command::new("cargo")
        .args(["metadata", "--no-deps", "--format-version=1", "--locked"])
        .output()?;
    if !output.status.success() {
        return Err(String::from_utf8(output.stderr)?.into());
    }
    let metadata: Metadata = serde_json::from_slice(&output.stdout)?;
    let members: HashSet<_> = metadata.packages.iter().map(|p| p.name.as_str()).collect();
    let mut clean = true;
    for package in &metadata.packages {
        let permitted = allowed(&package.name);
        for dep in &package.dependencies {
            let name = dep.name.as_str();
            if members.contains(name) && !permitted.contains(&name) {
                eprintln!(
                    "{}: crate_boundary: {} cannot depend on {name}\n  = reason: keep the workspace dependency graph explicit\n  = allowed internal dependencies: {permitted:?}",
                    package.manifest_path, package.name
                );
                clean = false;
            }
        }
    }
    Ok(clean)
}
