use std::{collections::HashSet, error::Error, fs, path::Path, process::ExitCode};

use syn::{Attribute, Fields, Item, Meta, Token, Type, punctuated::Punctuated, spanned::Spanned};

mod dependencies;
mod text;

#[derive(Default)]
struct ConfigLints {
    violations: Vec<(usize, usize, String)>,
}

fn is_config_path(path: &syn::Path, name: &str) -> bool {
    path.is_ident(name)
        || (path.segments.len() == 2
            && path.segments[0].ident == "chess_config"
            && path.segments[1].ident == name)
}

fn is_default(path: &syn::Path) -> bool {
    path.is_ident("Default")
        || (path.segments.len() == 3
            && (path.segments[0].ident == "std" || path.segments[0].ident == "core")
            && path.segments[1].ident == "default"
            && path.segments[2].ident == "Default")
}

fn derives(attrs: &[Attribute]) -> impl Iterator<Item = syn::Path> {
    attrs
        .iter()
        .filter(|a| a.path().is_ident("derive"))
        .flat_map(|attr| {
            attr.parse_args_with(Punctuated::<syn::Path, Token![,]>::parse_terminated)
                .expect("Clippy validates derives before this lint runs")
        })
}

fn annotated(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .any(|attr| is_config_path(attr.path(), "toml_config"))
        || derives(attrs).any(|path| is_config_path(&path, "TomlConfig"))
}

impl ConfigLints {
    fn report(&mut self, at: impl Spanned, message: String) {
        let location = at.span().start();
        self.violations
            .push((location.line, location.column + 1, message));
    }

    fn check_items(&mut self, items: &[Item]) {
        let mut configs = HashSet::new();
        for item in items {
            match item {
                Item::Struct(s) if annotated(&s.attrs) => {
                    configs.insert(&s.ident);
                }
                Item::Enum(e) if annotated(&e.attrs) => {
                    configs.insert(&e.ident);
                }
                Item::Impl(i) => {
                    let Some((_, path, _)) = &i.trait_ else {
                        continue;
                    };
                    if !is_config_path(path, "TomlConfig") {
                        continue;
                    }
                    if let Type::Path(ty) = i.self_ty.as_ref()
                        && let Some(name) = ty.path.get_ident()
                        && items.iter().any(|item| match item {
                            Item::Struct(s) => s.ident == *name,
                            Item::Enum(e) => e.ident == *name,
                            _ => false,
                        })
                    {
                        configs.insert(name);
                    } else {
                        self.report(
                            path,
                            "toml_config_impl: put the TomlConfig implementation next to its type"
                                .into(),
                        );
                    }
                }
                _ => {}
            }
        }
        for item in items {
            match item {
                Item::Struct(s) if configs.contains(&s.ident) => {
                    self.check_type(&s.ident, &s.attrs);
                    self.check_fields(&s.ident.to_string(), &s.fields);
                }
                Item::Enum(e) if configs.contains(&e.ident) => {
                    self.check_type(&e.ident, &e.attrs);
                    for variant in &e.variants {
                        let name = format!("{}::{}", e.ident, variant.ident);
                        self.check_serde(&name, &variant.attrs);
                        self.check_fields(&name, &variant.fields);
                    }
                }
                Item::Impl(i) => {
                    if let Some((_, path, _)) = &i.trait_
                        && is_default(path)
                        && let Type::Path(ty) = i.self_ty.as_ref()
                        && let Some(segment) = ty.path.segments.last()
                        && configs.contains(&segment.ident)
                    {
                        self.reject_default(&segment.ident, path);
                    }
                }
                Item::Mod(m) => {
                    if let Some((_, items)) = &m.content {
                        self.check_items(items);
                    }
                }
                _ => {}
            }
        }
    }

    fn check_type(&mut self, name: &syn::Ident, attrs: &[Attribute]) {
        self.check_serde(&name.to_string(), attrs);
        for path in derives(attrs).filter(is_default) {
            self.reject_default(name, &path);
        }
    }

    fn reject_default(&mut self, name: &syn::Ident, path: &syn::Path) {
        self.report(path, format!("toml_default: {name} must not implement Default\n  = reason: the checked-in TOML defines the defaults\n  = help: load the file and override the fields you need"));
    }

    fn check_serde(&mut self, name: &str, attrs: &[Attribute]) {
        for attr in attrs.iter().filter(|a| a.path().is_ident("serde")) {
            let options = attr
                .parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
                .expect("Clippy validates Serde attributes before this lint runs");
            for option in options {
                let path = option.path();
                if path.is_ident("default") {
                    self.report(path, format!("serde_default: {name} must not declare a Serde default\n  = reason: the checked-in TOML defines the defaults\n  = help: specify the value explicitly in TOML"));
                } else if path.is_ident("alias") {
                    self.report(path, format!("serde_alias: {name} must not declare a Serde alias\n  = reason: configs only support the current schema\n  = help: update the TOML to use the current name"));
                }
            }
        }
    }

    fn check_fields(&mut self, owner: &str, fields: &Fields) {
        for (index, field) in fields.iter().enumerate() {
            let field_name = field
                .ident
                .as_ref()
                .map_or_else(|| index.to_string(), ToString::to_string);
            let name = format!("{owner}.{field_name}");
            if is_option_type(&field.ty) {
                self.report(&field.ty,format!("toml_optional_field: {name} must not use Option\n  = reason: a tagged enum makes the available modes and settings explicit\n  = help: use a tagged enum and select a variant in the checked-in TOML"));
            }
            self.check_serde(&name, &field.attrs);
        }
    }
}

fn is_option_type(ty: &Type) -> bool {
    match ty {
        Type::Path(ty) if ty.qself.is_none() => {
            let segments = &ty.path.segments;
            segments.last().is_some_and(|last| last.ident == "Option")
                && (segments.len() == 1
                    || (segments.len() == 3
                        && (segments[0].ident == "std" || segments[0].ident == "core")
                        && segments[1].ident == "option"))
        }
        Type::Paren(ty) => is_option_type(&ty.elem),
        Type::Group(ty) => is_option_type(&ty.elem),
        _ => false,
    }
}

fn check_tree(directory: &Path) -> Result<bool, Box<dyn Error>> {
    let mut paths = fs::read_dir(directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort_unstable();

    let mut clean = true;
    for path in paths {
        if path.is_dir() {
            clean &= check_tree(&path)?;
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            let source = fs::read_to_string(&path)?;
            let file =
                syn::parse_file(&source).map_err(|error| format!("{}: {error}", path.display()))?;
            let mut lint = ConfigLints::default();
            lint.check_items(&file.items);
            for (line, column, message) in lint.violations {
                eprintln!("{}:{line}:{column}: {message}", path.display());
                clean = false;
            }
        }
    }
    Ok(clean)
}

fn main() -> ExitCode {
    let result = (|| {
        let dependencies_clean = dependencies::check()?;
        let rust_clean = check_tree(Path::new("crates"))?;
        let text_clean = text::check_repository()?;
        Ok::<_, Box<dyn Error>>(dependencies_clean && rust_clean && text_clean)
    })();
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_defaults_only_on_toml_config_structs() {
        let file = syn::parse_file(
            r#"
            #[derive(serde::Deserialize)]
            struct Output { #[serde(default)] x: u32 }

            mod nested {
                #[chess_config::toml_config]
                #[serde(default)]
                struct Settings {
                    #[serde(rename = "x", default)]
                    named: u32,
                    optional: Option<u32>,
                }

                #[derive(Deserialize)]
                struct Tuple(#[serde(default = "fallback")] u32);
                impl TomlConfig for Tuple {}
            }
        "#,
        )
        .unwrap();
        let mut lint = ConfigLints::default();
        lint.check_items(&file.items);
        let hits: Vec<_> = lint
            .violations
            .iter()
            .map(|(line, column, message)| (*line, *column, message.lines().next().unwrap()))
            .collect();
        assert_eq!(
            hits,
            [
                (
                    7,
                    25,
                    "serde_default: Settings must not declare a Serde default"
                ),
                (
                    9,
                    43,
                    "serde_default: Settings.named must not declare a Serde default"
                ),
                (
                    11,
                    31,
                    "toml_optional_field: Settings.optional must not use Option"
                ),
                (
                    15,
                    38,
                    "serde_default: Tuple.0 must not declare a Serde default"
                ),
            ]
        );
    }

    #[test]
    fn checks_config_enums_and_both_forms_of_default() {
        let file = syn::parse_file(
            r#"
            #[toml_config]
            #[derive(Default)]
            enum Mode {
                #[serde(alias = "old")]
                Enabled { #[serde(default)] count: Option<u8> },
                Tuple(#[serde(alias = "old")] u8),
            }
            impl std::default::Default for Settings {}
            #[derive(TomlConfig)]
            struct Settings { #[serde(alias = "old")] x: u32 }
            #[derive(Default)]
            struct Runtime;
        "#,
        )
        .unwrap();
        let mut lint = ConfigLints::default();
        lint.check_items(&file.items);
        let hits: Vec<_> = lint
            .violations
            .iter()
            .map(|(_, _, msg)| msg.split_whitespace().take(2).collect::<Vec<_>>().join(" "))
            .collect();
        assert_eq!(
            hits,
            [
                "toml_default: Mode",
                "serde_alias: Mode::Enabled",
                "toml_optional_field: Mode::Enabled.count",
                "serde_default: Mode::Enabled.count",
                "serde_alias: Mode::Tuple.0",
                "toml_default: Settings",
                "serde_alias: Settings.x"
            ]
        );
    }

    #[test]
    fn detects_option_fields_only_on_toml_config_structs() {
        let file = syn::parse_file(
            r#"
            struct Runtime { optional: Option<u32> }

            #[derive(Deserialize, chess_config::TomlConfig)]
            struct Settings {
                std_option: std::option::Option<u32>,
                core_option: ::core::option::Option<u32>,
                collection: Vec<Option<u32>>,
                custom: other::Option<u32>,
            }

            struct Tuple(Option<u32>);
            impl TomlConfig for Tuple {}
            "#,
        )
        .unwrap();
        let mut lint = ConfigLints::default();
        lint.check_items(&file.items);
        let hits: Vec<_> = lint
            .violations
            .iter()
            .map(|(_, _, message)| message.lines().next().unwrap())
            .collect();
        assert_eq!(
            hits,
            [
                "toml_optional_field: Settings.std_option must not use Option",
                "toml_optional_field: Settings.core_option must not use Option",
                "toml_optional_field: Tuple.0 must not use Option",
            ]
        );
    }
}
