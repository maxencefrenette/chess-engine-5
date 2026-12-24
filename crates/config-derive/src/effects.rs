use proc_macro2::TokenStream;
use quote::quote;
use syn::{Attribute, DeriveInput, Error, Ident, Result, Token, punctuated::Punctuated};

fn required<'a>(attrs: &'a [Attribute], label: &str, name: &Ident) -> Result<&'a Attribute> {
    let mut found = attrs.iter().filter(|a| a.path().is_ident(label));
    let attr = found
        .next()
        .ok_or_else(|| Error::new_spanned(name, format!("missing #[{label}(...)]")))?;
    if let Some(extra) = found.next() {
        return Err(Error::new_spanned(extra, "duplicate annotation"));
    }
    Ok(attr)
}

pub fn expand(item: &DeriveInput) -> Result<TokenStream> {
    let name = &item.ident;
    let scope: Ident = required(&item.attrs, "scope", name)?.parse_args()?;
    let (training, inference) = match scope.to_string().as_str() {
        "training" => (true, false),
        "model" => (true, true),
        "inference" => (false, true),
        _ => {
            return Err(Error::new_spanned(
                scope,
                "expected training, model or inference",
            ));
        }
    };
    let syn::Data::Struct(data) = &item.data else {
        return Err(Error::new_spanned(name, "Compare requires a struct"));
    };
    let mut checks = Vec::new();
    for field in &data.fields {
        let key = field
            .ident
            .as_ref()
            .ok_or_else(|| Error::new_spanned(field, "expected named field"))?;
        let attr = required(&field.attrs, "effects", key)?;
        let flags = attr.parse_args_with(Punctuated::<Ident, Token![,]>::parse_terminated)?;
        if training && !inference && flags.len() == 1 && flags[0] == "evaluation_only" {
            continue;
        }
        if flags.len() == 1 && flags[0] == "nested" {
            let ty = &field.ty;
            checks.push(quote! {
                const {
                    assert!(!#training || <#ty as ::chess_config::Compare>::TRAINING, "inference-only config in training scope");
                    assert!(!#inference || <#ty as ::chess_config::Compare>::INFERENCE, "training-only config in inference scope");
                }
                changes.include(::chess_config::Compare::effects(&self.#key, &other.#key));
            });
            continue;
        }
        if flags.is_empty() {
            return Err(Error::new_spanned(attr, "specify effects or none"));
        }
        let mut changes_loss = false;
        let (mut training_speed, mut inference_speed) = (false, false);
        for flag in &flags {
            match flag.to_string().as_str() {
                "none" if flags.len() == 1 => (),
                "changes_loss" if training && !changes_loss => changes_loss = true,
                "training_speed" if training && !training_speed => training_speed = true,
                "inference_speed" if inference && !inference_speed => inference_speed = true,
                _ => {
                    return Err(Error::new_spanned(
                        flag,
                        format!("invalid or duplicate effect in {scope} scope"),
                    ));
                }
            }
        }
        checks.push(quote! {
            if self.#key != other.#key {
                changes.include(::chess_config::Effects {
                    training: #training, inference: #inference,
                    changes_loss: #changes_loss,
                    training_speed: #training_speed, inference_speed: #inference_speed,
                });
            }
        });
    }
    Ok(quote! {
        impl ::chess_config::Compare for #name {
            const TRAINING: bool = #training;
            const INFERENCE: bool = #inference;

            fn effects(&self, other: &Self) -> ::chess_config::Effects {
                let mut changes = ::chess_config::Effects::default();
                #(#checks)*
                changes
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_incomplete_or_impossible_declarations() {
        for source in [
            "#[scope(model)] struct M { width: usize }",
            "#[scope(training)] struct T { #[effects(inference_speed)] rate: f64 }",
            "#[scope(inference)] struct I { #[effects(training_speed)] precision: u8 }",
            "#[scope(model)] struct M { #[effects(typo)] width: usize }",
            "#[scope(model)] struct M { #[effects(none, training_speed)] width: usize }",
        ] {
            assert!(
                expand(&syn::parse_str(source).unwrap()).is_err(),
                "{source}"
            );
        }
    }
}
