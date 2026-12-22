//! `#[biformis::module]`: keeps the module as it is for the processor and adds, for every `#[kernel]` function in it,
//! a module of the same name with the kernel's WGSL (checked by naga here, while the crate builds) and `run`.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{FnArg, Item, ItemMod, Pat, Type};

mod wgsl;

#[proc_macro_attribute]
pub fn module(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut m = syn::parse_macro_input!(item as ItemMod);
    match expand(&mut m) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn expand(m: &mut ItemMod) -> syn::Result<proc_macro2::TokenStream> {
    let Some((_, items)) = &mut m.content else {
        return Err(syn::Error::new_spanned(&m.ident, "#[biformis::module] needs a module with a body: mod name { ... }"));
    };
    let mut kernels = vec![];
    for it in items.iter_mut() {
        if let Item::Fn(f) = it {
            let before = f.attrs.len();
            f.attrs.retain(|a| !a.path().is_ident("kernel"));
            if f.attrs.len() != before {
                kernels.push(f.clone());
            }
        }
    }
    if kernels.is_empty() {
        return Err(syn::Error::new_spanned(&m.ident, "no #[kernel] function in this module"));
    }
    let module = wgsl::Module::read(items)?;
    let mut extra = vec![];
    for k in &kernels {
        let name = &k.sig.ident;
        let (source, spans) = module.kernel(k)?;
        if let Err(e) = wgsl::check(&source) {
            let numbered: String = source.lines().enumerate().map(|(n, l)| format!("{:4} | {l}\n", n + 1)).collect();
            // at the Rust the wrong line was made from, if it was made from any (else at the kernel's name)
            let at = e.line.and_then(|l| spans.get(l - 1).copied().flatten());
            let wgsl_line = e.line.map(|l| format!(" (line {l} of its WGSL)")).unwrap_or_default();
            let mut err = syn::Error::new(
                at.unwrap_or(name.span()),
                format!("biformis: the graphics card does not take this{wgsl_line}: {}", e.short),
            );
            err.combine(syn::Error::new(
                name.span(),
                format!("biformis: the graphics-card form of `{name}` does not compile:\n{}\n--- the WGSL made from it ---\n{numbered}", e.full),
            ));
            return Err(err);
        }
        // the arguments of `run`: the kernel's own, without the index
        let mut ins = vec![];
        let mut scalars = vec![];
        let mut all = vec![];
        let mut decl = vec![];
        for arg in k.sig.inputs.iter().skip(1) {
            let FnArg::Typed(t) = arg else { unreachable!() };
            let Pat::Ident(p) = &*t.pat else { unreachable!() };
            let id = format_ident!("{}", p.ident);
            let ty = &t.ty;
            all.push(quote!(#id));
            decl.push(quote!(#id: #ty));
            if matches!(&**ty, Type::Reference(_)) {
                ins.push(quote!(::biformis::bytes(#id)));
            } else {
                scalars.push(quote!(__p.push(#id);));
            }
        }
        let ret = match &k.sig.output {
            syn::ReturnType::Type(_, t) => quote!(#t),
            syn::ReturnType::Default => unreachable!(),
        };
        let n_ins = ins.len();
        let label = name.to_string();
        let doc = format!("The kernel `{name}` on a processor or a graphics card: `run(&device, n, ...)` gives its result for every index below `n`.");
        extra.push(syn::parse_quote! {
            #[doc = #doc]
            #[allow(dead_code, clippy::too_many_arguments)]
            pub mod #name {
                // (the kernel's argument and result types are the module's)
                #[allow(unused_imports)]
                use super::*;
                /// The WGSL `#[biformis::module]` made from the kernel (naga checked it while the crate was built).
                pub const KERNEL: ::biformis::Kernel = ::biformis::Kernel { name: #label, wgsl: #source, inputs: #n_ins };
                pub fn run(device: &::biformis::Device, n: u32, #(#decl),*) -> ::std::vec::Vec<#ret> {
                    let mut __p = ::biformis::Params::default();
                    #(#scalars)*
                    device.map(&KERNEL, n, |i| super::#name(i, #(#all),*), &[#(#ins),*], &__p)
                }
            }
        });
    }
    items.extend(extra);
    Ok(quote!(#m))
}
