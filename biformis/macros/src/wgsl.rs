//! The translation of a kernel's Rust to WGSL.
//!
//! Mostly a matter of spelling: WGSL has the same operators, `if`, `while`, `loop`, `for`, structs and functions.
//! What differs and is handled here: `let mut` is `var`; a name declared again (Rust's shadowing) gets a new name;
//! `as T` is `T(..)`; methods are WGSL's built-in functions; slices are the kernel's buffers (module-scope variables,
//! so a helper that takes one must be passed it under the kernel's own name); `usize` is `u32`; `V3` is `vec3<f32>`;
//! a tail expression is a `return`. Types are followed only as far as WGSL needs them spelled out (the type of a `for`
//! counter, `!` on a number, a zeroed array); everything else WGSL infers itself, and naga checks the result.

use std::collections::{HashMap, HashSet};
use syn::spanned::Spanned;
use syn::*;

type R<T> = syn::Result<T>;

fn bad<T>(at: impl Spanned, what: impl std::fmt::Display) -> R<T> {
    Err(Error::new(at.span(), what))
}

/// WGSL keywords, reserved words and built-in functions a Rust name must not be spelled as.
const RESERVED: &[&str] = &[
    "alias", "array", "atomic", "bitcast", "bool", "break", "case", "const", "const_assert", "continue", "continuing", "default", "diagnostic", "discard",
    "else", "enable", "f16", "f32", "false", "fn", "for", "function", "i32", "if", "let", "loop", "mat2x2", "mat3x3", "mat4x4", "override", "private", "ptr",
    "requires", "return", "sampler", "storage", "struct", "switch", "true", "u32", "uniform", "var", "vec2", "vec3", "vec4", "while", "workgroup",
    "NULL", "Self", "abstract", "active", "alignas", "alignof", "as", "asm", "asm_fragment", "async", "attribute", "auto", "await", "become", "binding_array",
    "cast", "catch", "class", "co_await", "co_return", "co_yield", "coherent", "column_major", "common", "compile", "compile_fragment", "concept", "const_cast",
    "consteval", "constexpr", "constinit", "crate", "debugger", "decltype", "delete", "demote", "demote_to_helper", "do", "dynamic_cast", "enum", "explicit",
    "export", "extends", "extern", "external", "fallthrough", "filter", "final", "finally", "friend", "from", "fxgroup", "get", "goto", "groupshared",
    "highp", "impl", "implements", "import", "inline", "instanceof", "interface", "layout", "lowp", "macro", "macro_rules", "match", "mediump", "meta",
    "mod", "module", "move", "mut", "mutable", "namespace", "new", "nil", "noexcept", "noinline", "nointerpolation", "non_coherent", "noncoherent",
    "noperspective", "null", "nullptr", "of", "operator", "package", "packoffset", "partition", "pass", "patch", "pixelfragment", "precise", "precision",
    "premerge", "priv", "protected", "pub", "public", "readonly", "ref", "regardless", "register", "reinterpret_cast", "require", "resource", "restrict",
    "self", "set", "shared", "sizeof", "smooth", "snorm", "static", "static_assert", "static_cast", "std", "subroutine", "super", "target", "template",
    "this", "thread_local", "throw", "trait", "try", "type", "typedef", "typeid", "typename", "typeof", "union", "unless", "unorm", "unsafe", "unsized",
    "use", "using", "varying", "virtual", "volatile", "wgsl", "where", "with", "writeonly", "yield", "sample", "in", "out", "handle", "texture",
    // built-in functions (a declaration of the same name would hide them)
    "abs", "acos", "acosh", "all", "any", "arrayLength", "asin", "asinh", "atan", "atan2", "atanh", "ceil", "clamp", "cos", "cosh", "countLeadingZeros",
    "countOneBits", "countTrailingZeros", "cross", "degrees", "determinant", "distance", "dot", "exp", "exp2", "extractBits", "faceForward", "firstLeadingBit",
    "firstTrailingBit", "floor", "fma", "fract", "frexp", "insertBits", "inverseSqrt", "ldexp", "length", "log", "log2", "max", "min", "mix", "modf",
    "normalize", "pow", "quantizeToF16", "radians", "reflect", "refract", "reverseBits", "round", "saturate", "select", "sign", "sin", "sinh", "smoothstep",
    "sqrt", "step", "tan", "tanh", "transpose", "trunc", "pack4x8unorm", "unpack4x8unorm",
];

fn esc(name: &str) -> String {
    if RESERVED.contains(&name) || name.starts_with("__") || name.starts_with("biformis_") {
        format!("{}_", name.trim_start_matches('_'))
    } else {
        name.to_string()
    }
}

fn is_int(t: &str) -> bool {
    t == "u32" || t == "i32"
}

/// A Rust type as WGSL spells it.
fn ty(t: &Type, m: &Module) -> R<String> {
    match t {
        Type::Paren(p) => ty(&p.elem, m),
        Type::Group(g) => ty(&g.elem, m),
        Type::Reference(r) if !matches!(&*r.elem, Type::Slice(_)) => ty(&r.elem, m),
        Type::Array(a) => Ok(format!("array<{}, {}>", ty(&a.elem, m)?, Fx::new(m).count(&a.len)?)),
        Type::Path(p) if p.qself.is_none() && p.path.segments.last().is_some_and(|s| s.ident == "Option") => {
            let PathArguments::AngleBracketed(a) = &p.path.segments.last().unwrap().arguments else { return bad(t, "biformis: `Option<T>` needs its `T`") };
            let Some(GenericArgument::Type(inner)) = a.args.first() else { return bad(t, "biformis: `Option<T>` needs its `T`") };
            Ok(m.option(ty(inner, m)?))
        }
        Type::Path(p) if p.qself.is_none() => {
            let last = p.path.segments.last().unwrap().ident.to_string();
            Ok(match last.as_str() {
                "f32" | "u32" | "i32" | "bool" => last,
                "usize" => "u32".into(),
                "isize" => "i32".into(),
                "V2" => "vec2<f32>".into(),
                "V3" => "vec3<f32>".into(),
                "V4" => "vec4<f32>".into(),
                s if m.structs.iter().any(|st| st.name == s) => esc(s),
                // (an enum without fields is its number)
                s if m.enums.iter().any(|e| e.name == s) => "u32".into(),
                _ => return bad(t, format!("biformis: the type `{last}` has no graphics-card form (f32, u32, i32, bool, usize, V2/V3/V4, arrays, this module's structs and plain enums do)")),
            })
        }
        _ => bad(t, "biformis: this type has no graphics-card form"),
    }
}

/// The element type of a slice argument (`&[f32]`), if it is one.
fn slice_elem(t: &Type) -> Option<&Type> {
    match t {
        Type::Reference(r) => match &*r.elem {
            Type::Slice(s) => Some(&s.elem),
            _ => None,
        },
        _ => None,
    }
}

struct Struct {
    name: String,
    fields: Vec<(String, Type)>,
    /// `#[repr(C)]`: laid out as written, so it can go into a buffer
    repr_c: bool,
}

/// An enum whose variants carry nothing: on the card each variant is a `u32` constant `Enum_Variant`.
struct Enum {
    name: String,
    variants: Vec<(String, u64)>,
}

/// A kernel's slice: its element type in a function, and the Rust type when the buffer holds it in another form.
#[derive(Clone)]
struct Binding {
    elem: String,
    wired: Option<Type>,
}

pub struct Module {
    structs: Vec<Struct>,
    enums: Vec<Enum>,
    consts: Vec<ItemConst>,
    /// the functions, and the methods of the module's types as `Type_method` (with `Self` spelled out)
    fns: HashMap<String, ItemFn>,
    /// (type, method) -> the key of the method in `fns`
    methods: HashMap<(String, String), String>,
    /// the key of a method in `fns` -> its type
    owners: HashMap<String, String>,
    /// the `Option<T>`s used: the WGSL struct's name -> T
    options: std::cell::RefCell<std::collections::BTreeMap<String, String>>,
}

/// `Self` spelled as the type an `impl` is for.
struct SelfIs(Ident);
impl syn::visit_mut::VisitMut for SelfIs {
    fn visit_ident_mut(&mut self, i: &mut Ident) {
        if i == "Self" {
            *i = Ident::new(&self.0.to_string(), i.span());
        }
    }
}

impl Module {
    pub fn read(items: &[Item]) -> R<Module> {
        let mut m = Module { structs: vec![], enums: vec![], consts: vec![], fns: HashMap::new(), methods: HashMap::new(), owners: HashMap::new(), options: Default::default() };
        for it in items {
            match it {
                Item::Struct(s) => {
                    if !s.generics.params.is_empty() {
                        return bad(&s.generics, "biformis: a kernel's struct can not be generic");
                    }
                    let Fields::Named(f) = &s.fields else { return bad(&s.fields, "biformis: a kernel's struct needs named fields") };
                    let fields = f.named.iter().map(|f| (f.ident.as_ref().unwrap().to_string(), f.ty.clone())).collect();
                    let repr_c = s.attrs.iter().any(|a| {
                        let mut c = false;
                        if a.path().is_ident("repr") {
                            let _ = a.parse_nested_meta(|m| {
                                c |= m.path.is_ident("C");
                                Ok(())
                            });
                        }
                        c
                    });
                    m.structs.push(Struct { name: s.ident.to_string(), fields, repr_c });
                }
                Item::Enum(e) => {
                    if !e.generics.params.is_empty() {
                        return bad(&e.generics, "biformis: a kernel's enum can not be generic");
                    }
                    let mut variants = vec![];
                    let mut next = 0u64;
                    for v in &e.variants {
                        if !matches!(v.fields, Fields::Unit) {
                            return bad(v, "biformis: on the graphics card an enum is a number: its variants can not carry fields");
                        }
                        if let Some((_, d)) = &v.discriminant {
                            let Expr::Lit(ExprLit { lit: Lit::Int(i), .. }) = d else { return bad(d, "biformis: a variant's number is a plain number") };
                            next = i.base10_parse()?;
                        }
                        variants.push((v.ident.to_string(), next));
                        next += 1;
                    }
                    m.enums.push(Enum { name: e.ident.to_string(), variants });
                }
                Item::Const(c) => m.consts.push(c.clone()),
                Item::Fn(f) => {
                    m.fns.insert(f.sig.ident.to_string(), f.clone());
                }
                _ => {}
            }
        }
        // the methods (an `impl` of a trait is for the processor only: Default, PartialEq...)
        for it in items {
            let Item::Impl(im) = it else { continue };
            if im.trait_.is_some() {
                continue;
            }
            if !im.generics.params.is_empty() {
                return bad(&im.generics, "biformis: a kernel's `impl` can not be generic");
            }
            let Type::Path(tp) = &*im.self_ty else { return bad(&im.self_ty, "biformis: an `impl` of one of the module's structs or enums") };
            let Some(owner) = tp.path.get_ident().cloned() else { return bad(&im.self_ty, "biformis: an `impl` of one of the module's structs or enums") };
            let on = owner.to_string();
            if !m.structs.iter().any(|s| s.name == on) && !m.enums.iter().any(|e| e.name == on) {
                continue;
            }
            for ii in &im.items {
                let ImplItem::Fn(f) = ii else { continue };
                let mut f = ItemFn { attrs: f.attrs.clone(), vis: f.vis.clone(), sig: f.sig.clone(), block: Box::new(f.block.clone()) };
                syn::visit_mut::VisitMut::visit_item_fn_mut(&mut SelfIs(owner.clone()), &mut f);
                let key = format!("{on}_{}", f.sig.ident);
                if m.fns.contains_key(&key) {
                    return bad(&f.sig.ident, format!("biformis: `{on}::{}` is the function `{key}` on the graphics card, and the module already has one", f.sig.ident));
                }
                m.methods.insert((on.clone(), f.sig.ident.to_string()), key.clone());
                m.owners.insert(key.clone(), on.clone());
                f.sig.ident = Ident::new(&key, f.sig.ident.span());
                m.fns.insert(key, f);
            }
        }
        for e in &m.enums {
            for (v, _) in &e.variants {
                let c = format!("{}_{v}", e.name);
                if m.consts.iter().any(|k| k.ident == c) || m.fns.contains_key(&c) || m.structs.iter().any(|s| s.name == c) {
                    return Err(Error::new(proc_macro2::Span::call_site(), format!("biformis: `{}::{v}` is the constant `{c}` on the graphics card, and the module already has a `{c}`", e.name)));
                }
            }
        }
        Ok(m)
    }

    /// The WGSL struct that stands for `Option<t>`: whether there is a value, and the value (zero when there is none).
    fn option(&self, t: String) -> String {
        let mangled: String = t.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let name = format!("Biformis_Option_{}", mangled.split('_').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("_"));
        self.options.borrow_mut().insert(name.clone(), t);
        name
    }

    /// The `T` of an `Option<T>`'s struct.
    fn option_of(&self, name: &str) -> Option<String> {
        self.options.borrow().get(name).cloned()
    }

    /// The variant `name` of an enum (`Enum::name`, or `name` alone where only one enum has it): its WGSL constant.
    fn variant(&self, en: Option<&str>, name: &str) -> Option<String> {
        self.enums
            .iter()
            .filter(|e| en.is_none_or(|n| e.name == n))
            .find(|e| e.variants.iter().any(|v| v.0 == name))
            .map(|e| format!("{}_{name}", e.name))
    }

    /// A number the macro can see: a literal or a constant of the module given as one.
    fn number(&self, e: &Expr) -> Option<usize> {
        match e {
            Expr::Lit(ExprLit { lit: Lit::Int(i), .. }) => i.base10_parse().ok(),
            Expr::Path(p) => self.consts.iter().find(|c| p.path.is_ident(&c.ident)).and_then(|c| self.number(&c.expr)),
            Expr::Paren(p) => self.number(&p.expr),
            _ => None,
        }
    }

    /// How a value of type `t` lies in a buffer: the WGSL type there, and whether that differs from its type in a function
    /// (a vector is a plain array of floats there, so that it lies as Rust's `#[repr(C)]` lays it). `need` gathers the
    /// structs that need a buffer form of their own.
    fn wire(&self, t: &Type, need: &mut Vec<String>) -> R<(String, bool)> {
        let fn_ty = ty(t, self)?;
        match t {
            Type::Paren(p) => return self.wire(&p.elem, need),
            Type::Group(g) => return self.wire(&g.elem, need),
            Type::Array(a) => {
                let (w, d) = self.wire(&a.elem, need)?;
                let n = Fx::new(self).count(&a.len)?;
                if d && self.number(&a.len).is_none_or(|n| n > 64) {
                    return bad(t, "biformis: an array of vectors or structs in a buffer needs a length of at most 64 the macro can see");
                }
                return Ok((format!("array<{w}, {n}>"), d));
            }
            _ => {}
        }
        Ok(match fn_ty.as_str() {
            "f32" | "u32" | "i32" => (fn_ty, false),
            "bool" => return bad(t, "biformis: a bool has no fixed form in a buffer; use u32"),
            o if o.starts_with("Biformis_Option_") => return bad(t, "biformis: an Option has no fixed form in a buffer (it holds a bool); use a number that says none"),
            "vec2<f32>" => ("array<f32, 2>".into(), true),
            "vec3<f32>" => ("array<f32, 3>".into(), true),
            "vec4<f32>" => ("array<f32, 4>".into(), true),
            _ => {
                let Type::Path(p) = t else { return bad(t, "biformis: this type has no form in a buffer") };
                let last = p.path.segments.last().unwrap().ident.to_string();
                if self.enums.iter().any(|e| e.name == last) {
                    return bad(t, "biformis: an enum has no fixed form in a buffer; use u32");
                }
                let Some(st) = self.structs.iter().find(|s| s.name == last) else { return bad(t, "biformis: this type has no form in a buffer") };
                if !st.repr_c {
                    return bad(t, format!("biformis: `{last}` goes into a buffer, so it needs #[repr(C)] (and bytemuck's Pod): then the processor lays it out as the card reads it"));
                }
                let mut differs = false;
                for (_, ft) in &st.fields {
                    differs |= self.wire(ft, need)?.1;
                }
                if differs {
                    if !need.contains(&last) {
                        need.push(last.clone());
                    }
                    (format!("Biformis_wire_{}", esc(&last)), true)
                } else {
                    (fn_ty, false)
                }
            }
        })
    }

    /// A value of type `t` read from a buffer (`e`, in the buffer's form) as a function holds it.
    fn load(&self, t: &Type, e: &str) -> R<String> {
        self.convert(t, e, true)
    }

    /// A value of type `t` (`e`) in the form a buffer holds it.
    fn store(&self, t: &Type, e: &str) -> R<String> {
        self.convert(t, e, false)
    }

    fn convert(&self, t: &Type, e: &str, load: bool) -> R<String> {
        if !self.wire(t, &mut vec![])?.1 {
            return Ok(e.to_string());
        }
        let fn_ty = ty(t, self)?;
        Ok(match t {
            Type::Paren(p) => self.convert(&p.elem, e, load)?,
            Type::Group(g) => self.convert(&g.elem, e, load)?,
            Type::Array(a) => {
                let n = self.number(&a.len).unwrap();
                let items: Vec<String> = (0..n).map(|k| self.convert(&a.elem, &format!("{e}[{k}]"), load)).collect::<R<_>>()?;
                let at = if load { fn_ty } else { self.wire(t, &mut vec![])?.0 };
                format!("{at}({})", items.join(", "))
            }
            _ => match fn_ty.as_str() {
                "vec2<f32>" | "vec3<f32>" | "vec4<f32>" => {
                    let n = fn_ty.as_bytes()[3] - b'0';
                    if load {
                        format!("{fn_ty}({})", (0..n).map(|k| format!("{e}[{k}]")).collect::<Vec<_>>().join(", "))
                    } else {
                        format!("array<f32, {n}>({})", ["x", "y", "z", "w"][..n as usize].iter().map(|c| format!("{e}.{c}")).collect::<Vec<_>>().join(", "))
                    }
                }
                st => format!("biformis_{}_{st}({e})", if load { "load" } else { "store" }),
            },
        })
    }

    /// The buffer forms of the structs in `need` (and of those inside them), with the functions between the two forms.
    fn wire_structs(&self, need: &mut Vec<String>) -> R<String> {
        let mut out = String::new();
        let mut k = 0;
        while k < need.len() {
            let name = need[k].clone();
            k += 1;
            let st = self.structs.iter().find(|s| s.name == name).unwrap();
            let w = format!("Biformis_wire_{}", esc(&name));
            let n = esc(&name);
            out += &format!("struct {w} {{\n");
            let (mut loads, mut stores) = (vec![], vec![]);
            for (f, ft) in &st.fields {
                out += &format!("    {}: {},\n", esc(f), self.wire(ft, need)?.0);
                loads.push(self.load(ft, &format!("w.{}", esc(f)))?);
                stores.push(self.store(ft, &format!("v.{}", esc(f)))?);
            }
            out += "}\n";
            out += &format!("fn biformis_load_{n}(w: {w}) -> {n} {{\n    return {n}({});\n}}\n", loads.join(", "));
            out += &format!("fn biformis_store_{n}(v: {n}) -> {w} {{\n    return {w}({});\n}}\n", stores.join(", "));
        }
        Ok(out)
    }

    fn field_ty(&self, st: &str, field: &str) -> Option<String> {
        let s = self.structs.iter().find(|s| esc(&s.name) == st)?;
        let (_, t) = s.fields.iter().find(|(n, _)| n == field)?;
        ty(t, self).ok()
    }

    /// The whole WGSL module of one kernel: its buffers, the structs and constants, the functions it reaches, the entry.
    /// The WGSL of a kernel, and for each of its lines the Rust it was made from (where there is such a line: a struct or
    /// the entry point the macro writes has none).
    pub fn kernel(&self, k: &ItemFn) -> R<(String, Vec<Option<proc_macro2::Span>>)> {
        let mut spans = vec![];
        let sig = &k.sig;
        let mut args = sig.inputs.iter();
        let first = args.next();
        let ok_first = matches!(first, Some(FnArg::Typed(t)) if matches!(&*t.pat, Pat::Ident(_)) && ty(&t.ty, self).ok().as_deref() == Some("u32"));
        if !ok_first {
            return bad(sig, "biformis: a kernel's first argument is its index: `i: u32`");
        }
        let mut need = vec![];
        let (ret_ty, ret) = match &sig.output {
            ReturnType::Type(_, t) => (&**t, self.wire(t, &mut need).map_err(|e| Error::new(t.span(), format!("{e} (a kernel's result goes into a buffer)")))?.0),
            ReturnType::Default => return bad(sig, "biformis: a kernel returns its result for the index (a number, a vector, an array or a #[repr(C)] struct)"),
        };
        let mut bindings = HashMap::new();
        let mut decls = String::new();
        let mut scalars = vec![];
        let mut slot = 2;
        for a in args {
            let FnArg::Typed(t) = a else { return bad(a, "biformis: a kernel is a free function") };
            let Pat::Ident(p) = &*t.pat else { return bad(&t.pat, "biformis: name the argument") };
            let name = p.ident.to_string();
            if let Some(e) = slice_elem(&t.ty) {
                if matches!(&*t.ty, Type::Reference(r) if r.mutability.is_some()) {
                    return bad(&t.ty, "biformis: a kernel only reads its slices; what it makes is its return value");
                }
                let elem = ty(e, self)?;
                let (wt, differs) = self.wire(e, &mut need)?;
                decls += &format!("@group(0) @binding({slot}) var<storage, read> {}: array<{wt}>;\n", esc(&name));
                bindings.insert(name, Binding { elem, wired: differs.then(|| e.clone()) });
                slot += 1;
            } else {
                let st = ty(&t.ty, self)?;
                if !matches!(st.as_str(), "u32" | "i32" | "f32") {
                    return bad(&t.ty, "biformis: a kernel takes u32, i32 or f32 by value (put the rest in a slice)");
                }
                scalars.push((esc(&name), st));
            }
        }
        if slot - 2 > 7 {
            return bad(sig, "biformis: a kernel reads at most 7 slices (every graphics card allows 8 storage buffers, and the result is one)");
        }
        let mut out = String::new();
        out += "struct Biformis_Params {\n    biformis_count: u32,\n    biformis_stride: u32,\n    biformis_base: u32,\n    biformis_pad: u32,\n";
        for (n, t) in &scalars {
            out += &format!("    {n}: {t},\n");
        }
        out += "}\n@group(0) @binding(0) var<uniform> biformis_params: Biformis_Params;\n";
        out += &format!("@group(0) @binding(1) var<storage, read_write> biformis_out: array<{ret}>;\n");
        out += &decls;
        for s in &self.structs {
            out += &format!("struct {} {{\n", esc(&s.name));
            for (n, t) in &s.fields {
                out += &format!("    {}: {},\n", esc(n), ty(t, self)?);
            }
            out += "}\n";
        }
        out += &self.wire_structs(&mut need)?;
        for e in &self.enums {
            for (v, n) in &e.variants {
                out += &format!("const {}_{v}: u32 = {n}u;\n", e.name);
            }
        }
        for c in &self.consts {
            let mut fx = Fx::new(self);
            let (v, _) = fx.expr(&c.expr)?;
            out += &format!("const {}: {} = {v};\n", esc(&c.ident.to_string()), ty(&c.ty, self)?);
        }
        // the kernel, then every function it reaches
        let mut done = HashSet::new();
        let mut todo = vec![sig.ident.to_string()];
        while let Some(f) = todo.pop() {
            if !done.insert(f.clone()) {
                continue;
            }
            let item = &self.fns[&f];
            let (text, calls, at) = Fx::new(self).function(item, self.owners.get(&f).map(String::as_str), &bindings)?;
            spans.resize(out.matches('\n').count(), None);
            spans.extend(at.into_iter().map(Some));
            out += &text;
            todo.extend(calls);
        }
        for (name, t) in self.options.borrow().iter() {
            out += &format!("struct {name} {{\n    some: bool,\n    value: {t},\n}}\n");
        }
        let pass: Vec<String> = scalars.iter().map(|(n, _)| format!(", biformis_params.{n}")).collect();
        out += &format!(
            "@compute @workgroup_size(64)\nfn biformis_main(@builtin(global_invocation_id) biformis_id: vec3<u32>) {{\n    let biformis_j = biformis_id.x + biformis_id.y * biformis_params.biformis_stride;\n    if (biformis_j >= biformis_params.biformis_count) {{\n        return;\n    }}\n    let biformis_r = {}(biformis_params.biformis_base + biformis_j{});\n    biformis_out[biformis_j] = {};\n}}\n",
            esc(&sig.ident.to_string()),
            pass.concat(),
            self.store(ret_ty, "biformis_r")?
        );
        spans.resize(out.matches('\n').count(), None);
        Ok((out, spans))
    }
}

/// What naga found wrong with a WGSL module: its message, the message in a line, and the line it points at (from 1).
pub struct Wrong {
    pub full: String,
    pub short: String,
    pub line: Option<usize>,
}

/// naga's verdict on a WGSL module.
pub fn check(src: &str) -> std::result::Result<(), Wrong> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| Wrong { full: e.emit_to_string(src), short: e.message().to_string(), line: e.location(src).map(|l| l.line_number as usize) })?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module).map_err(|e| {
        // (the innermost of the causes says the most: "expected selection argument types to match")
        let mut short = e.as_inner().to_string();
        let mut cause: Option<&dyn std::error::Error> = std::error::Error::source(e.as_inner());
        while let Some(c) = cause {
            short = c.to_string();
            cause = c.source();
        }
        // (the last span is the innermost: the expression rather than the function)
        let line = e.spans().filter_map(|(sp, _)| Some(sp.location(src).line_number)).filter(|&l| l > 0).last().map(|l| l as usize);
        Wrong { full: e.emit_to_string(src), short, line }
    })?;
    Ok(())
}

/// A local of a function on the card.
#[derive(Clone)]
struct Var {
    name: String,
    ty: Option<String>,
    /// an `&mut` argument: a pointer, read and written through as `(*name)`
    ptr: bool,
}

/// Translating one function.
struct Fx<'a> {
    m: &'a Module,
    out: String,
    depth: usize,
    /// Rust name -> the local, innermost scope last
    scopes: Vec<HashMap<String, Var>>,
    used: HashSet<String>,
    /// the kernel's buffers by their Rust names
    bindings: HashMap<String, Binding>,
    calls: Vec<String>,
    ret: Option<String>,
    /// the types of the values given to a `Tail::Assign`, innermost `let` last (the variable is typed by them)
    given: Vec<Vec<Option<String>>>,
    marks: usize,
    /// the Rust being translated now, and the Rust of each line of `out`
    at: proc_macro2::Span,
    spans: Vec<proc_macro2::Span>,
}

/// What becomes of the value at the end of a block.
enum Tail {
    /// the block is a function's body: its last expression is returned
    Return,
    /// a statement block: no value
    Not,
    /// the block gives a `let`'s or an assignment's value: it is assigned to this (a WGSL place)
    Assign(String),
}

impl<'a> Fx<'a> {
    fn new(m: &'a Module) -> Fx<'a> {
        let mut used: HashSet<String> = m.fns.keys().map(|s| esc(s)).collect();
        used.extend(m.consts.iter().map(|c| esc(&c.ident.to_string())));
        used.extend(m.structs.iter().map(|s| esc(&s.name)));
        Fx { m, out: String::new(), depth: 1, scopes: vec![HashMap::new()], used, bindings: HashMap::new(), calls: vec![], ret: None, given: vec![], marks: 0, at: proc_macro2::Span::call_site(), spans: vec![] }
    }

    fn line(&mut self, s: &str) {
        self.spans.extend(std::iter::repeat_n(self.at, s.matches('\n').count() + 1));
        for _ in 0..self.depth {
            self.out += "    ";
        }
        self.out += s;
        self.out += "\n";
    }

    /// A WGSL name for a Rust one, not used yet in this function.
    fn fresh(&mut self, rust: &str) -> String {
        let base = esc(rust);
        let mut name = base.clone();
        let mut k = 1;
        while self.used.contains(&name) {
            k += 1;
            name = format!("{base}_{k}");
        }
        self.used.insert(name.clone());
        name
    }

    /// `rust` stands for the WGSL `name` from here to the end of the scope.
    fn bind(&mut self, rust: &str, name: String, ty: Option<String>, ptr: bool) {
        self.scopes.last_mut().unwrap().insert(rust.to_string(), Var { name, ty, ptr });
    }

    fn declare(&mut self, rust: &str, t: Option<String>) -> String {
        let name = self.fresh(rust);
        self.bind(rust, name.clone(), t, false);
        name
    }

    fn var(&self, rust: &str) -> Option<Var> {
        self.scopes.iter().rev().find_map(|s| s.get(rust).cloned())
    }

    /// A place in the text to be filled in later (the type of a variable whose value is worked out below it).
    fn mark(&mut self) -> String {
        self.marks += 1;
        format!("/*biformis_mark_{}*/", self.marks)
    }

    fn function(mut self, f: &ItemFn, owner: Option<&str>, bindings: &HashMap<String, Binding>) -> R<(String, Vec<String>, Vec<proc_macro2::Span>)> {
        let sig = &f.sig;
        if !sig.generics.params.is_empty() {
            return bad(&sig.generics, "biformis: a kernel's function can not be generic");
        }
        self.bindings = bindings.clone();
        for b in bindings.keys() {
            self.used.insert(esc(b));
        }
        let mut params = vec![];
        let mut copies = vec![];
        for a in &sig.inputs {
            if let FnArg::Receiver(r) = a {
                // a method: `self` is its first argument (a pointer for `&mut self`)
                let Some(owner) = owner else { return bad(a, "biformis: `self` outside an `impl`") };
                let wt = ty(&syn::parse_str::<Type>(owner)?, self.m)?;
                let w = self.fresh("self");
                if r.reference.is_some() && r.mutability.is_some() {
                    self.bind("self", w.clone(), Some(wt.clone()), true);
                    params.push(format!("{w}: ptr<function, {wt}>"));
                } else if r.mutability.is_some() {
                    let inner = self.fresh("self_in");
                    params.push(format!("{inner}: {wt}"));
                    self.bind("self", w.clone(), Some(wt.clone()), false);
                    copies.push(format!("var {w} = {inner};"));
                } else {
                    self.bind("self", w.clone(), Some(wt.clone()), false);
                    params.push(format!("{w}: {wt}"));
                }
                continue;
            }
            let FnArg::Typed(t) = a else { unreachable!() };
            let Pat::Ident(p) = &*t.pat else { return bad(&t.pat, "biformis: name the argument") };
            let name = p.ident.to_string();
            if slice_elem(&t.ty).is_some() {
                if !bindings.contains_key(&name) {
                    return bad(&t.pat, format!("biformis: on the graphics card a slice is one of the kernel's buffers, so `{name}` must be a slice argument of the kernel under the same name"));
                }
                continue;
            }
            if let Type::Reference(r) = &*t.ty {
                if r.mutability.is_some() {
                    // `&mut T`: a pointer to the caller's variable
                    let wt = ty(&r.elem, self.m)?;
                    let w = self.fresh(&name);
                    self.bind(&name, w.clone(), Some(wt.clone()), true);
                    params.push(format!("{w}: ptr<function, {wt}>"));
                    continue;
                }
            }
            let wt = ty(&t.ty, self.m)?;
            if p.mutability.is_some() {
                let inner = self.declare(&format!("{name}__in"), Some(wt.clone()));
                params.push(format!("{inner}: {wt}"));
                let w = self.declare(&name, Some(wt.clone()));
                copies.push(format!("var {w} = {inner};"));
            } else {
                let w = self.declare(&name, Some(wt.clone()));
                params.push(format!("{w}: {wt}"));
            }
        }
        self.ret = match &sig.output {
            ReturnType::Type(_, t) => Some(ty(t, self.m)?),
            ReturnType::Default => None,
        };
        for c in copies {
            self.line(&c);
        }
        let tail = if self.ret.is_some() { Tail::Return } else { Tail::Not };
        self.stmts(&f.block, &tail)?;
        let head = format!("fn {}({}){} {{\n", esc(&sig.ident.to_string()), params.join(", "), self.ret.as_ref().map(|r| format!(" -> {r}")).unwrap_or_default());
        let mut spans = vec![sig.ident.span()];
        spans.append(&mut self.spans);
        spans.push(f.block.brace_token.span.close());
        Ok((format!("{head}{}}}\n", self.out), self.calls, spans))
    }

    /// The statements of a block, in the scope it opens (the braces are the caller's).
    fn stmts(&mut self, b: &Block, tail: &Tail) -> R<()> {
        self.scopes.push(HashMap::new());
        let n = b.stmts.len();
        for (k, s) in b.stmts.iter().enumerate() {
            self.stmt(s, k + 1 == n, tail)?;
        }
        self.scopes.pop();
        Ok(())
    }

    fn braced(&mut self, head: &str, b: &Block, tail: &Tail) -> R<()> {
        self.line(&format!("{head} {{"));
        self.depth += 1;
        self.stmts(b, tail)?;
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt, last: bool, tail: &Tail) -> R<()> {
        let outer = std::mem::replace(&mut self.at, s.span());
        let r = self.stmt_at(s, last, tail);
        self.at = outer;
        r
    }

    fn stmt_at(&mut self, s: &Stmt, last: bool, tail: &Tail) -> R<()> {
        match s {
            Stmt::Local(l) => self.local(l),
            Stmt::Item(i) => bad(i, "biformis: items inside a kernel's function have no graphics-card form; put them in the module"),
            Stmt::Macro(m) => {
                let name = m.mac.path.segments.last().map(|s| s.ident.to_string()).unwrap_or_default();
                if name.starts_with("debug_assert") {
                    Ok(())
                } else {
                    bad(m, format!("biformis: `{name}!` does not run on the graphics card"))
                }
            }
            Stmt::Expr(e, semi) => {
                if last && semi.is_none() {
                    return self.tail_value(e, tail);
                }
                self.statement(e)
            }
        }
    }

    /// The value a block ends with: returned, assigned, or (for a statement block) done. An `if` or a `match` passes it on
    /// to each of its branches.
    fn tail_value(&mut self, e: &Expr, tail: &Tail) -> R<()> {
        match e {
            Expr::If(i) if i.else_branch.is_some() => self.if_stmt(i, tail),
            Expr::Match(m) => self.match_stmt(m, tail),
            Expr::Block(b) if b.label.is_none() => {
                self.line("{");
                self.depth += 1;
                self.stmts(&b.block, tail)?;
                self.depth -= 1;
                self.line("}");
                Ok(())
            }
            Expr::Paren(p) if flows(&p.expr) => self.tail_value(&p.expr, tail),
            Expr::Return(_) | Expr::Loop(_) | Expr::While(_) | Expr::ForLoop(_) | Expr::Break(_) | Expr::Continue(_) | Expr::If(_) => self.statement(e),
            _ => match tail {
                Tail::Not => self.statement(e),
                Tail::Return => {
                    let (v, _) = self.expr_for(e, self.ret.clone().as_deref())?;
                    self.line(&format!("return {v};"));
                    Ok(())
                }
                Tail::Assign(place) if is_none(e) => {
                    // (no value: whatever the Option is of, it says none)
                    self.line(&format!("{place}.some = false;"));
                    Ok(())
                }
                Tail::Assign(place) => {
                    // (a branch before this one may have told the type: `if c { None::<u32> } else { Some(1) }`)
                    let want = self.given.last().and_then(|g| g.iter().flatten().next().cloned());
                    let (v, t) = self.expr_for(e, want.as_deref())?;
                    if let Some(g) = self.given.last_mut() {
                        g.push(t);
                    }
                    self.line(&format!("{place} = {v};"));
                    Ok(())
                }
            },
        }
    }

    /// `match` as an `if` chain on a copy of the value. The last arm without a guard is the final `else`: Rust has
    /// already made sure the arms cover every value.
    fn match_stmt(&mut self, m: &ExprMatch, tail: &Tail) -> R<()> {
        let (v, t) = self.expr(&m.expr)?;
        let tmp = self.fresh("biformis_m");
        self.line(&format!("let {tmp} = {v};"));
        let n = m.arms.len();
        for (k, arm) in m.arms.iter().enumerate() {
            self.scopes.push(HashMap::new());
            let mut cond = self.pattern(&arm.pat, &tmp, t.as_deref())?;
            if let Some((_, g)) = &arm.guard {
                let (gv, _) = self.expr(g)?;
                cond = if cond == "true" { gv } else { format!("{cond} && ({gv})") };
            }
            let rest = k + 1 == n && arm.guard.is_none();
            let head = match (k, rest) {
                (0, true) => "{".to_string(),
                (0, false) => format!("if ({cond}) {{"),
                (_, true) => "} else {".to_string(),
                (_, false) => format!("}} else if ({cond}) {{"),
            };
            self.line(&head);
            self.depth += 1;
            match &*arm.body {
                Expr::Block(b) if b.label.is_none() => self.stmts(&b.block, tail)?,
                body => self.tail_value(body, tail)?,
            }
            self.depth -= 1;
            self.scopes.pop();
        }
        if n == 0 {
            return bad(m, "biformis: a `match` with no arms");
        }
        self.line("}");
        Ok(())
    }

    /// The test a `match` arm's pattern makes of the value `v` (of type `t`); a name in it stands for `v`.
    fn pattern(&mut self, p: &Pat, v: &str, t: Option<&str>) -> R<String> {
        Ok(match p {
            Pat::Wild(_) => "true".into(),
            Pat::Paren(pp) => self.pattern(&pp.pat, v, t)?,
            Pat::Lit(l) => format!("({v} == {})", lit(&l.lit)?.0),
            Pat::Or(o) => {
                let parts: Vec<String> = o.cases.iter().map(|c| self.pattern(c, v, t)).collect::<R<_>>()?;
                if parts.iter().any(|c| c == "true") {
                    "true".into()
                } else {
                    format!("({})", parts.join(" || "))
                }
            }
            Pat::Range(r) => {
                let mut parts = vec![];
                if let Some(a) = &r.start {
                    parts.push(format!("{} <= {v}", self.expr(a)?.0));
                }
                if let Some(b) = &r.end {
                    let op = if matches!(r.limits, RangeLimits::Closed(_)) { "<=" } else { "<" };
                    parts.push(format!("{v} {op} {}", self.expr(b)?.0));
                }
                format!("({})", parts.join(" && "))
            }
            Pat::Path(pp) if pp.path.is_ident("None") => format!("(!{v}.some)"),
            Pat::TupleStruct(ts) if ts.path.is_ident("Some") && ts.elems.len() == 1 => {
                let inner = t.and_then(|t| self.m.option_of(t));
                let sub = self.pattern(&ts.elems[0], &format!("{v}.value"), inner.as_deref())?;
                if sub == "true" {
                    format!("{v}.some")
                } else {
                    format!("({v}.some && {sub})")
                }
            }
            Pat::Path(pp) => format!("({v} == {})", self.path(pp)?.0),
            Pat::Ident(id) if id.ident == "None" && id.subpat.is_none() => format!("(!{v}.some)"),
            Pat::Ident(id) => {
                let name = id.ident.to_string();
                if id.by_ref.is_some() || id.mutability.is_some() {
                    return bad(id, "biformis: a name in a `match` arm is a plain copy of the value (no `ref`, no `mut`)");
                }
                if let Some((_, sub)) = &id.subpat {
                    let c = self.pattern(sub, v, t)?;
                    self.bind(&name, v.to_string(), t.map(str::to_string), false);
                    c
                } else if let Some(c) = self.m.variant(None, &name) {
                    format!("({v} == {c})")
                } else if self.m.consts.iter().any(|c| c.ident == name) {
                    format!("({v} == {})", esc(&name))
                } else {
                    self.bind(&name, v.to_string(), t.map(str::to_string), false);
                    "true".into()
                }
            }
            _ => return bad(p, "biformis: in a pattern the graphics card takes numbers, ranges, constants, enum variants, `Some(..)`, `None`, `|`, `_` and names"),
        })
    }

    fn local(&mut self, l: &Local) -> R<()> {
        let (pat, ann) = match &l.pat {
            Pat::Type(pt) => (&*pt.pat, Some(&*pt.ty)),
            p => (p, None),
        };
        if let Some(init) = &l.init {
            if let Some((_, other)) = &init.diverge {
                // `let Some(x) = e else { ... };`: the names stand for the parts of a copy of the value
                let (v, t) = self.expr(&init.expr)?;
                let tmp = self.fresh("biformis_l");
                self.line(&format!("let {tmp} = {v};"));
                let c = self.pattern(pat, &tmp, t.as_deref())?;
                let Expr::Block(b) = &**other else { return bad(other, "biformis: `else { ... }`") };
                self.line(&format!("if (!({c})) {{"));
                self.depth += 1;
                self.stmts(&b.block, &Tail::Not)?;
                self.depth -= 1;
                self.line("}");
                return Ok(());
            }
        }
        if let Pat::Wild(_) = pat {
            if let Some(init) = &l.init {
                let (v, _) = self.expr(&init.expr)?;
                self.line(&format!("_ = {v};"));
            }
            return Ok(());
        }
        match pat {
            Pat::Tuple(tp) => return self.let_tuple(tp, l),
            Pat::Slice(sp) => return self.let_slice(sp, l),
            _ => {}
        }
        let Pat::Ident(p) = pat else { return bad(pat, "biformis: `let` takes a name, `(a, b)` or `[a, b, c]` on the graphics card") };
        let wann = match ann {
            Some(t) => Some(ty(t, self.m)?),
            None => None,
        };
        if let Some(init) = &l.init {
            if flows(&init.expr) {
                // a value worked out by statements: a variable declared first and assigned in each branch
                let w = self.fresh(&p.ident.to_string());
                let mark = self.mark();
                self.line(&format!("var {w}{mark};"));
                self.given.push(vec![]);
                self.tail_value(&init.expr, &Tail::Assign(w.clone()))?;
                let given = self.given.pop().unwrap();
                let Some(t) = wann.or_else(|| given.into_iter().flatten().next()) else {
                    return bad(l, "biformis: write the type of this variable (`let x: f32 = ...`): no branch says it");
                };
                self.out = self.out.replacen(&mark, &format!(": {t}"), 1);
                self.bind(&p.ident.to_string(), w, Some(t), false);
                return Ok(());
            }
        }
        let init = match &l.init {
            Some(i) => {
                if wann.is_none() {
                    if let Expr::Lit(ExprLit { lit: Lit::Int(li), .. }) = &*i.expr {
                        if li.suffix().is_empty() {
                            return bad(&i.expr, "biformis: write the type of this number (`let x: u32 = 0;` or `0u32`): the graphics card does not infer it from later lines");
                        }
                    }
                }
                Some(self.expr_for(&i.expr, wann.as_deref())?)
            }
            None => None,
        };
        let t = wann.clone().or_else(|| init.as_ref().and_then(|(_, t)| t.clone()));
        let name = self.declare(&p.ident.to_string(), t.clone());
        let is_array = t.as_deref().is_some_and(|t| t.starts_with("array<"));
        let kw = if p.mutability.is_some() || is_array || init.is_none() { "var" } else { "let" };
        let annot = wann.map(|t| format!(": {t}")).unwrap_or_default();
        match init {
            Some((v, _)) => self.line(&format!("{kw} {name}{annot} = {v};")),
            None if annot.is_empty() => return bad(l, "biformis: a `let` without a value needs its type"),
            None => self.line(&format!("var {name}{annot};")),
        }
        Ok(())
    }

    /// `let (a, b) = (x, y);`: both values are worked out before either name is bound, as in Rust.
    fn let_tuple(&mut self, tp: &PatTuple, l: &Local) -> R<()> {
        let Some(init) = &l.init else { return bad(l, "biformis: give the values: `let (a, b) = (x, y);`") };
        let Expr::Tuple(et) = strip_paren(&init.expr) else { return bad(&init.expr, "biformis: on the graphics card `let (a, b) = ...` takes a tuple written out: `(x, y)`") };
        if et.elems.len() != tp.elems.len() {
            return bad(tp, "biformis: as many names as values");
        }
        let vals: Vec<(String, Option<String>)> = et.elems.iter().map(|e| self.expr(e)).collect::<R<_>>()?;
        for (p, (v, t)) in tp.elems.iter().zip(vals) {
            self.let_one(p, v, t)?;
        }
        Ok(())
    }

    /// `let [a, b, c] = array;`
    fn let_slice(&mut self, sp: &PatSlice, l: &Local) -> R<()> {
        let Some(init) = &l.init else { return bad(l, "biformis: give the array: `let [a, b] = xs;`") };
        let (v, t) = self.expr(&init.expr)?;
        let tmp = self.fresh("biformis_a");
        self.line(&format!("let {tmp} = {v};"));
        let et = t.as_deref().and_then(array_elem);
        for (k, p) in sp.elems.iter().enumerate() {
            self.let_one(p, format!("{tmp}[{k}]"), et.clone())?;
        }
        Ok(())
    }

    fn let_one(&mut self, p: &Pat, v: String, t: Option<String>) -> R<()> {
        match p {
            Pat::Wild(_) => Ok(()),
            Pat::Ident(id) if id.subpat.is_none() && id.by_ref.is_none() => {
                let is_array = t.as_deref().is_some_and(|t| t.starts_with("array<"));
                let kw = if id.mutability.is_some() || is_array { "var" } else { "let" };
                let name = self.declare(&id.ident.to_string(), t);
                self.line(&format!("{kw} {name} = {v};"));
                Ok(())
            }
            _ => bad(p, "biformis: a name or `_` here"),
        }
    }

    fn statement(&mut self, e: &Expr) -> R<()> {
        match e {
            Expr::If(i) => self.if_stmt(i, &Tail::Not),
            Expr::Match(m) => self.match_stmt(m, &Tail::Not),
            Expr::Tuple(t) if t.elems.is_empty() => Ok(()),
            Expr::Assign(a) if flows(&a.right) => {
                let (l, _) = self.expr(&a.left)?;
                self.given.push(vec![]);
                self.tail_value(&a.right, &Tail::Assign(l))?;
                self.given.pop();
                Ok(())
            }
            Expr::Return(r) if r.expr.as_deref().is_some_and(flows) => self.tail_value(r.expr.as_ref().unwrap(), &Tail::Return),
            Expr::While(w) => {
                if let Expr::Let(_) = &*w.cond {
                    return bad(&w.cond, "biformis: `while let` has no graphics-card form");
                }
                if w.label.is_some() {
                    return bad(w, "biformis: labelled loops have no graphics-card form");
                }
                let (c, _) = self.expr(&w.cond)?;
                self.braced(&format!("while ({c})"), &w.body, &Tail::Not)
            }
            Expr::Loop(l) => {
                if l.label.is_some() {
                    return bad(l, "biformis: labelled loops have no graphics-card form");
                }
                self.braced("loop", &l.body, &Tail::Not)
            }
            Expr::ForLoop(f) => self.for_loop(f),
            Expr::Block(b) => {
                self.line("{");
                self.depth += 1;
                self.stmts(&b.block, &Tail::Not)?;
                self.depth -= 1;
                self.line("}");
                Ok(())
            }
            Expr::Assign(a) => {
                let (l, lt) = self.expr(&a.left)?;
                let (r, _) = self.expr_for(&a.right, lt.as_deref())?;
                self.line(&format!("{l} = {r};"));
                Ok(())
            }
            Expr::Binary(b) if assign_op(&b.op).is_some() => {
                let (l, _) = self.expr(&b.left)?;
                let (r, rt) = self.expr(&b.right)?;
                let op = assign_op(&b.op).unwrap();
                let r = if matches!(op, "<<=" | ">>=") { shift_by(r, rt.as_deref()) } else { r };
                self.line(&format!("{l} {op} {r};"));
                Ok(())
            }
            Expr::Return(r) => {
                match &r.expr {
                    Some(v) => {
                        let want = self.ret.clone();
                        let (v, _) = self.expr_for(v, want.as_deref())?;
                        self.line(&format!("return {v};"));
                    }
                    None => self.line("return;"),
                }
                Ok(())
            }
            Expr::Break(b) => {
                if b.label.is_some() || b.expr.is_some() {
                    return bad(b, "biformis: `break` with a label or a value has no graphics-card form");
                }
                self.line("break;");
                Ok(())
            }
            Expr::Continue(c) => {
                if c.label.is_some() {
                    return bad(c, "biformis: labelled `continue` has no graphics-card form");
                }
                self.line("continue;");
                Ok(())
            }
            Expr::Call(_) | Expr::MethodCall(_) => {
                let (v, _) = self.expr(e)?;
                self.line(&format!("{v};"));
                Ok(())
            }
            _ => bad(e, "biformis: this statement has no graphics-card form"),
        }
    }

    fn if_stmt(&mut self, i: &ExprIf, tail: &Tail) -> R<()> {
        self.if_chain(i, tail, true)
    }

    /// An `if` and its `else if`s. An `if let` copies the value first, so one in an `else` goes inside a plain `else`.
    fn if_chain(&mut self, i: &ExprIf, tail: &Tail, first: bool) -> R<()> {
        if !first && matches!(&*i.cond, Expr::Let(_)) {
            self.line("} else {");
            self.depth += 1;
            self.if_chain(i, tail, true)?;
            self.depth -= 1;
            return Ok(());
        }
        self.scopes.push(HashMap::new());
        let c = match &*i.cond {
            Expr::Let(l) => {
                let (v, t) = self.expr(&l.expr)?;
                let tmp = self.fresh("biformis_l");
                self.line(&format!("let {tmp} = {v};"));
                self.pattern(&l.pat, &tmp, t.as_deref())?
            }
            c => self.expr(c)?.0,
        };
        self.line(&if first { format!("if ({c}) {{") } else { format!("}} else if ({c}) {{") });
        self.depth += 1;
        self.stmts(&i.then_branch, tail)?;
        self.depth -= 1;
        self.scopes.pop();
        match &i.else_branch {
            None => {}
            Some((_, e)) => match &**e {
                Expr::If(ei) => self.if_chain(ei, tail, false)?,
                Expr::Block(b) => {
                    self.line("} else {");
                    self.depth += 1;
                    self.stmts(&b.block, tail)?;
                    self.depth -= 1;
                }
                other => return bad(other, "biformis: unexpected `else`"),
            },
        }
        if first {
            self.line("}");
        }
        Ok(())
    }

    fn for_loop(&mut self, f: &ExprForLoop) -> R<()> {
        if f.label.is_some() {
            return bad(f, "biformis: labelled loops have no graphics-card form");
        }
        let Pat::Ident(p) = &*f.pat else { return bad(&f.pat, "biformis: `for name in a..b` only") };
        let Expr::Range(r) = &*f.expr else { return bad(&f.expr, "biformis: on the graphics card `for` runs over a range: `for i in a..b`") };
        let (Some(start), Some(end)) = (&r.start, &r.end) else { return bad(r, "biformis: the range needs both ends") };
        let (s, st) = self.expr(start)?;
        let (e, et) = self.expr(end)?;
        let Some(t) = st.or(et) else {
            return bad(r, "biformis: write the type of the range (`0u32..n`): the graphics card does not infer it");
        };
        let cmp = if matches!(r.limits, RangeLimits::Closed(_)) { "<=" } else { "<" };
        // the end is worked out once, as Rust does
        self.line("{");
        self.depth += 1;
        self.scopes.push(HashMap::new());
        let end_name = self.declare("biformis_end", Some(t.clone()));
        self.line(&format!("let {end_name}: {t} = {e};"));
        let i = self.declare(&p.ident.to_string(), Some(t.clone()));
        self.line(&format!("for (var {i}: {t} = {s}; {i} {cmp} {end_name}; {i}++) {{"));
        self.depth += 1;
        self.stmts(&f.body, &Tail::Not)?;
        self.depth -= 1;
        self.line("}");
        self.scopes.pop();
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// An array length or count: a number or a constant.
    fn count(&mut self, e: &Expr) -> R<String> {
        match e {
            Expr::Lit(ExprLit { lit: Lit::Int(i), .. }) => Ok(i.base10_digits().to_string()),
            Expr::Path(p) if p.path.get_ident().is_some() && self.m.consts.iter().any(|c| p.path.is_ident(&c.ident)) => Ok(esc(&p.path.get_ident().unwrap().to_string())),
            _ => bad(e, "biformis: an array's length is a number or a constant of the module"),
        }
    }

    /// An expression whose type the context gives (a typed `let`): zeroed arrays need it.
    fn expr_for(&mut self, e: &Expr, want: Option<&str>) -> R<(String, Option<String>)> {
        if let (true, Some(w)) = (is_none(e), want) {
            if w.starts_with("Biformis_Option_") {
                return Ok((format!("{w}()"), Some(w.to_string())));
            }
        }
        if let (Expr::Call(c), Some(inner)) = (strip_paren(e), want.and_then(|w| self.m.option_of(w))) {
            if matches!(&*c.func, Expr::Path(p) if p.path.is_ident("Some")) && c.args.len() == 1 {
                let (v, _) = self.expr_for(&c.args[0], Some(&inner))?;
                let v = if matches!(inner.as_str(), "u32" | "i32" | "f32") { format!("{inner}({v})") } else { v };
                let w = want.unwrap();
                return Ok((format!("{w}(true, {v})"), Some(w.to_string())));
            }
        }
        if let (Expr::Repeat(r), Some(w)) = (e, want) {
            if is_zero(&r.expr) {
                return Ok((format!("{w}()"), Some(w.to_string())));
            }
        }
        self.expr(e)
    }

    fn expr(&mut self, e: &Expr) -> R<(String, Option<String>)> {
        Ok(match e {
            Expr::Lit(l) => lit(&l.lit)?,
            Expr::Paren(p) => {
                let (v, t) = self.expr(&p.expr)?;
                (format!("({v})"), t)
            }
            Expr::Group(g) => self.expr(&g.expr)?,
            Expr::Path(p) => self.path(p)?,
            Expr::Reference(r) => self.expr(&r.expr)?,
            Expr::Unary(u) => {
                let (v, t) = self.expr(&u.expr)?;
                match u.op {
                    UnOp::Neg(_) => (format!("(-{v})"), t),
                    UnOp::Not(_) => {
                        if t.as_deref().is_some_and(is_int) {
                            (format!("(~{v})"), t)
                        } else {
                            (format!("(!{v})"), Some("bool".into()))
                        }
                    }
                    UnOp::Deref(_) => (v, t),
                    _ => return bad(u, "biformis: this operator has no graphics-card form"),
                }
            }
            Expr::Binary(b) => {
                if assign_op(&b.op).is_some() {
                    return bad(b, "biformis: an assignment is a statement here");
                }
                let (l, lt) = self.expr(&b.left)?;
                let (r, rt) = self.expr(&b.right)?;
                let op = bin_op(&b.op).ok_or_else(|| Error::new(b.op.span(), "biformis: this operator has no graphics-card form"))?;
                let t = match op {
                    "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||" => Some("bool".to_string()),
                    "<<" | ">>" => lt,
                    _ => match (lt, rt.clone()) {
                        (Some(a), _) if a.starts_with("vec") => Some(a),
                        (_, Some(b)) if b.starts_with("vec") => Some(b),
                        (a, b) => a.or(b),
                    },
                };
                let r = if matches!(op, "<<" | ">>") { shift_by(r, rt.as_deref()) } else { r };
                (format!("({l} {op} {r})"), t)
            }
            Expr::Cast(c) => {
                let t = ty(&c.ty, self.m)?;
                let (v, _) = self.expr(&c.expr)?;
                (format!("{t}({v})"), Some(t))
            }
            Expr::Field(f) => {
                let (v, t) = self.expr(&f.base)?;
                let Member::Named(n) = &f.member else { return bad(f, "biformis: tuple fields have no graphics-card form") };
                let n = n.to_string();
                let ft = match t.as_deref() {
                    Some(s) if s.starts_with("vec") => Some("f32".to_string()),
                    Some(s) => self.m.field_ty(s, &n),
                    None => None,
                };
                (format!("{v}.{}", esc(&n)), ft)
            }
            Expr::Index(i) => {
                let (v, t) = self.expr(&i.expr)?;
                let (k, _) = self.expr(&i.index)?;
                let et = t.as_deref().and_then(array_elem);
                // an element of a buffer that holds it in another form (vectors as arrays of floats) is turned back
                let wired = match strip_paren(&i.expr) {
                    Expr::Path(p) => p.path.get_ident().filter(|n| self.var(&n.to_string()).is_none()).and_then(|n| self.bindings.get(&n.to_string())).and_then(|b| b.wired.clone()),
                    _ => None,
                };
                match wired {
                    Some(wt) => (self.m.load(&wt, &format!("{v}[{k}]"))?, et),
                    None => (format!("{v}[{k}]"), et),
                }
            }
            Expr::Call(c) => self.call(c)?,
            Expr::MethodCall(mc) => self.method(mc)?,
            Expr::Struct(s) => self.struct_lit(s)?,
            Expr::If(i) => {
                // a value `if`: both branches are plain expressions, so it is WGSL's select
                if !simple_if(i) {
                    return bad(i, "biformis: an `if` with statements in its branches gives a value as `let x = if ...`, an assignment or a function's last value");
                }
                let (c, _) = self.expr(&i.cond)?;
                let (a, at) = self.expr(only_expr(&i.then_branch).unwrap())?;
                let Some((_, eb)) = &i.else_branch else { unreachable!() };
                let (b, bt) = match &**eb {
                    Expr::Block(bb) => self.expr(only_expr(&bb.block).unwrap())?,
                    other => self.expr(other)?,
                };
                let t = at.or(bt);
                if t.as_deref().is_some_and(|t| !(matches!(t, "f32" | "u32" | "i32" | "bool") || t.starts_with("vec"))) {
                    return bad(i, "biformis: an `if` that gives a struct or an array has no graphics-card form; assign it in each branch");
                }
                (format!("select({b}, {a}, {c})"), t)
            }
            Expr::Block(b) if b.block.stmts.len() == 1 => match only_expr(&b.block) {
                Some(x) => self.expr(x)?,
                None => return bad(b, "biformis: a block that gives a value has no graphics-card form"),
            },
            Expr::Array(a) => {
                let mut items = vec![];
                let mut t = None;
                for x in &a.elems {
                    let (v, xt) = self.expr(x)?;
                    t = t.or(xt);
                    items.push(v);
                }
                let at = t.map(|t| format!("array<{t}, {}>", items.len()));
                (format!("array({})", items.join(", ")), at)
            }
            Expr::Repeat(r) => {
                let (_, t) = self.expr(&r.expr)?;
                if !is_zero(&r.expr) {
                    return bad(r, "biformis: on the graphics card an array is made zeroed: `[0u32; N]`");
                }
                let Some(t) = t else { return bad(&r.expr, "biformis: write the type of the zero (`[0u32; N]`)") };
                let n = self.count(&r.len)?;
                let at = format!("array<{t}, {n}>");
                (format!("{at}()"), Some(at))
            }
            Expr::Macro(m) => return bad(m, "biformis: macros do not run on the graphics card"),
            Expr::Match(m) => return bad(m, "biformis: a `match` that gives a value works as a statement, a `let x = match ...`, an assignment or a function's last value"),
            Expr::Tuple(t) => return bad(t, "biformis: tuples have no graphics-card form; return a struct"),
            Expr::Closure(c) => return bad(c, "biformis: closures have no graphics-card form; write a function"),
            _ => return bad(e, "biformis: this expression has no graphics-card form"),
        })
    }

    fn path(&mut self, p: &ExprPath) -> R<(String, Option<String>)> {
        let segs: Vec<String> = p.path.segments.iter().map(|s| s.ident.to_string()).collect();
        if segs.len() == 1 {
            let n = &segs[0];
            if let Some(v) = self.var(n) {
                return Ok((if v.ptr { format!("(*{})", v.name) } else { v.name }, v.ty));
            }
            if let Some(b) = self.bindings.get(n) {
                return Ok((esc(n), Some(format!("array<{}>", b.elem))));
            }
            if let Some(c) = self.m.consts.iter().find(|c| c.ident == n) {
                return Ok((esc(n), ty(&c.ty, self.m).ok()));
            }
            if let Some(c) = self.m.variant(None, n) {
                return Ok((c, Some("u32".into())));
            }
            if n == "None" {
                if let PathArguments::AngleBracketed(a) = &p.path.segments[0].arguments {
                    // `None::<u32>`
                    if let Some(GenericArgument::Type(t)) = a.args.first() {
                        let o = self.m.option(ty(t, self.m)?);
                        return Ok((format!("{o}()"), Some(o)));
                    }
                }
                return bad(p, "biformis: the card needs to know what this `None` is of: give it where the type is written (a typed `let`, a return, an argument, a field, or `None::<T>`)");
            }
        }
        if segs.len() >= 2 {
            if let Some(c) = self.m.variant(Some(&segs[segs.len() - 2]), &segs[segs.len() - 1]) {
                return Ok((c, Some("u32".into())));
            }
        }
        let last = segs.last().unwrap().as_str();
        let kind = if segs.len() >= 2 { segs[segs.len() - 2].as_str() } else { "" };
        let f = |s: &str| Ok((s.to_string(), Some("f32".to_string())));
        match (kind, last) {
            ("f32", "MAX") => f("3.40282347e38f"),
            ("f32", "MIN") => f("-3.40282347e38f"),
            ("f32", "MIN_POSITIVE") => f("1.17549435e-38f"),
            ("f32", "EPSILON") => f("1.1920929e-7f"),
            ("f32", "INFINITY") => f("bitcast<f32>(0x7f800000u)"),
            ("f32", "NEG_INFINITY") => f("bitcast<f32>(0xff800000u)"),
            ("consts", "PI") => f("3.14159265f"),
            ("consts", "TAU") => f("6.28318531f"),
            ("consts", "FRAC_PI_2") => f("1.57079633f"),
            ("consts", "FRAC_PI_4") => f("0.785398163f"),
            ("consts", "FRAC_1_PI") => f("0.318309886f"),
            ("consts", "E") => f("2.71828183f"),
            ("consts", "SQRT_2") => f("1.41421356f"),
            ("u32", "MAX") => Ok(("4294967295u".into(), Some("u32".into()))),
            ("u32", "MIN") => Ok(("0u".into(), Some("u32".into()))),
            ("i32", "MAX") => Ok(("2147483647i".into(), Some("i32".into()))),
            ("i32", "MIN") => Ok(("i32(-2147483648)".into(), Some("i32".into()))),
            _ => bad(p, format!("biformis: `{}` is not known on the graphics card (a local, a slice of the kernel, a constant of the module)", segs.join("::"))),
        }
    }

    fn args(&mut self, a: &syn::punctuated::Punctuated<Expr, Token![,]>) -> R<Vec<(String, Option<String>)>> {
        a.iter().map(|x| self.expr(x)).collect()
    }

    fn call(&mut self, c: &ExprCall) -> R<(String, Option<String>)> {
        let Expr::Path(p) = &*c.func else { return bad(&c.func, "biformis: call a function by its name") };
        let segs: Vec<String> = p.path.segments.iter().map(|s| s.ident.to_string()).collect();
        let last = segs.last().unwrap().clone();
        // a function of this module, or a type's (`Hit::none()`, `Tri::normal(t, ..)`)
        if segs.len() == 1 && self.m.fns.contains_key(&last) {
            return self.call_fn(&last, None, &c.args.iter().collect::<Vec<_>>(), c.span());
        }
        if segs.len() == 2 {
            if let Some(key) = self.m.methods.get(&(segs[0].clone(), last.clone())).cloned() {
                return self.call_fn(&key, None, &c.args.iter().collect::<Vec<_>>(), c.span());
            }
        }
        if segs.len() == 1 && last == "Some" && c.args.len() == 1 {
            let (v, t) = self.expr(&c.args[0])?;
            let Some(t) = t else { return bad(&c.args[0], "biformis: write the type of this value (the card needs to know what the `Some` holds)") };
            let o = self.m.option(t);
            return Ok((format!("{o}(true, {v})"), Some(o)));
        }
        let kind = if segs.len() >= 2 { segs[segs.len() - 2].as_str() } else { "" };
        let a = self.args(&c.args)?;
        let vals: Vec<String> = a.iter().map(|x| x.0.clone()).collect();
        let vec = |n: usize| (format!("vec{n}<f32>({})", vals.join(", ")), Some(format!("vec{n}<f32>")));
        Ok(match (kind, last.as_str()) {
            ("", "v2") | ("V2", "new") => vec(2),
            ("", "v3") | ("V3", "new") => vec(3),
            ("", "v4") | ("V4", "new") => vec(4),
            ("V2", "splat") => vec(2),
            ("V3", "splat") => vec(3),
            ("V4", "splat") => vec(4),
            ("f32", "from_bits") => (format!("bitcast<f32>({})", vals[0]), Some("f32".into())),
            ("f32" | "u32" | "i32" | "V2" | "V3" | "V4", m) if !a.is_empty() => {
                // `f32::max(a, b)` is `a.max(b)`
                let recv = a[0].clone();
                return self.builtin(c.span(), m, recv, a[1..].to_vec());
            }
            _ => return bad(c, format!("biformis: `{}` is not known on the graphics card (a function of this module, v3(..), f32::from_bits ...)", segs.join("::"))),
        })
    }

    /// A call of a function of the module: `recv` is the value a method is called on (it fills `self`). Slices are passed
    /// on as the kernel's buffers, `&mut` as a pointer to a whole local, a `None` as what the parameter is of.
    fn call_fn(&mut self, key: &str, recv: Option<&Expr>, args: &[&Expr], at: proc_macro2::Span) -> R<(String, Option<String>)> {
        let f = self.m.fns[key].clone();
        let given: Vec<&Expr> = recv.into_iter().chain(args.iter().copied()).collect();
        if given.len() != f.sig.inputs.len() {
            return Err(Error::new(at, "biformis: wrong number of arguments"));
        }
        let mut pass = vec![];
        for (arg, param) in given.into_iter().zip(&f.sig.inputs) {
            let (mutable, typed) = match param {
                FnArg::Receiver(r) => (r.reference.is_some() && r.mutability.is_some(), None),
                FnArg::Typed(pt) => (matches!(&*pt.ty, Type::Reference(r) if r.mutability.is_some() && !matches!(&*r.elem, Type::Slice(_))), Some(pt)),
            };
            if let Some(pt) = typed {
                if slice_elem(&pt.ty).is_some() {
                    let Pat::Ident(pn) = &*pt.pat else { return bad(&pt.pat, "biformis: name the argument") };
                    let given = match strip_ref(arg) {
                        Expr::Path(ap) => ap.path.get_ident().map(|i| i.to_string()),
                        _ => None,
                    };
                    if given.as_deref() != Some(&pn.ident.to_string()) || !self.bindings.contains_key(&pn.ident.to_string()) {
                        return bad(arg, format!("biformis: pass the kernel's slice `{}` here under the same name (on the graphics card it is the kernel's buffer)", pn.ident));
                    }
                    continue;
                }
            }
            if mutable {
                // `&mut x` of a local: its address (or the pointer itself, if it is an `&mut` argument passed on); a
                // method's `self` may be the local itself (Rust borrows it on its own)
                let local = match strip_paren(arg) {
                    Expr::Reference(r) if r.mutability.is_some() => match strip_paren(&r.expr) {
                        Expr::Path(ap) => ap.path.get_ident().and_then(|i| self.var(&i.to_string())),
                        _ => None,
                    },
                    Expr::Path(ap) if recv.is_some_and(|r| std::ptr::eq(r, arg)) => ap.path.get_ident().and_then(|i| self.var(&i.to_string())),
                    Expr::Path(ap) => ap.path.get_ident().and_then(|i| self.var(&i.to_string())).filter(|v| v.ptr),
                    _ => None,
                };
                let Some(v) = local else {
                    return bad(arg, "biformis: pass `&mut name` of a whole local variable here (the card can point only at a whole variable)");
                };
                pass.push(if v.ptr { v.name } else { format!("&{}", v.name) });
                continue;
            }
            let want = match typed {
                Some(pt) => ty(&pt.ty, self.m).ok(),
                None => None,
            };
            pass.push(self.expr_for(arg, want.as_deref())?.0);
        }
        self.calls.push(key.to_string());
        let rt = match &f.sig.output {
            ReturnType::Type(_, t) => ty(t, self.m).ok(),
            ReturnType::Default => None,
        };
        Ok((format!("{}({})", esc(key), pass.join(", ")), rt))
    }

    fn method(&mut self, mc: &ExprMethodCall) -> R<(String, Option<String>)> {
        let m = mc.method.to_string();
        if m == "len" {
            if let Expr::Path(p) = strip_ref(&mc.receiver) {
                if let Some(n) = p.path.get_ident().map(|i| i.to_string()) {
                    if self.bindings.contains_key(&n) && self.var(&n).is_none() {
                        return Ok((format!("arrayLength(&{})", esc(&n)), Some("u32".into())));
                    }
                }
            }
            return bad(mc, "biformis: `.len()` works on the kernel's slices");
        }
        let recv = self.expr(&mc.receiver)?;
        // a method of the module's type the value is of (or, for an enum, which is a number on the card, the one method of
        // that name)
        let owner = recv.1.as_deref().and_then(|t| self.m.structs.iter().find(|s| esc(&s.name) == t)).map(|s| s.name.clone());
        let key = owner.and_then(|o| self.m.methods.get(&(o, m.clone())).cloned()).or_else(|| {
            let named: Vec<&String> = self.m.methods.iter().filter(|((_, n), _)| *n == m).map(|(_, k)| k).collect();
            (named.len() == 1 && !BUILTIN.contains(&m.as_str())).then(|| named[0].clone())
        });
        if let Some(key) = key {
            return self.call_fn(&key, Some(&mc.receiver), &mc.args.iter().collect::<Vec<_>>(), mc.method.span());
        }
        // an Option's
        if let Some(inner) = recv.1.as_deref().and_then(|t| self.m.option_of(t)) {
            let v = &recv.0;
            return Ok(match (m.as_str(), mc.args.len()) {
                ("is_some", 0) => (format!("{v}.some"), Some("bool".into())),
                ("is_none", 0) => (format!("(!{v}.some)"), Some("bool".into())),
                ("unwrap", 0) | ("expect", 1) => (format!("{v}.value"), Some(inner)),
                ("unwrap_or", 1) => {
                    let (d, _) = self.expr_for(&mc.args[0], Some(&inner))?;
                    // (a bare `7` is an i32 on the card)
                    let d = if matches!(inner.as_str(), "u32" | "i32" | "f32") { format!("{inner}({d})") } else { d };
                    (format!("select({d}, {v}.value, {v}.some)"), Some(inner))
                }
                ("unwrap_or_default", 0) => (format!("{v}.value"), Some(inner)),
                _ => return bad(mc, "biformis: an Option on the card has is_some, is_none, unwrap, expect, unwrap_or and unwrap_or_default"),
            });
        }
        let args = self.args(&mc.args)?;
        self.builtin(mc.method.span(), &m, recv, args)
    }

    /// A method of a number or a vector as WGSL's built-in function.
    fn builtin(&mut self, at: proc_macro2::Span, m: &str, recv: (String, Option<String>), args: Vec<(String, Option<String>)>) -> R<(String, Option<String>)> {
        let (r, rt) = recv;
        let a: Vec<String> = args.iter().map(|x| x.0.clone()).collect();
        let want = |n: usize| -> R<()> {
            if a.len() == n {
                Ok(())
            } else {
                Err(Error::new(at, format!("biformis: `{m}` takes {n} argument(s)")))
            }
        };
        let f32t = Some("f32".to_string());
        let u32t = Some("u32".to_string());
        Ok(match m {
            "sqrt" | "abs" | "floor" | "ceil" | "round" | "trunc" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "exp" | "exp2" | "log2"
            | "normalize" => {
                want(0)?;
                (format!("{m}({r})"), rt)
            }
            "length" => {
                want(0)?;
                (format!("length({r})"), f32t)
            }
            "ln" => {
                want(0)?;
                (format!("log({r})"), rt)
            }
            "to_radians" | "to_degrees" => {
                want(0)?;
                (format!("{}({r})", if m == "to_radians" { "radians" } else { "degrees" }), rt)
            }
            // Rust's fract keeps the sign (x - trunc x); WGSL's is x - floor x
            "fract" => {
                want(0)?;
                (format!("({r} - trunc({r}))"), rt)
            }
            "recip" => {
                want(0)?;
                (format!("(1.0 / {r})"), rt)
            }
            "signum" => {
                want(0)?;
                (format!("select(-1.0, 1.0, {r} >= 0.0)"), rt)
            }
            "is_nan" => {
                want(0)?;
                (format!("({r} != {r})"), Some("bool".into()))
            }
            "to_bits" => {
                want(0)?;
                (format!("bitcast<u32>({r})"), u32t)
            }
            "count_ones" | "leading_zeros" | "trailing_zeros" | "reverse_bits" => {
                want(0)?;
                let w = match m {
                    "count_ones" => "countOneBits",
                    "leading_zeros" => "countLeadingZeros",
                    "trailing_zeros" => "countTrailingZeros",
                    _ => "reverseBits",
                };
                (format!("{w}({r})"), rt)
            }
            "min" | "max" | "dot" | "cross" | "distance" | "atan2" | "powf" => {
                want(1)?;
                let w = if m == "powf" { "pow" } else { m };
                let t = match m {
                    "dot" | "distance" => f32t,
                    _ => rt,
                };
                (format!("{w}({r}, {})", a[0]), t)
            }
            "powi" => {
                want(1)?;
                // a small power as products: pow() on the card is exp2(y log2 x), no number for x below 0
                match a[0].parse::<i32>() {
                    Ok(0) => ("1.0f".to_string(), rt),
                    Ok(k @ 1..=8) => (format!("({})", vec![format!("({r})"); k as usize].join(" * ")), rt),
                    _ => (format!("(sign({r}) * pow(abs({r}), f32({})))", a[0]), rt),
                }
            }
            "cbrt" => {
                want(0)?;
                (format!("(sign({r}) * pow(abs({r}), 1.0f / 3.0f))"), rt)
            }
            "wrapping_add" | "wrapping_sub" | "wrapping_mul" => {
                want(1)?;
                let op = match m {
                    "wrapping_add" => "+",
                    "wrapping_sub" => "-",
                    _ => "*",
                };
                (format!("({r} {op} {})", a[0]), rt)
            }
            "hypot" => {
                want(1)?;
                (format!("length(vec2<f32>({r}, {}))", a[0]), f32t)
            }
            "clamp" | "mix" => {
                want(2)?;
                (format!("{m}({r}, {}, {})", a[0], a[1]), rt)
            }
            "mul_add" => {
                want(2)?;
                (format!("fma({r}, {}, {})", a[0], a[1]), rt)
            }
            _ => return Err(Error::new(at, format!("biformis: the method `{m}` has no graphics-card form"))),
        })
    }

    fn struct_lit(&mut self, s: &ExprStruct) -> R<(String, Option<String>)> {
        if s.rest.is_some() {
            return bad(s, "biformis: `..` in a struct has no graphics-card form");
        }
        let name = s.path.segments.last().unwrap().ident.to_string();
        let order: Vec<String> = match name.as_str() {
            "V2" => vec!["x".into(), "y".into()],
            "V3" => vec!["x".into(), "y".into(), "z".into()],
            "V4" => vec!["x".into(), "y".into(), "z".into(), "w".into()],
            _ => match self.m.structs.iter().find(|st| st.name == name) {
                Some(st) => st.fields.iter().map(|f| f.0.clone()).collect(),
                None => return bad(&s.path, format!("biformis: `{name}` is not a struct of this module")),
            },
        };
        let mut given = HashMap::new();
        for f in &s.fields {
            let Member::Named(n) = &f.member else { return bad(f, "biformis: name the fields") };
            let want = self.m.field_ty(&esc(&name), &n.to_string());
            given.insert(n.to_string(), self.expr_for(&f.expr, want.as_deref())?.0);
        }
        let mut vals = vec![];
        for f in &order {
            match given.remove(f) {
                Some(v) => vals.push(v),
                None => return bad(s, format!("biformis: the field `{f}` is missing")),
            }
        }
        let t = match name.as_str() {
            "V2" => "vec2<f32>".to_string(),
            "V3" => "vec3<f32>".to_string(),
            "V4" => "vec4<f32>".to_string(),
            n => esc(n),
        };
        Ok((format!("{t}({})", vals.join(", ")), Some(t)))
    }
}

/// The element type of a WGSL array type.
fn array_elem(t: &str) -> Option<String> {
    let s = t.strip_prefix("array<")?.strip_suffix('>')?;
    // (the last top-level comma separates the length; the element may itself be an array)
    let mut depth = 0;
    let mut cut = None;
    for (k, c) in s.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            ',' if depth == 0 => cut = Some(k),
            _ => {}
        }
    }
    Some(cut.map_or(s, |k| &s[..k]).trim().to_string())
}

/// An expression whose value needs statements to work out: an `if` with statements in a branch, a `match`, a block.
fn flows(e: &Expr) -> bool {
    match e {
        Expr::If(i) => !simple_if(i),
        Expr::Match(_) => true,
        Expr::Block(b) => b.label.is_none() && only_expr(&b.block).is_none_or(flows),
        Expr::Paren(p) => flows(&p.expr),
        _ => false,
    }
}

fn strip_paren(e: &Expr) -> &Expr {
    match e {
        Expr::Paren(p) => strip_paren(&p.expr),
        Expr::Group(g) => strip_paren(&g.expr),
        e => e,
    }
}

fn strip_ref(e: &Expr) -> &Expr {
    match e {
        Expr::Reference(r) => strip_ref(&r.expr),
        Expr::Paren(p) => strip_ref(&p.expr),
        e => e,
    }
}

fn only_expr(b: &Block) -> Option<&Expr> {
    match b.stmts.as_slice() {
        [Stmt::Expr(e, None)] => Some(e),
        _ => None,
    }
}

/// An `if` whose two branches are single expressions (and so can be WGSL's `select`).
fn simple_if(i: &ExprIf) -> bool {
    if matches!(&*i.cond, Expr::Let(_)) {
        return false;
    }
    let plain = |e: &Expr| !matches!(e, Expr::If(_) | Expr::Match(_) | Expr::Block(_) | Expr::Return(_) | Expr::Loop(_) | Expr::While(_) | Expr::ForLoop(_) | Expr::Assign(_) | Expr::Break(_) | Expr::Continue(_));
    // (and calls no function of the module: `select` works out both branches, and a call may be slow or change a
    // variable through `&mut`)
    let plain = |e: &Expr| plain(e) && !calls(e);
    let then_ok = only_expr(&i.then_branch).is_some_and(plain);
    let else_ok = match &i.else_branch {
        Some((_, e)) => match &**e {
            Expr::Block(b) => only_expr(&b.block).is_some_and(plain),
            Expr::If(ei) => simple_if(ei),
            _ => false,
        },
        None => false,
    };
    then_ok && else_ok
}

/// How far to shift: a `u32` on the card, whatever it is in Rust (which takes any integer there).
fn shift_by(r: String, t: Option<&str>) -> String {
    if t == Some("u32") { r } else { format!("u32({r})") }
}

/// `None`
fn is_none(e: &Expr) -> bool {
    matches!(strip_paren(e), Expr::Path(p) if p.path.is_ident("None"))
}

/// The methods `builtin` knows (a method of the module's of the same name does not take their place on a number).
const BUILTIN: &[&str] = &[
    "sqrt", "abs", "floor", "ceil", "round", "trunc", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "exp2", "log2", "normalize", "length",
    "ln", "to_radians", "to_degrees", "fract", "recip", "signum", "is_nan", "to_bits", "count_ones", "leading_zeros", "trailing_zeros", "reverse_bits", "min", "max",
    "dot", "cross", "distance", "atan2", "powf", "powi", "cbrt", "wrapping_add", "wrapping_sub", "wrapping_mul", "hypot", "clamp", "mix", "mul_add", "len",
];

/// Whether an expression calls a function by name (`v2/v3/v4` aside: they only make a vector).
fn calls(e: &Expr) -> bool {
    struct Find(bool);
    impl<'a> syn::visit::Visit<'a> for Find {
        fn visit_expr_call(&mut self, c: &'a ExprCall) {
            let named = match &*c.func {
                Expr::Path(p) => p.path.segments.len() == 1 && !matches!(p.path.segments[0].ident.to_string().as_str(), "v2" | "v3" | "v4"),
                _ => true,
            };
            self.0 |= named;
            syn::visit::visit_expr_call(self, c);
        }
    }
    let mut f = Find(false);
    syn::visit::Visit::visit_expr(&mut f, e);
    f.0
}

fn is_zero(e: &Expr) -> bool {
    match e {
        Expr::Lit(ExprLit { lit: Lit::Int(i), .. }) => i.base10_digits() == "0",
        Expr::Lit(ExprLit { lit: Lit::Float(f), .. }) => f.base10_digits().parse::<f64>() == Ok(0.0),
        Expr::Lit(ExprLit { lit: Lit::Bool(b), .. }) => !b.value,
        _ => false,
    }
}

fn lit(l: &Lit) -> R<(String, Option<String>)> {
    match l {
        Lit::Int(i) => {
            let d = i.base10_digits();
            match i.suffix() {
                "" => Ok((d.to_string(), None)),
                "u32" | "usize" => Ok((format!("{d}u"), Some("u32".into()))),
                "i32" | "isize" => Ok((format!("{d}i"), Some("i32".into()))),
                "f32" => Ok((format!("{d}.0f"), Some("f32".into()))),
                s => bad(i, format!("biformis: `{s}` numbers have no graphics-card form (u32, i32, f32)")),
            }
        }
        Lit::Float(f) => match f.suffix() {
            "" | "f32" => {
                let d = f.base10_digits();
                let d = if d.contains(['.', 'e', 'E']) { d.to_string() } else { format!("{d}.0") };
                Ok((format!("{d}f"), Some("f32".into())))
            }
            s => bad(f, format!("biformis: `{s}` numbers have no graphics-card form (f32)")),
        },
        Lit::Bool(b) => Ok((b.value.to_string(), Some("bool".into()))),
        _ => bad(l, "biformis: this literal has no graphics-card form"),
    }
}

fn bin_op(op: &BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::Add(_) => "+",
        BinOp::Sub(_) => "-",
        BinOp::Mul(_) => "*",
        BinOp::Div(_) => "/",
        BinOp::Rem(_) => "%",
        BinOp::And(_) => "&&",
        BinOp::Or(_) => "||",
        BinOp::BitXor(_) => "^",
        BinOp::BitAnd(_) => "&",
        BinOp::BitOr(_) => "|",
        BinOp::Shl(_) => "<<",
        BinOp::Shr(_) => ">>",
        BinOp::Eq(_) => "==",
        BinOp::Lt(_) => "<",
        BinOp::Le(_) => "<=",
        BinOp::Ne(_) => "!=",
        BinOp::Ge(_) => ">=",
        BinOp::Gt(_) => ">",
        _ => return None,
    })
}

fn assign_op(op: &BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::AddAssign(_) => "+=",
        BinOp::SubAssign(_) => "-=",
        BinOp::MulAssign(_) => "*=",
        BinOp::DivAssign(_) => "/=",
        BinOp::RemAssign(_) => "%=",
        BinOp::BitXorAssign(_) => "^=",
        BinOp::BitAndAssign(_) => "&=",
        BinOp::BitOrAssign(_) => "|=",
        BinOp::ShlAssign(_) => "<<=",
        BinOp::ShrAssign(_) => ">>=",
        _ => return None,
    })
}
