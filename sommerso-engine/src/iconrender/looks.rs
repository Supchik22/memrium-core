//! What the system makes of a document in the looks its author did not draw: the dark, clear and tinted ones.

use super::*;

/// What the clear and tinted looks are made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palette {
    /// the colour of the tinted looks
    pub tint: [f32; 3],
    /// how the clear looks are made
    pub clear: ClearStyle,
    /// the darkest parts of a picture go deeper than the plate in the light tinted look, so that a detailed one keeps its
    /// drawing
    pub sharp: bool,
}

/// The tint where nobody has said one.
pub const DEFAULT_TINT: [f32; 3] = [0.0, 0.48, 1.0];

impl Default for Palette {
    fn default() -> Palette {
        Palette { tint: DEFAULT_TINT, clear: ClearStyle::default(), sharp: true }
    }
}

impl Palette {
    /// The settings a node is drawn with in look `app`: those of the default look, what the system makes of them in the clear
    /// and tinted looks, and what the looks on the way (the parent looks, then this one) changed.
    pub fn props(&self, node: &Node, app: Appearance) -> Props {
        match node.kind {
            Kind::Layer(_) => node.props().resolve(app, &|a, b| auto_props(self.clear, a, b)),
            Kind::Group(_) => node.props().get(app),
        }
    }

    /// Make the settings of `node` in look `app` be `p`: the look keeps only what differs from what it inherits.
    pub fn set_props(&self, node: &mut Node, app: Appearance, p: Props) {
        match node.kind {
            Kind::Layer(_) => node.props_mut().set(app, p, &|a, b| auto_props(self.clear, a, b)),
            Kind::Group(_) => node.props_mut().set(app, p, &|_, d| *d),
        }
    }

    /// The plate in look `app`: what the system makes of the default one, with what the looks on the way changed.
    pub fn background(&self, doc: &IconDoc, app: Appearance) -> Background {
        doc.background.resolve(app, &auto_background(*self))
    }

    /// Make the plate in look `app` be `b`: the look keeps only what differs from what it inherits.
    pub fn set_background(&self, doc: &mut IconDoc, app: Appearance, b: Background) {
        doc.background.set(app, b, &auto_background(*self));
    }

    /// The plate of look `app` that the system makes of `base`.
    pub(super) fn auto_background(&self, app: Appearance, base: &Background) -> Background {
        auto_background(*self)(app, base)
    }
}

/// The starting point of a layer's settings in look `app`: the clear and tinted looks are made by the system, so a layer
/// is glass there unless a look says otherwise.
fn auto_props(style: ClearStyle, app: Appearance, base: &Props) -> Props {
    let mut p = *base;
    if app.is_clear() || app.is_tinted() {
        p.glass = auto_glass(app, style);
        if app.is_clear() {
            p.opacity *= 0.92;
        }
    }
    p
}

/// How far the translucency of a layer fades it down its height: at 1.0 the bottom row is fully see-through (1.6: the
/// average layer is about as see-through as it was when the translucency was one even amount, 0.85 of the setting).
pub const TRANSLUCENT_FADE: f32 = 1.6;

/// Below this luminance the light tinted look makes the artwork darker than the plate (see `treat`).
const SHARP_BELOW: f32 = 0.3;

/// How a colour of the artwork is made in the clear and tinted looks: light and shade are kept, the colour is not.
pub(super) fn treat(c: [f32; 3], app: Appearance, by: &Palette) -> [f32; 3] {
    let (tint, style) = (by.tint, by.clear);
    let l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    match (app, style) {
        // white symbols, the artwork's shade kept as a light grey modelling
        (Appearance::ClearLight | Appearance::ClearDark, ClearStyle::Contrast) => [0.80 + 0.20 * l; 3],
        // ink: dark symbols (light parts of the artwork a little lighter)
        (Appearance::ClearLight, ClearStyle::Ink) => [0.10 + 0.32 * l; 3],
        (Appearance::ClearDark, ClearStyle::Ink) => [0.14 + 0.30 * l; 3],
        (Appearance::ClearLight, _) => [0.50 + 0.50 * l; 3],
        (Appearance::ClearDark, _) => [0.32 + 0.62 * l; 3],
        _ => match app {
        Appearance::TintedLight => {
            let f = 0.35 + 0.65 * l;
            let lit = [mix(tint[0], 1.0, f), mix(tint[1], 1.0, f), mix(tint[2], 1.0, f)];
            // the darkest parts of the artwork (outlines, ink) go deeper than the plate instead of staying pale on it, so a
            // picture with detail keeps its drawing; white and light symbols are not touched
            if l < SHARP_BELOW && by.sharp {
                let at = 0.35 + 0.65 * SHARP_BELOW;
                let edge = [mix(tint[0], 1.0, at), mix(tint[1], 1.0, at), mix(tint[2], 1.0, at)];
                let deep = [tint[0] * 0.42, tint[1] * 0.42, tint[2] * 0.42];
                let k = l / SHARP_BELOW;
                return [0, 1, 2].map(|i| mix(deep[i], edge[i], k));
            }
            lit
        }
        Appearance::TintedDark => [tint[0] * (0.42 + 0.55 * l), tint[1] * (0.42 + 0.55 * l), tint[2] * (0.42 + 0.55 * l)],
        _ => c,
        },
    }
}

/// The glass a layer gets in the clear and tinted looks when it was not set there.
fn auto_glass(app: Appearance, style: ClearStyle) -> Glass {
    let base = Glass { enabled: true, specular: 0.75, blur: if app.is_clear() { 0.4 } else { 0.0 }, refraction: 0.5, translucency: if app.is_clear() { 0.3 } else { 0.2 }, shadow: ShadowKind::Neutral, shadow_amount: 0.3, ..Glass::default() };
    if !app.is_clear() {
        return base;
    }
    match style {
        // solid enough to read: little see-through, a firmer shadow lifting it off the plate
        ClearStyle::Contrast => Glass { specular: 0.9, blur: 0.0, translucency: 0.05, shadow_amount: 0.6, ..base },
        ClearStyle::Ink => Glass { specular: 0.35, blur: 0.0, translucency: 0.0, shadow_amount: 0.12, ..base },
        ClearStyle::Colour => Glass { translucency: 0.1, blur: 0.1, ..base },
        ClearStyle::Frost | ClearStyle::Auto => base,
    }
}

/// Whether a plate of the dark look is a black one (a neutral near-black, however a document set it), not a colour of its
/// own. All of these are drawn as the one dark base.
pub(super) fn is_black_plate(b: &Background) -> bool {
    let black = |c: [f32; 3]| {
        let (low, high) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
        high <= 0.25 && high - low <= 0.05
    };
    match b.fill {
        // (the system's fill is the dark base in a dark look, whatever colours the document keeps)
        FillKind::System => true,
        FillKind::Solid => black(b.top),
        FillKind::Gradient => black(b.top) && black(b.bottom),
        FillKind::None | FillKind::Auto => false,
    }
}

/// The starting point of the plate in look `app`, made of the default one: darker for the dark look, grey glass for the clear
/// looks, the tint colour for the tinted ones.
fn auto_background(by: Palette) -> impl Fn(Appearance, &Background) -> Background {
    let tint = by.tint;
    move |app, base| {
        let shape = if base.shape == Shape::None { Shape::Squircle } else { base.shape };
        let glass = |specular: f32| Glass { enabled: true, specular, shadow: ShadowKind::Neutral, shadow_amount: 0.35, ..Glass::default() };
        // the clear plate is frosted glass: what is under the icon shows through it
        let clear = |specular: f32| Glass { translucency: 0.7, blur: 0.6, ..glass(specular) };
        let scaled = |k: f32| [tint[0] * k, tint[1] * k, tint[2] * k];
        match app {
            Appearance::Default => *base,
            // the base of every dark icon is the same, whatever the light one is
            Appearance::Dark => Background { shape, fill: FillKind::Gradient, top: DARK_BASE_TOP, bottom: DARK_BASE_BOTTOM, glass: glass(0.5) },
            Appearance::ClearLight | Appearance::ClearDark => {
                let dark = app == Appearance::ClearDark;
                let (top, bottom) = match (by.clear, dark) {
                    (ClearStyle::Contrast, false) => ([0.40; 3], [0.30; 3]),
                    (ClearStyle::Contrast, true) => ([0.16; 3], [0.08; 3]),
                    (ClearStyle::Ink, false) => ([0.97; 3], [0.88; 3]),
                    (ClearStyle::Ink, true) => ([0.86; 3], [0.76; 3]),
                    (_, false) => ([0.66; 3], [0.52; 3]),
                    (_, true) => ([0.24; 3], [0.15; 3]),
                };
                Background { shape, fill: FillKind::Gradient, top, bottom, glass: clear(if dark { 0.6 } else { 0.75 }) }
            }
            Appearance::TintedLight => Background { shape, fill: FillKind::Gradient, top: scaled(1.05), bottom: scaled(0.82), glass: glass(0.7) },
            Appearance::TintedDark => Background { shape, fill: FillKind::Gradient, top: scaled(0.2), bottom: scaled(0.12), glass: glass(0.9) },
        }
    }
}
