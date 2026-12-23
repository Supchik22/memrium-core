//! How strong the glass is, and how the clear looks are made: the settings a user turns for all pictures at once.

use super::*;

/// How strong all the glass of every icon is: a factor for each part of the glass, 1 leaves the settings as they are.
/// A renderer has its own (`Renderer::tune`); a program that keeps one for its user has `to_text` and `from_text`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassTune {
    /// how bright the light on the glass is
    pub specular: f32,
    /// how much it frosts what is behind
    pub blur: f32,
    /// how far it bends what is behind
    pub refraction: f32,
    /// how much of what is behind comes through
    pub translucency: f32,
    /// how dark its shadow is
    pub shadow: f32,
    /// where the light comes from, in degrees (231 is the top left)
    pub light: f32,
    /// factors for how far the shadow falls and how soft it is
    pub shadow_dist: f32,
    /// ... and how soft it is
    pub shadow_soft: f32,
    /// factor for how round the corners of the plate are
    pub corner: f32,
    /// factor for how crisp the edges of the glass are: the bevel that bends the light and the line of light on the edge
    pub sharp: f32,
    /// the clear looks keep the colours of the layers (the plate is clear glass all the same), as Apple's do not
    pub colour_clear: bool,
    /// bevel, inner shadow and glow added to the glass of every layer (0 adds nothing), and how wide the bevel is (a factor)
    pub bevel: f32,
    /// ... how wide the bevel is
    pub bevel_width: f32,
    /// ... an inner shadow
    pub inner_shadow: f32,
    /// ... and a glow
    pub glow: f32,
    /// factors: the bright rim all round, the sheen across the glass, the fine line of light on the edge, how wide the lens
    /// that bends what is behind is, how far the colours split at its edge, how much the glass bends its own picture
    pub rim: f32,
    /// ... the sheen across the glass
    pub sheen: f32,
    /// ... the fine line of light on the edge
    pub edge_line: f32,
    /// factor for how thick the fine line of light on the edge is
    pub edge_width: f32,
    /// factor for how hard the edge of that line is (its width stays): 1 as drawn, more is a crisper step, less a softer fade
    pub edge_sharp: f32,
    /// factor for how wide the lens that bends what is behind is
    pub lens_width: f32,
    /// ... how far the colours split at its edge
    pub dispersion: f32,
    /// ... how much the glass bends its own picture
    pub inner_bend: f32,
    /// the soft, wide light that lies along the edge turned to the light, under the crisp line (a factor)
    pub soft_light: f32,
    /// the shape of the plate of every icon in every look (None: no plate at all); only how the icons are drawn, never kept in a document
    pub plate: Shape,
    /// how the symbols of the clear looks stand out of their glass (see `ClearStyle`)
    pub clear: ClearStyle,
    /// the default look dresses a plain icon as the tinted looks do: its layers that are not glass become glass
    /// (light on their edges, a shadow under them), and an icon without a plate of its own gets one in its own colour
    /// instead of the white or the grey one that is the same for every icon
    pub dress: bool,
    /// the glass edge of the phone's launcher (`edge_glow`), over the finished picture: a light rim along the plate's
    /// outline, strongest where it faces the light, and a faint bevel inside it (0 adds nothing)
    pub edge_glow: f32,
    /// 0: the edge light is white added to the glass; 1: it is a screen by a power, which keeps the glass's own colour
    /// (a purple plate gets a pink line, not a white one: the hue of the light follows the glass, as on macOS Tahoe)
    pub hue_mix: f32,
    /// the edges that face away from the light get a darker, deeper line (a power of the colour: it darkens green more
    /// than red, so purple gets purpler); 0 adds nothing
    pub edge_dark: f32,
    /// the glass gets deeper in its own colour (a power of it) all along its edge, inside it; 0 adds nothing
    pub inner_dark: f32,
    /// how many times wider the edge line of the plate is than that of the layers on it
    pub plate_edge: f32,
}

/// How a clear icon is made: its symbol and its plate. The colours of the artwork go in all but `Colour`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ClearStyle {
    /// pale frosted symbols on pale frost (the first clear look: soft, but it washes out on a light picture)
    #[default]
    Frost,
    /// bright white symbols with a shadow under them, on a smoky plate: reads on any picture (Apple's clear look)
    Contrast,
    /// dark ink symbols on a milky plate (the monochrome look of a light desktop)
    Ink,
    /// the symbols keep their colours on clear glass
    Colour,
    /// Frost over dark and coloured pictures, Contrast over light ones: as the picture behind an icon gets bright, its plate turns
    /// from pale frost to smoky glass and its symbol from a shade of the backdrop to white (decided by the shell's shader, see
    /// `auto_amount`). Drawn as Frost; it comes last so that the codes of the others, which the tuning file keeps, stay.
    Auto,
}

impl ClearStyle {
    /// All of them, in the order of their codes.
    pub const ALL: [ClearStyle; 5] = [ClearStyle::Frost, ClearStyle::Contrast, ClearStyle::Ink, ClearStyle::Colour, ClearStyle::Auto];

    /// The name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            ClearStyle::Frost => "Frost",
            ClearStyle::Contrast => "Contrast",
            ClearStyle::Ink => "Ink",
            ClearStyle::Colour => "Colour",
            ClearStyle::Auto => "Auto",
        }
    }

    pub(super) fn code(self) -> u8 {
        self as u8
    }

    pub(super) fn from_code(c: u8) -> ClearStyle {
        ClearStyle::ALL.get(c as usize).copied().unwrap_or_default()
    }

    /// The symbols are coloured by what is behind the icon (by the shell's shader; `frost_ink` is the same on the processor).
    pub fn follows_backdrop(self) -> bool {
        matches!(self, ClearStyle::Frost | ClearStyle::Auto)
    }

    /// The plate tint over a backdrop of colour `back`: the style's own, and for Auto the one between Frost's and Contrast's that
    /// the backdrop's lightness asks for (the shader does the same on the screen).
    pub fn plate_tint_over(self, back: [f32; 3], dark: bool) -> [f32; 4] {
        if self != ClearStyle::Auto {
            return self.plate_tint(dark);
        }
        let (frost, smoky) = (ClearStyle::Frost.plate_tint(dark), ClearStyle::Contrast.plate_tint(dark));
        let k = auto_amount(back);
        [0, 1, 2, 3].map(|i| frost[i] + (smoky[i] - frost[i]) * k)
    }

    /// The tint of the live plate the shell draws under a clear icon (rgb + strength), light or dark look.
    pub fn plate_tint(self, dark: bool) -> [f32; 4] {
        match (self, dark) {
            (ClearStyle::Contrast, false) => [0.26, 0.27, 0.32, 0.34],
            (ClearStyle::Contrast, true) => [0.06, 0.06, 0.08, 0.55],
            (ClearStyle::Ink, false) => [1.0, 1.0, 1.0, 0.62],
            (ClearStyle::Ink, true) => [0.92, 0.93, 0.96, 0.50],
            // Frost: the backdrop shows through in its own colour, a little deeper, so the light symbol of that colour reads
            // (Auto starts from Frost's; over a light picture it moves to Contrast's, `plate_tint_over`)
            (ClearStyle::Frost | ClearStyle::Auto, false) => [0.40, 0.42, 0.48, 0.20],
            (ClearStyle::Frost | ClearStyle::Auto, true) => [0.06, 0.06, 0.08, 0.30],
            (_, false) => [0.97, 0.97, 1.0, 0.24],
            (_, true) => [0.10, 0.10, 0.12, 0.42],
        }
    }
}

/// The colour of a Frost symbol of lightness `lum` over a backdrop of colour `back` (as `glass.wgsl` draws it): a light
/// shade of the backdrop's hue, or a deep one in the dark look.
pub fn frost_ink(back: [f32; 3], lum: f32, dark: bool) -> [f32; 3] {
    let m = back[0].max(back[1]).max(back[2]).max(0.05);
    let n = back.map(|v| v / m);
    let g = 0.299 * n[0] + 0.587 * n[1] + 0.114 * n[2];
    let hue = n.map(|v| (g + (v - g) * 1.25).clamp(0.0, 1.0));
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    // (the symbol comes in the grey of the clear look, 0.5..1 light, 0.32..0.94 dark: its shades are spread out again)
    if dark {
        let l = ((lum - 0.32) / 0.62).clamp(0.0, 1.0);
        hue.map(|h| mix(h * 0.22, mix(h, 1.0, 0.45), l))
    } else {
        let l = ((lum - 0.5) / 0.5).clamp(0.0, 1.0);
        hue.map(|h| mix(h * 0.62, 1.0, 0.15 + 0.85 * l))
    }
}

/// How far the Auto style has gone from Frost (0) to Contrast (1) over a backdrop of colour `back`: by how light the picture is,
/// nothing below 0.55, all of it from 0.80 (`auto_amount` in src/glass.wgsl is the same).
pub fn auto_amount(back: [f32; 3]) -> f32 {
    let l = 0.299 * back[0] + 0.587 * back[1] + 0.114 * back[2];
    let t = ((l - 0.55) / 0.25).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The colour of an Auto symbol of lightness `lum` over a backdrop of colour `back` (as `glass.wgsl` draws it; `frost_ink` is the
/// Frost end of it): the Contrast end is white (0.80 to 1 by the artwork's own lightness), and what the picture holds darker than any
/// symbol, the shadow under it, stays dark.
pub fn auto_ink(back: [f32; 3], lum: f32, dark: bool) -> [f32; 3] {
    let frost = frost_ink(back, lum, dark);
    let k = auto_amount(back);
    if k <= 0.0 {
        return frost;
    }
    let (l, lo, hi) = if dark { (((lum - 0.32) / 0.62).clamp(0.0, 1.0), 0.12, 0.26) } else { (((lum - 0.5) / 0.5).clamp(0.0, 1.0), 0.30, 0.46) };
    let s = ((lum - lo) / (hi - lo)).clamp(0.0, 1.0);
    let s = s * s * (3.0 - 2.0 * s);
    let contrast = lum + (0.80 + 0.20 * l - lum) * s;
    frost.map(|f| f + (contrast - f) * k)
}

impl GlassTune {
    /// the settings that change nothing: every factor 1, nothing added
    pub(super) const NEUTRAL: GlassTune = GlassTune {
        specular: 1.0, blur: 1.0, refraction: 1.0, translucency: 1.0, shadow: 1.0, light: 231.5, shadow_dist: 1.0, shadow_soft: 1.0, corner: 1.0, sharp: 1.0, colour_clear: false,
        bevel: 0.0, bevel_width: 1.0, inner_shadow: 0.0, glow: 0.0, rim: 1.0, sheen: 1.0, edge_line: 1.0, edge_width: 1.0, edge_sharp: 1.0, lens_width: 1.0, dispersion: 1.0, inner_bend: 1.0, soft_light: 1.0, plate: Shape::Squircle, clear: ClearStyle::Frost, dress: true, edge_glow: 0.0, hue_mix: 0.0, edge_dark: 0.0, inner_dark: 0.0, plate_edge: 1.0,
    };
}

/// The reference glass: the look of the shell's own glass (src/glass.wgsl) on the icons, every factor at 1.
impl Default for GlassTune {
    fn default() -> GlassTune {
        GLASS_PRESETS[0].1
    }
}

/// The reference glass, the one the renders are made with unless the user tunes it: light from above and below in the
/// glass's own colour, and the sides, turned from it, deeper in that colour. The user's standard (a folder of finished
/// icons, 2026-12-22); `shell/examples/ref_match.rs` measures how near a tuning is to such a folder.
pub const REFERENCE_GLASS: GlassTune = GlassTune {
    specular: 0.32, edge_line: 4.1, soft_light: 0.0, rim: 0.567, sheen: 0.0, sharp: 0.617, edge_width: 0.9, edge_sharp: 1.333,
    refraction: 1.633, lens_width: 1.28, inner_bend: 0.367, blur: 1.9, translucency: 1.4,
    light: 97.0, shadow: 0.32, shadow_dist: 3.0, shadow_soft: 0.66, corner: 1.2,
    hue_mix: 0.45, edge_dark: 0.6, inner_dark: 0.15,
    ..GlassTune::NEUTRAL
};

/// The reference before 2026-12-22: soft light along the edge and a light rim, no dark sides. What an older settings file
/// does not say is read from it.
const SOFT_GLASS: GlassTune = GlassTune {
    specular: 0.32, edge_line: 2.0, soft_light: 3.0, rim: 0.85, sheen: 1.32, sharp: 1.83,
    refraction: 0.5, lens_width: 1.0, dispersion: 1.0, inner_bend: 1.0, blur: 1.9, translucency: 1.4,
    bevel: 0.0, bevel_width: 1.0, inner_shadow: 0.0, glow: 0.0,
    shadow: 0.9, shadow_dist: 1.0, shadow_soft: 1.5,
    // the user liked the phone's glass edge better than the edge line alone (2026-11-24)
    edge_glow: 1.0,
    ..GlassTune::NEUTRAL
};

/// Ready-made looks of the glass, for the buttons of the editor (the first one is the reference).
pub const GLASS_PRESETS: [(&str, GlassTune); 6] = [
    ("Liquid", REFERENCE_GLASS),
    ("Frosted", GlassTune { specular: 0.8, blur: 1.9, refraction: 0.5, translucency: 1.4, shadow: 0.9, shadow_soft: 1.5, sharp: 0.6, ..GlassTune::NEUTRAL }),
    ("Crystal", GlassTune { specular: 1.6, blur: 0.2, refraction: 1.8, translucency: 1.6, shadow: 0.8, shadow_dist: 0.8, shadow_soft: 0.8, sharp: 1.5, ..GlassTune::NEUTRAL }),
    ("Matte", GlassTune { specular: 0.3, refraction: 0.2, translucency: 0.5, shadow: 1.2, shadow_dist: 1.2, shadow_soft: 1.4, sharp: 0.5, ..GlassTune::NEUTRAL }),
    ("Flat", GlassTune { specular: 0.15, blur: 0.0, refraction: 0.0, translucency: 0.0, shadow: 0.4, shadow_dist: 0.6, sharp: 1.0, ..GlassTune::NEUTRAL }),
    ("Soft", SOFT_GLASS),
];

impl GlassTune {
    /// The tuning as [`GlassTune::to_text`] writes it: numbers in a fixed order; an older text has fewer, and what it lacks
    /// stays as in the reference.
    pub fn from_text(text: &str) -> GlassTune {
        let v: Vec<f32> = text.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if v.len() < 5 {
            return GlassTune::default();
        }
        let mut t = SOFT_GLASS;
        // (a file from before the light and corner settings has only the first five, and is read with the others neutral)
        if v.len() < 9 {
            t = GlassTune { light: GlassTune::NEUTRAL.light, shadow_dist: 1.0, shadow_soft: 1.0, corner: 1.0, sharp: 1.0, ..t };
        }
        let at = |i: usize, d: f32| v.get(i).copied().unwrap_or(d);
        let n = GlassTune::NEUTRAL;
        let colour_clear = at(10, 0.0) > 0.5;
        // (a file from before the clear styles has only "keeps colours": that is the Colour style)
        let clear = match v.get(25) {
            Some(c) => ClearStyle::from_code(*c as u8),
            None if colour_clear => ClearStyle::Colour,
            None => ClearStyle::Frost,
        };
        GlassTune {
            clear,
            dress: at(26, 1.0) > 0.5,
            edge_glow: at(27, t.edge_glow),
            hue_mix: at(28, n.hue_mix), edge_dark: at(29, n.edge_dark), inner_dark: at(30, n.inner_dark), plate_edge: at(31, n.plate_edge),
            specular: at(0, t.specular), blur: at(1, t.blur), refraction: at(2, t.refraction), translucency: at(3, t.translucency), shadow: at(4, t.shadow),
            light: at(5, t.light), shadow_dist: at(6, t.shadow_dist), shadow_soft: at(7, t.shadow_soft), corner: at(8, t.corner), sharp: at(9, t.sharp),
            colour_clear: clear == ClearStyle::Colour,
            plate: Shape::from_code(at(11, t.plate.code() as f32) as u8).unwrap_or(t.plate),
            bevel: at(12, n.bevel), bevel_width: at(13, n.bevel_width), inner_shadow: at(14, n.inner_shadow), glow: at(15, n.glow),
            rim: at(16, n.rim), sheen: at(17, n.sheen), edge_line: at(18, n.edge_line), lens_width: at(19, n.lens_width), dispersion: at(20, n.dispersion), inner_bend: at(21, n.inner_bend), soft_light: at(22, n.soft_light), edge_width: at(23, n.edge_width), edge_sharp: at(24, n.edge_sharp),
        }
    }

    /// The tuning as a line of numbers.
    pub fn to_text(&self) -> String {
        let v = [
            self.specular, self.blur, self.refraction, self.translucency, self.shadow, self.light, self.shadow_dist, self.shadow_soft, self.corner, self.sharp,
            self.colour_clear as u8 as f32, self.plate.code() as f32, self.bevel, self.bevel_width, self.inner_shadow, self.glow, self.rim, self.sheen,
            self.edge_line, self.lens_width, self.dispersion, self.inner_bend, self.soft_light, self.edge_width, self.edge_sharp,
            self.clear.code() as f32, self.dress as u8 as f32, self.edge_glow, self.hue_mix, self.edge_dark, self.inner_dark, self.plate_edge,
        ];
        v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ") + "\n"
    }

    /// The clear style drawn: the tuning's own ("keeps colours" set in an older way is the Colour style).
    pub fn clear_style(&self) -> ClearStyle {
        if self.colour_clear { ClearStyle::Colour } else { self.clear }
    }

    /// This look of the glass with the choices of `now` that are not the glass's: the plate, the clear looks, the dressing.
    pub fn chosen_over(self, now: &GlassTune) -> GlassTune {
        GlassTune { plate: now.plate, clear: now.clear, colour_clear: now.colour_clear, dress: now.dress, ..self }
    }

    /// The tuning the plate is drawn with.
    pub(super) fn for_plate(&self) -> GlassTune {
        GlassTune { edge_width: self.edge_width * self.plate_edge, ..*self }
    }

    pub(super) fn apply(&self, g: Glass) -> Glass {
        if !g.enabled {
            return g;
        }
        Glass {
            specular: (g.specular * self.specular).clamp(0.0, 2.0),
            blur: (g.blur * self.blur).clamp(0.0, 1.0),
            refraction: (g.refraction * self.refraction).clamp(0.0, 2.0),
            // (an even translucency is taken as it is set: wholly clear is wholly clear with every tuning)
            translucency: if g.even { g.translucency.clamp(0.0, 1.0) } else { (g.translucency * self.translucency).clamp(0.0, 1.0) },
            shadow_amount: (g.shadow_amount * self.shadow).clamp(0.0, 1.0),
            bevel: (g.bevel + self.bevel).clamp(0.0, 1.0),
            bevel_width: (g.bevel_width * self.bevel_width).clamp(0.0, 1.0),
            inner_shadow: (g.inner_shadow + self.inner_shadow).clamp(0.0, 1.0),
            glow: (g.glow + self.glow).clamp(0.0, 1.0),
            ..g
        }
    }

    /// The direction from the glass towards the light.
    pub(super) fn light_toward(&self) -> (f32, f32) {
        let (x, y) = self.light_dir();
        (-x, -y)
    }

    /// The direction the light travels in (pointing from the light to the glass).
    pub(super) fn light_dir(&self) -> (f32, f32) {
        let a = self.light.to_radians();
        (a.cos(), a.sin())
    }
}
