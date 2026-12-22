//! Real 3D objects in an icon: a solid is a layer whose drawing holds the description of the object (`data-solid`), and the
//! icon renderer traces rays through it with the picture under it as the ground, so that glass really refracts the plate.
//!
//! The world: x to the right, y up, z to the viewer. An object fits a ball of radius 1; the ground is a plane behind it.

mod mesh;
mod kernel;
mod trace;

pub use mesh::{import, outlines};
pub(crate) use kernel::kernel as kernels;
pub(crate) use trace::{plan, soft_radius, Flat, Plan, Points, Studio, Tree};
pub use trace::{render, touch, Ground, Image, Shot, View};

use crate::engine::Shelf;
use serde::{Deserialize, Serialize};

/// What an object is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Form {
    /// a rounded cube
    #[default]
    Cube,
    /// a ball
    Sphere,
    /// a ring
    Torus,
    /// a rounded cylinder
    Cylinder,
    /// a cut gem
    Gem,
    /// a five-pointed star with a ridge to every tip, raised to a point in the middle of both faces
    Star,
    /// a rounded square plate
    Slab,
    /// soft balls that run into each other
    Blobs,
    /// the outlines of a drawing, given thickness (`Solid::rings`)
    Extrude,
    /// a model read from a file (`Solid::points`, `Solid::faces`)
    Model,
}

impl Form {
    /// The forms that can be added as they are.
    pub const BUILT_IN: [Form; 8] = [Form::Cube, Form::Sphere, Form::Torus, Form::Cylinder, Form::Gem, Form::Star, Form::Slab, Form::Blobs];

    /// The name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            Form::Cube => "Cube",
            Form::Sphere => "Sphere",
            Form::Torus => "Torus",
            Form::Cylinder => "Cylinder",
            Form::Gem => "Gem",
            Form::Star => "Star",
            Form::Slab => "Slab",
            Form::Blobs => "Soft blobs",
            Form::Extrude => "Extruded shape",
            Form::Model => "Model",
        }
    }
}

/// What an object is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Material {
    /// frosted glass, as the flat glass layers are drawn
    #[default]
    Glass,
    /// plastic with a soft gloss
    Plastic,
    /// polished metal
    Metal,
    /// frosted glass, jelly: what is behind is blurred and the body glows with its colour
    Jelly,
    /// real clear glass: the rays are bent where they go in and out (Snell), part of the light is mirrored (more at a
    /// glancing angle, Fresnel, and all of it past the critical angle), and the glass takes its colour by how far the light
    /// goes through it. What is held in it (`Solid::inside`) is seen through it, squeezed at its edges.
    Crystal,
}

impl Material {
    /// All of them, as they are offered.
    pub const ALL: [Material; 5] = [Material::Glass, Material::Crystal, Material::Plastic, Material::Metal, Material::Jelly];

    /// whether light goes through it
    pub fn clear(self) -> bool {
        matches!(self, Material::Glass | Material::Jelly | Material::Crystal)
    }

    /// The name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            Material::Glass => "Glass",
            Material::Plastic => "Plastic",
            Material::Metal => "Metal",
            Material::Jelly => "Jelly",
            Material::Crystal => "Clear glass",
        }
    }
}

/// A piece added to the object, in its own colour: a box, a ball or a cylinder of size `size` (half its sides) with its
/// middle at `at`, both in the object's own space (before it is turned).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Part {
    /// its form
    pub form: Form,
    /// its size across, up and deep
    pub size: [f32; 3],
    /// where its middle is
    pub at: [f32; 3],
    /// its colour
    pub colour: [f32; 3],
    /// how round its edges are (0 .. 1)
    pub bevel: f32,
}

impl Default for Part {
    fn default() -> Part {
        Part { form: Form::Cube, size: [0.2; 3], at: [0.0; 3], colour: [1.0; 3], bevel: 0.2 }
    }
}

/// An object, as a layer keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Solid {
    /// its form
    pub form: Form,
    /// what it is made of
    pub material: Material,
    /// its colour
    pub colour: [f32; 3],
    /// turned about the upright axis, tipped towards the viewer, and rolled; degrees
    pub turn: f32,
    /// tipped towards the viewer, in degrees
    pub tilt: f32,
    /// rolled in the plane of the picture, in degrees
    pub roll: f32,
    /// how far a box reaches along x, y and z (half its sides; a cube is 0.62 every way)
    pub size: [f32; 3],
    /// pieces in other colours, built into the object (the tape of a parcel, the label of a record)
    pub parts: Vec<Part>,
    /// thickness of a slab, a star or an extruded shape (0.05 .. 1)
    pub depth: f32,
    /// how round the edges are (0 .. 1)
    pub bevel: f32,
    /// index of refraction (1 .. 2.4)
    pub ior: f32,
    /// how far the colours part in the glass (0 .. 1)
    pub dispersion: f32,
    /// how rough the surface is (0 .. 1)
    pub rough: f32,
    /// how strongly the colour takes the light that goes through (0 .. 1)
    pub density: f32,
    /// where the main light comes from, degrees round the view (0 is the right, 90 above)
    pub light: f32,
    /// the red and blue edge round the object and the parting of its shadow, as all the glass of the desktop has (0 .. 1)
    pub fringe: f32,
    /// soft blobs: how many, how much they run together, and which arrangement
    pub count: u32,
    /// how far blobs run into each other
    pub merge: f32,
    /// which of the many arrangements of the blobs
    pub seed: u32,
    /// the closed outlines of an extruded shape, in -1 .. 1 with y up
    pub rings: Vec<Vec<[f32; 2]>>,
    /// a model's corners and triangles
    pub points: Vec<[f32; 3]>,
    /// the triangles of a model, by the numbers of their points
    pub faces: Vec<[u32; 3]>,
    /// clear glass only: how cloudy it is inside, as ice or milk glass is (0 .. 1): the light it lets through is turned
    /// to a cold white by the way it goes inside
    pub haze: f32,
    /// what it is called in the list of what a glass holds (empty: its material and form)
    pub name: String,
    /// moved by this and made this many times bigger, in its own space (for an object held in another: where in it)
    pub at: [f32; 3],
    /// its size in the object that holds it
    pub scale: f32,
    /// an object held in another is turned in it by this (turn, tilt, roll in degrees, as the object's own are), about its
    /// middle; the holder turns everything with it on top of that
    pub spin: [f32; 3],
    /// objects held in this one (the paint in a jar, a ribbon in a marble, pencils in a glass), each of its own material
    /// and colour, in this object's space: they turn with it and are traced with it in one scene, so that glass shows them
    /// bent and one hides what it covers of another. (Their own turn, tilt and roll are not used; nor their `inside`.)
    pub inside: Vec<Solid>,
    /// drops of water on the surface: the place (x, y, z), the way the surface faces there (x, y, z) and the radius
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub drops: Vec<[f32; 7]>,
}

/// The most drops on an object, and the largest.
const DROPS: usize = 600;
const DROP_MOST: f32 = 0.13;

impl Default for Solid {
    fn default() -> Solid {
        Solid { form: Form::Cube, material: Material::Glass, colour: [0.82, 0.9, 1.0], turn: 28.0, tilt: 24.0, roll: 0.0, size: [0.62; 3], parts: Vec::new(), depth: 0.35, bevel: 0.3, ior: 1.5, dispersion: 0.4, rough: 0.1, density: 0.35, light: 125.0, fringe: 0.6, count: 4, merge: 0.4, seed: 1, rings: Vec::new(), points: Vec::new(), faces: Vec::new(), haze: 0.0, name: String::new(), at: [0.0; 3], scale: 1.0, spin: [0.0; 3], inside: Vec::new(), drops: Vec::new() }
    }
}

const MARK: &str = "data-solid=\"";

impl Solid {
    /// A new object of a built-in form, looked at from where it reads well.
    pub fn of(form: Form) -> Solid {
        let d = Solid { form, ..Solid::default() };
        match form {
            Form::Sphere => Solid { turn: 0.0, tilt: 0.0, ..d },
            Form::Torus => Solid { turn: 20.0, tilt: -35.0, ..d },
            Form::Gem => Solid { turn: 12.0, tilt: 28.0, bevel: 0.0, ior: 2.0, dispersion: 0.7, ..d },
            // (seen from the front and thin, as the flat icons are: the volume only in the rounded edge)
            Form::Star => Solid { turn: 0.0, tilt: 4.0, depth: 0.16, bevel: 0.85, dispersion: 0.8, ..d },
            Form::Extrude => Solid { turn: 0.0, tilt: 4.0, depth: 0.16, bevel: 0.85, ..d },
            // (45 degrees round and well tipped: seen as the isometric plates are)
            Form::Slab => Solid { turn: 0.0, tilt: -55.0, roll: 45.0, depth: 0.2, bevel: 0.5, ..d },
            Form::Blobs => Solid { turn: 0.0, tilt: 0.0, ..d },
            _ => d,
        }
    }

    /// The layer's drawing that holds this object (a plain round for a build that knows nothing of solids).
    pub fn to_svg(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_default().replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;");
        format!("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 512 512\" {MARK}{json}\"><circle cx=\"256\" cy=\"256\" r=\"220\" fill=\"#9db4d8\"/></svg>")
    }

    /// The object a layer's drawing holds, if it is one.
    pub fn from_svg(svg: &str) -> Option<Solid> {
        let head = &svg[..svg.len().min(200)];
        let from = head.find(MARK)? + MARK.len();
        let to = from + svg[from..].find('"')?;
        // (the last ones read are kept: the editor asks for the same object several times a frame, and one with many points
        // takes milliseconds to read)
        // The one memory all engines share: it holds nothing but texts as they were read.
        static READ: Shelf<String, Solid> = Shelf::new(12);
        let json = &svg[from..to];
        if let Some(s) = READ.find(|k| k == json) {
            return Some(s);
        }
        let s: Solid = serde_json::from_str(&json.replace("&quot;", "\"").replace("&lt;", "<").replace("&amp;", "&")).ok()?;
        READ.put(json.to_string(), s.clone());
        Some(s)
    }

    /// A drop of water of radius `r` lands at `at`, where the surface faces `up`. On another drop it runs into it, as water
    /// does. False when there is no more room.
    pub fn wet(&mut self, at: [f32; 3], up: [f32; 3], r: f32) -> bool {
        let r = r.clamp(0.004, DROP_MOST);
        let near = |d: &[f32; 7]| (0..3).map(|k| (d[k] - at[k]).powi(2)).sum::<f32>().sqrt();
        if let Some(d) = self.drops.iter_mut().find(|d| near(d) < d[6].max(r) * 1.05) {
            // (the larger one stays where it is, and takes the water of both)
            let both = (d[6].powi(3) + r.powi(3)).cbrt().min(DROP_MOST);
            if r > d[6] {
                *d = [at[0], at[1], at[2], up[0], up[1], up[2], both];
            } else {
                d[6] = both;
            }
            return true;
        }
        if self.drops.len() >= DROPS {
            return false;
        }
        self.drops.push([at[0], at[1], at[2], up[0], up[1], up[2], r].map(|v| (v * 1e4).round() / 1e4));
        true
    }

    /// The drops within `reach` of `at` wiped off.
    pub fn wipe(&mut self, at: [f32; 3], reach: f32) {
        self.drops.retain(|d| (0..3).map(|k| (d[k] - at[k]).powi(2)).sum::<f32>().sqrt() > reach);
    }

    /// What it is called in the list of what a glass holds.
    pub fn label(&self) -> String {
        if !self.name.is_empty() {
            return self.name.clone();
        }
        format!("{} {}", self.material.label(), self.form.label().to_lowercase())
    }

    /// A new object to put inside another: small, in the middle of it.
    pub fn held(form: Form) -> Solid {
        let mut s = Solid { material: Material::Plastic, colour: [1.0, 0.3, 0.35], scale: 0.4, ..Solid::of(form) };
        (s.turn, s.tilt, s.roll) = (0.0, 0.0, 0.0);
        s
    }

    /// Whether a layer's drawing is an object, without reading it.
    pub fn is(svg: &str) -> bool {
        svg.as_bytes().windows(MARK.len()).take(200).any(|w| w == MARK.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(s: &Solid, ground: &Ground, view: &View) -> Shot {
        super::render(&crate::Engine::on_processor(), s, ground, view, &|| false)
    }

    fn ground(n: usize) -> Image {
        // stripes, for the glass to bend
        let mut img = Image::new(n);
        for (i, p) in img.pixels.iter_mut().enumerate() {
            let stripe = ((i / n) / (n / 8)).is_multiple_of(2);
            *p = if stripe { [0.9, 0.2, 0.3, 1.0] } else { [0.1, 0.1, 0.12, 1.0] };
        }
        img
    }

    fn view() -> View {
        View { centre: [48.0, 48.0], unit: 34.0, samples: 1, plate: [0.0, 96.0], card: false, shadow: true }
    }

    #[test]
    fn an_object_is_kept_in_the_drawing_of_its_layer() {
        let s = Solid { form: Form::Model, points: vec![[0.0, 0.5, 1.0]; 3], faces: vec![[0, 1, 2]], ..Solid::default() };
        let svg = s.to_svg();
        assert!(Solid::is(&svg));
        assert_eq!(Solid::from_svg(&svg), Some(s));
        assert!(!Solid::is("<svg/>"));
        assert!(crate::svgedit::rasterize(&svg, 32).is_some(), "still a drawing");
    }

    #[test]
    fn every_form_and_material_is_drawn_and_glass_bends_the_ground() {
        let g = ground(96);
        let square = vec![vec![[-0.7, -0.7], [0.7, -0.7], [0.7, 0.7], [-0.7, 0.7]], vec![[-0.25, -0.25], [-0.25, 0.25], [0.25, 0.25], [0.25, -0.25]]];
        for form in Form::BUILT_IN.into_iter().chain([Form::Extrude]) {
            let mut s = Solid::of(form);
            s.rings = square.clone();
            let out = render(&s, &Ground::new(&g), &view()).image;
            let covered = out.pixels.iter().filter(|p| p[3] > 0.5).count();
            assert!(covered > 500, "{form:?} covers only {covered}");
        }
        for material in Material::ALL {
            let s = Solid { material, ..Solid::of(Form::Cube) };
            let out = render(&s, &Ground::new(&g), &view()).image;
            assert!(out.pixels[48 * 96 + 48][3] > 0.9, "{material:?}");
        }
        let flat = Solid { ior: 1.0, dispersion: 0.0, ..Solid::of(Form::Cube) };
        let bent = Solid { ior: 1.7, ..flat.clone() };
        assert!(render(&flat, &Ground::new(&g), &view()).image.pixels != render(&bent, &Ground::new(&g), &view()).image.pixels);
    }

    #[test]
    fn a_held_object_is_moved_and_sized_in_the_glass_and_kept_in_the_drawing() {
        let g = ground(96);
        let at = |img: &Image, x: usize, y: usize| img.pixels[y * 96 + x];
        let glass = Solid { material: Material::Crystal, colour: [1.0; 3], density: 0.0, dispersion: 0.0, fringe: 0.0, turn: 0.0, tilt: 0.0, ..Solid::of(Form::Cube) };
        let green = Solid { colour: [0.1, 0.9, 0.2], at: [0.3, 0.0, 0.0], ..Solid::held(Form::Sphere) };
        let jar = Solid { inside: vec![green.clone()], ..glass.clone() };
        let out = render(&jar, &Ground::new(&g), &view()).image;
        let right = at(&out, 61, 48);
        assert!(right[1] > right[0] + 0.2, "moved right, the green ball is seen there: {right:?}");
        let left = at(&out, 30, 48);
        assert!(left[1] < left[0] + 0.1 || left[1] < 0.5, "and not on the left: {left:?}");
        // a long bar lying across, held, stands up when it is rolled a quarter round in the glass
        let bar = Solid { colour: [0.1, 0.9, 0.2], size: [0.9, 0.12, 0.12], scale: 1.0, ..Solid::held(Form::Cube) };
        let shows = |s: &Solid, x: usize, y: usize| { let p = at(&render(&Solid { inside: vec![s.clone()], ..glass.clone() }, &Ground::new(&g), &view()).image, x, y); p[1] > p[0] + 0.2 };
        assert!(shows(&bar, 62, 48) && !shows(&bar, 48, 36), "lying across");
        let stood = Solid { spin: [0.0, 0.0, 90.0], ..bar };
        assert!(shows(&stood, 48, 36) && !shows(&stood, 62, 48), "stood up");
        let svg = jar.to_svg();
        assert_eq!(Solid::from_svg(&svg).map(|s| s.inside[0].at), Some([0.3, 0.0, 0.0]));
        assert_eq!(green.label(), "Plastic sphere");
        // a drawing from before these settings opens at its size
        assert_eq!(serde_json::from_str::<Solid>("{\"form\":\"Cube\"}").unwrap().scale, 1.0);
    }

    #[test]
    fn clear_glass_shows_what_it_holds_and_the_plate_sharp() {
        let g = ground(96);
        let at = |img: &Image, x: usize, y: usize| img.pixels[y * 96 + x];
        // an empty clear ball over the stripes: its middle shows the ground under it (a stripe colour, not frosted milk)
        let ball = Solid { material: Material::Crystal, colour: [1.0; 3], density: 0.0, dispersion: 0.0, fringe: 0.0, ..Solid::of(Form::Sphere) };
        let out = render(&ball, &Ground::new(&g), &view()).image;
        let mid = at(&out, 48, 48);
        let (red, dark) = ((mid[0] - 0.9).abs() + (mid[1] - 0.2).abs(), (mid[0] - 0.1).abs() + (mid[1] - 0.1).abs());
        assert!(red.min(dark) < 0.25, "the middle of a clear ball is the ground seen through it: {mid:?}");
        // with a green ball held in it, the green is seen through the glass
        let held = Solid { material: Material::Plastic, colour: [0.1, 0.9, 0.2], ..Solid::of(Form::Sphere) };
        let held = Solid { points: Vec::new(), ..held };
        let small = Solid { form: Form::Cube, size: [0.3; 3], ..held };
        let jar = Solid { inside: vec![small], ..ball.clone() };
        let out = render(&jar, &Ground::new(&g), &view()).image;
        let p = at(&out, 48, 48);
        assert!(p[1] > p[0] + 0.2 && p[1] > p[2] + 0.2, "the green cube inside shows through: {p:?}");
        // a deep colour of glass takes the light by how far it goes through
        let tinted = Solid { colour: [1.0, 0.1, 0.1], density: 1.0, ..ball };
        let out = render(&tinted, &Ground::new(&g), &view()).image;
        let p = at(&out, 48, 48);
        assert!(p[0] > p[1] * 1.5, "red glass is red: {p:?}");
    }

    #[test]
    fn a_shape_with_a_hole_keeps_it() {
        let s = Solid { form: Form::Extrude, turn: 0.0, tilt: 0.0, bevel: 0.0, rings: vec![vec![[-0.8, -0.8], [0.8, -0.8], [0.8, 0.8], [-0.8, 0.8]], vec![[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]]], ..Solid::default() };
        let out = render(&s, &Ground::new(&ground(96)), &view()).image;
        assert!(out.pixels[48 * 96 + 48][3] < 0.1, "the hole is empty");
        assert!(out.pixels[48 * 96 + 28][3] > 0.9, "the wall round it is there");
    }
}
