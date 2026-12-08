//! Real 3D objects in an icon: a solid is a layer whose drawing holds the description of the object (`data-solid`), and the
//! icon renderer traces rays through it with the picture under it as the ground, so that glass really refracts the plate.
//!
//! The world: x to the right, y up, z to the viewer. An object fits a ball of radius 1; the ground is a plane behind it.

mod mesh;
mod trace;

pub use mesh::{import, outlines};
pub use trace::{render, Ground, Image, Shot, View};

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Form {
    #[default]
    Cube,
    Sphere,
    Torus,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Material {
    #[default]
    Glass,
    Plastic,
    Metal,
    /// frosted glass, jelly: what is behind is blurred and the body glows with its colour
    Jelly,
}

impl Material {
    pub const ALL: [Material; 4] = [Material::Glass, Material::Plastic, Material::Metal, Material::Jelly];

    pub fn label(self) -> &'static str {
        match self {
            Material::Glass => "Glass",
            Material::Plastic => "Plastic",
            Material::Metal => "Metal",
            Material::Jelly => "Jelly",
        }
    }
}

/// A piece added to the object, in its own colour: a box, a ball or a cylinder of size `size` (half its sides) with its
/// middle at `at`, both in the object's own space (before it is turned).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Part {
    pub form: Form,
    pub size: [f32; 3],
    pub at: [f32; 3],
    pub colour: [f32; 3],
    /// how round its edges are (0 .. 1)
    pub bevel: f32,
}

impl Default for Part {
    fn default() -> Part {
        Part { form: Form::Cube, size: [0.2; 3], at: [0.0; 3], colour: [1.0; 3], bevel: 0.2 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Solid {
    pub form: Form,
    pub material: Material,
    pub colour: [f32; 3],
    /// turned about the upright axis, tipped towards the viewer, and rolled; degrees
    pub turn: f32,
    pub tilt: f32,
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
    pub merge: f32,
    pub seed: u32,
    /// the closed outlines of an extruded shape, in -1 .. 1 with y up
    pub rings: Vec<Vec<[f32; 2]>>,
    /// a model's corners and triangles
    pub points: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

impl Default for Solid {
    fn default() -> Solid {
        Solid { form: Form::Cube, material: Material::Glass, colour: [0.82, 0.9, 1.0], turn: 28.0, tilt: 24.0, roll: 0.0, size: [0.62; 3], parts: Vec::new(), depth: 0.35, bevel: 0.3, ior: 1.5, dispersion: 0.4, rough: 0.1, density: 0.35, light: 125.0, fringe: 0.6, count: 4, merge: 0.4, seed: 1, rings: Vec::new(), points: Vec::new(), faces: Vec::new() }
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
        let json = svg[from..to].replace("&quot;", "\"").replace("&lt;", "<").replace("&amp;", "&");
        serde_json::from_str(&json).ok()
    }

    /// Whether a layer's drawing is an object, without reading it.
    pub fn is(svg: &str) -> bool {
        svg.as_bytes().windows(MARK.len()).take(200).any(|w| w == MARK.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ground(n: usize) -> Image {
        // stripes, for the glass to bend
        let mut img = Image::new(n);
        for (i, p) in img.pixels.iter_mut().enumerate() {
            let stripe = (i / n) / (n / 8) % 2 == 0;
            *p = if stripe { [0.9, 0.2, 0.3, 1.0] } else { [0.1, 0.1, 0.12, 1.0] };
        }
        img
    }

    fn view() -> View {
        View { centre: [48.0, 48.0], unit: 34.0, samples: 1, plate: [0.0, 96.0] }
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
    fn a_shape_with_a_hole_keeps_it() {
        let s = Solid { form: Form::Extrude, turn: 0.0, tilt: 0.0, bevel: 0.0, rings: vec![vec![[-0.8, -0.8], [0.8, -0.8], [0.8, 0.8], [-0.8, 0.8]], vec![[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]]], ..Solid::default() };
        let out = render(&s, &Ground::new(&ground(96)), &view()).image;
        assert!(out.pixels[48 * 96 + 48][3] < 0.1, "the hole is empty");
        assert!(out.pixels[48 * 96 + 28][3] > 0.9, "the wall round it is there");
    }
}
