//! Small float vectors for kernels: `V3` is `vec3<f32>` on the graphics card, with the same operators and methods.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

macro_rules! vector {
    ($name:ident, $make:ident, $($f:ident),+) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        #[repr(C)]
        pub struct $name { $(pub $f: f32),+ }

        // (only floats, laid out as written: any bytes are a vector)
        unsafe impl bytemuck::Zeroable for $name {}
        unsafe impl bytemuck::Pod for $name {}

        pub fn $make($($f: f32),+) -> $name { $name { $($f),+ } }

        impl $name {
            pub fn new($($f: f32),+) -> $name { $name { $($f),+ } }
            pub fn splat(v: f32) -> $name { $name { $($f: v),+ } }
            pub fn dot(self, o: $name) -> f32 { 0.0 $(+ self.$f * o.$f)+ }
            pub fn length(self) -> f32 { self.dot(self).sqrt() }
            pub fn distance(self, o: $name) -> f32 { (self - o).length() }
            /// As WGSL's `normalize`: the zero vector gives no number (NaN), as it does on the card.
            pub fn normalize(self) -> $name { self * (1.0 / self.length()) }
            pub fn min(self, o: $name) -> $name { $name { $($f: self.$f.min(o.$f)),+ } }
            pub fn max(self, o: $name) -> $name { $name { $($f: self.$f.max(o.$f)),+ } }
            pub fn abs(self) -> $name { $name { $($f: self.$f.abs()),+ } }
            pub fn floor(self) -> $name { $name { $($f: self.$f.floor()),+ } }
            pub fn sqrt(self) -> $name { $name { $($f: self.$f.sqrt()),+ } }
            pub fn clamp(self, lo: $name, hi: $name) -> $name { self.max(lo).min(hi) }
            /// `mix(a, b, t)` of WGSL.
            pub fn mix(self, o: $name, t: f32) -> $name { self * (1.0 - t) + o * t }
        }

        impl Add for $name { type Output = $name; fn add(self, o: $name) -> $name { $name { $($f: self.$f + o.$f),+ } } }
        impl Sub for $name { type Output = $name; fn sub(self, o: $name) -> $name { $name { $($f: self.$f - o.$f),+ } } }
        impl Mul for $name { type Output = $name; fn mul(self, o: $name) -> $name { $name { $($f: self.$f * o.$f),+ } } }
        impl Div for $name { type Output = $name; fn div(self, o: $name) -> $name { $name { $($f: self.$f / o.$f),+ } } }
        impl Mul<f32> for $name { type Output = $name; fn mul(self, k: f32) -> $name { $name { $($f: self.$f * k),+ } } }
        impl Mul<$name> for f32 { type Output = $name; fn mul(self, v: $name) -> $name { v * self } }
        impl Div<f32> for $name { type Output = $name; fn div(self, k: f32) -> $name { $name { $($f: self.$f / k),+ } } }
        impl Neg for $name { type Output = $name; fn neg(self) -> $name { $name { $($f: -self.$f),+ } } }
        impl AddAssign for $name { fn add_assign(&mut self, o: $name) { *self = *self + o; } }
        impl SubAssign for $name { fn sub_assign(&mut self, o: $name) { *self = *self - o; } }
        impl MulAssign for $name { fn mul_assign(&mut self, o: $name) { *self = *self * o; } }
        impl MulAssign<f32> for $name { fn mul_assign(&mut self, k: f32) { *self = *self * k; } }
        impl DivAssign<f32> for $name { fn div_assign(&mut self, k: f32) { *self = *self / k; } }
    };
}

vector!(V2, v2, x, y);
vector!(V3, v3, x, y, z);
vector!(V4, v4, x, y, z, w);

impl V3 {
    pub fn cross(self, o: V3) -> V3 {
        V3 { x: self.y * o.z - self.z * o.y, y: self.z * o.x - self.x * o.z, z: self.x * o.y - self.y * o.x }
    }
}
