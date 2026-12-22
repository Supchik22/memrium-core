//! A document drawn live in another program: on that program's own graphics card, into a texture there, over what the program
//! has behind it, and only when something changed.
//!
//! ```no_run
//! # fn f(adapter: wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue, scene: wgpu::Texture) -> Result<(), sommerso_engine::Error> {
//! use sommerso_engine::{icondoc::{self, Appearance}, live::{Behind, Live}, Engine, Settings};
//! // (`device` was asked for with `Engine::limits(&adapter)`)
//! let engine = Engine::on_device(Settings::default(), device, queue, adapter.get_info())?;
//! let mut icon = Live::new(&engine, icondoc::load("icon.sommerso".as_ref())?, 256)?;
//! // each frame
//! icon.set_light(200.0);
//! icon.set_look(Appearance::ClearDark);
//! icon.draw(Some(Behind { texture: &scene, at: [40, 60] }))?;
//! let _to_sample = icon.view();
//! # Ok(()) }
//! ```

use crate::engine::Engine;
use crate::error::Error;
use crate::icondoc::{Appearance, IconDoc};
use crate::iconrender::Renderer;

/// What a program has behind an icon: a picture on the card, and where in it the icon's top left corner is (it may hang over
/// the edges). The texture is `Rgba8Unorm` or `Rgba8UnormSrgb`, opaque, and can be copied from.
#[derive(Clone, Copy)]
pub struct Behind<'a> {
    /// the picture
    pub texture: &'a wgpu::Texture,
    /// the icon's corner in it, in pixels
    pub at: [i32; 2],
}

/// Where a renderer's next picture goes instead of the memory.
pub(crate) struct Target {
    pub texture: wgpu::Texture,
    pub behind: Option<(wgpu::Texture, [i32; 2])>,
    /// the card has drawn it there
    pub done: bool,
}

/// One document in a texture of its own, kept up to date by [`Live::draw`].
pub struct Live {
    renderer: Renderer,
    doc: IconDoc,
    look: Appearance,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    changed: bool,
    /// the processor drew it, as the card is not ready for 3D objects yet
    waits: bool,
}

/// The largest side of a live picture.
pub const MOST: u32 = 2048;

impl Live {
    /// `doc` in a picture `side` pixels wide and high. The engine must have a card ([`Engine::on_device`]).
    pub fn new(engine: &Engine, doc: IconDoc, side: u32) -> Result<Live, Error> {
        let (texture, view) = room(engine, side)?;
        Ok(Live { renderer: Renderer::new(engine), doc, look: Appearance::Default, texture, view, changed: true, waits: false })
    }

    /// The picture: sRGB values with straight alpha, for `BlendState::ALPHA_BLENDING`. Drawn over something behind it, it
    /// holds that too. Another one after `set_side`.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The texture `view` is of. Its format is `Rgba8Unorm`; it can be seen as `Rgba8UnormSrgb` and copied from.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// The document.
    pub fn doc(&self) -> &IconDoc {
        &self.doc
    }

    /// The document, to change: it is drawn again.
    pub fn doc_mut(&mut self) -> &mut IconDoc {
        self.changed = true;
        &mut self.doc
    }

    /// The renderer, to change what else a picture hangs on (the tint, the glass): it is drawn again.
    pub fn renderer_mut(&mut self) -> &mut Renderer {
        self.changed = true;
        &mut self.renderer
    }

    /// Which look is drawn.
    pub fn set_look(&mut self, look: Appearance) {
        self.changed |= self.look != look;
        self.look = look;
    }

    /// Where the light on the glass comes from, in degrees (231 is the top left).
    pub fn set_light(&mut self, degrees: f32) {
        self.changed |= self.renderer.tune.light != degrees;
        self.renderer.tune.light = degrees;
    }

    /// The side of the picture in pixels.
    pub fn set_side(&mut self, side: u32) -> Result<(), Error> {
        if self.texture.width() != side {
            (self.texture, self.view) = room(self.renderer.engine(), side)?;
            self.changed = true;
        }
        Ok(())
    }

    /// Whether `draw` would draw something: what is seen of the icon itself is out of date.
    pub fn is_stale(&self) -> bool {
        self.changed || self.waits && self.renderer.engine().traces_on_card()
    }

    /// Draws the picture if something changed since the last time, or if there is something behind it: call it with that
    /// only when what is behind changed too. True: it was drawn. The card is given the work and nothing is waited for; what
    /// the program submits afterwards sees the new picture.
    ///
    /// The first seconds of a document with 3D objects, while the card's driver compiles what those take, the processor
    /// draws it, waited for and without what is behind it.
    pub fn draw(&mut self, behind: Option<Behind<'_>>) -> Result<bool, Error> {
        if !self.is_stale() && behind.is_none() {
            return Ok(false);
        }
        if let Some(b) = &behind {
            let form = b.texture.format().remove_srgb_suffix();
            if form != wgpu::TextureFormat::Rgba8Unorm || !b.texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
                return Err(Error::Unsupported("what is behind a live picture must be an Rgba8 texture that can be copied from".into()));
            }
        }
        if self.waits && !self.changed && !self.renderer.engine().traces_on_card() {
            // (it is there, drawn by the processor: not again for every frame)
            self.renderer.engine().gpu().map(|g| self.renderer.engine().can_trace(g));
            return Ok(false);
        }
        let side = self.texture.width();
        self.renderer.target = Some(Target { texture: self.texture.clone(), behind: behind.map(|b| (b.texture.clone(), b.at)), done: false });
        let img = self.renderer.render(&self.doc, self.look, side);
        let done = self.renderer.target.take().is_some_and(|t| t.done);
        if !done {
            if let Some(g) = self.renderer.engine().gpu() {
                g.fill(&self.texture, &img);
            }
        }
        (self.changed, self.waits) = (false, !done);
        Ok(true)
    }
}

fn room(engine: &Engine, side: u32) -> Result<(wgpu::Texture, wgpu::TextureView), Error> {
    let g = engine.gpu().ok_or_else(|| Error::Unsupported("there is no graphics card to draw live pictures on".into()))?;
    if !(8..=MOST).contains(&side) {
        return Err(Error::Unsupported(format!("a live picture is 8 to {MOST} pixels wide")));
    }
    let texture = g.texture(side);
    let view = texture.create_view(&Default::default());
    Ok((texture, view))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Card, Settings};
    use crate::iconrender::import_svg;

    const ICON: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect x="8" y="8" width="40" height="40" fill="#e03040"/><circle cx="40" cy="40" r="16" fill="#3050f0"/></svg>"##;

    fn far(a: &[u8], b: &[u8]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>() / a.len() as f64
    }

    #[test]
    fn a_live_picture_is_the_one_the_processor_draws_and_only_drawn_when_changed() {
        let engine = Engine::new(Settings { card: Card::Any, ..Settings::default() });
        let doc = import_svg("t", ICON).unwrap();
        // (100: rows that a texture's copy wants padded)
        let Ok(mut live) = Live::new(&engine, doc.clone(), 100) else { return };
        let mut still = Renderer::new(&Engine::on_processor());
        assert!(live.draw(None).unwrap() && !live.draw(None).unwrap());
        for look in Appearance::ALL {
            live.set_look(look);
            live.set_light(120.0);
            live.draw(None).unwrap();
            still.tune.light = 120.0;
            let d = far(&engine.gpu().unwrap().read(live.texture()), still.render(&doc, look, 100).as_raw());
            assert!(d < 0.2, "{look:?}: {d}");
        }
        assert!(!live.is_stale());
    }

    #[test]
    fn what_the_card_keeps_never_shows_in_the_next_picture() {
        let card = || Engine::new(Settings { card: Card::Any, ..Settings::default() });
        let mut doc = import_svg("t", ICON).unwrap();
        let mut two = import_svg("u", &ICON.replace("e03040", "20c060")).unwrap();
        two.nodes[0].props_mut().default.scale = 0.5;
        // (the same layer twice in one place, too: both want the same alphas)
        doc.nodes.extend([two.nodes[0].clone(), two.nodes[0].clone()]);
        (0..doc.nodes.len()).for_each(|k| doc.nodes[k].props_mut().default.glass.enabled = true);
        for side in [100, 300, 600] {
            let kept = card();
            let Ok(mut live) = Live::new(&kept, doc.clone(), side) else { return };
            let last = doc.nodes.len() - 1;
            for step in 0..14 {
                let d = live.doc_mut();
                match step {
                    0..=2 => {}
                    // the top layer moved, and back to where it was
                    3..=5 => d.nodes[last].props_mut().default.offset[0] = 0.05 * (step - 3) as f32,
                    6 => d.nodes[last].props_mut().default.offset[0] = 0.0,
                    // one under it
                    7 | 8 => d.nodes[0].props_mut().default.offset[1] = 0.1 * (step - 7) as f32,
                    9 => d.nodes[last].props_mut().default.glass.bevel_width += 0.3,
                    10 => d.nodes.swap(0, last),
                    _ => live.set_look([Appearance::Dark, Appearance::Default, Appearance::ClearLight][step - 11]),
                }
                live.set_light(20.0 * step as f32);
                live.draw(None).unwrap();
                let (look, now) = (live.look, live.doc().clone());
                // drawn by one that has nothing to go on from
                let new = card();
                let mut fresh = Live::new(&new, now, side).unwrap();
                fresh.set_look(look);
                fresh.set_light(20.0 * step as f32);
                fresh.draw(None).unwrap();
                let (a, b) = (kept.gpu().unwrap().read(live.texture()), new.gpu().unwrap().read(fresh.texture()));
                assert!(a == b, "{side} px, step {step}: {}", far(&a, &b));
            }
        }
    }

    #[test]
    fn the_glass_shows_what_is_behind_also_over_the_edge_of_it() {
        let engine = Engine::new(Settings { card: Card::Any, ..Settings::default() });
        let doc = import_svg("t", ICON).unwrap();
        let Ok(mut live) = Live::new(&engine, doc.clone(), 128) else { return };
        let g = engine.gpu().unwrap();
        let scene = image::RgbaImage::from_fn(300, 300, |x, y| image::Rgba([(x / 2) as u8, (y / 2) as u8, 90, 255]));
        let behind = g.texture(300);
        g.fill(&behind, &scene);
        live.set_look(Appearance::ClearDark);
        let mut still = Renderer::new(&Engine::on_processor());
        for at in [[37, 51], [90, 14]] {
            assert!(live.draw(Some(Behind { texture: &behind, at })).unwrap(), "drawn every time it is asked for");
            still.backdrop = Some(std::sync::Arc::new(image::imageops::crop_imm(&scene, at[0] as u32, at[1] as u32, 128, 128).to_image()));
            let d = far(&g.read(live.texture()), still.render(&doc, Appearance::ClearDark, 128).as_raw());
            assert!(d < 0.4, "at {at:?}: {d}");
        }
        // hanging over a corner, and wholly outside: nothing there, and no complaint
        live.draw(Some(Behind { texture: &behind, at: [-40, 250] })).unwrap();
        let img = g.read(live.texture());
        assert_eq!((img[3], img[(60 + 127 * 128) * 4 + 3]), (0, 0));
        assert_eq!(img[60 * 4 + 3], 255);
        live.draw(Some(Behind { texture: &behind, at: [900, 0] })).unwrap();
    }
}
