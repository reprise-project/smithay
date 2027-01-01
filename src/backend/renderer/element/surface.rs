//! Element to render a wayland surface
//!
//! # Why use this implementation
//!
//! The [`WaylandSurfaceRenderElement`] provides an easy way to
//! integrate a [`WlSurface`](wayland_server::protocol::wl_surface::WlSurface) in the smithay rendering pipeline
//!
//! # How to use it
//!
//! [`WaylandSurfaceRenderElement::from_surface`] allows you to obtain a [`WaylandSurfaceRenderElement`] for a single [`WlSurface`](wayland_server::protocol::wl_surface::WlSurface).
//! To retrieve [`WaylandSurfaceRenderElement`]s for a whole surface tree you can use [`render_elements_from_surface_tree`].
//!
//! ```no_run
//! # #[cfg(all(
//! #     feature = "wayland_frontend",
//! #     feature = "backend_egl",
//! #     feature = "use_system_lib"
//! # ))]
//! # use smithay::backend::{
//! #     egl::{self, display::EGLBufferReader},
//! #     renderer::ImportEgl,
//! # };
//! # use smithay::{
//! #     backend::allocator::{Fourcc, dmabuf::Dmabuf},
//! #     backend::renderer::{
//! #         Color32F, DebugFlags, Frame, ImportDma, ImportDmaWl, ImportMem, ImportMemWl, Renderer, Texture,
//! #         TextureFilter, sync::SyncPoint, test::{DummyRenderer, DummyFramebuffer},
//! #     },
//! #     utils::{Buffer, Physical},
//! #     wayland::compositor::SurfaceData,
//! # };
//! use smithay::{
//!     backend::renderer::{
//!         damage::OutputDamageTracker,
//!         element::{
//!             Kind,
//!             surface::{render_elements_from_surface_tree, WaylandSurfaceRenderElement},
//!         },
//!     },
//!     utils::{Point, Rectangle, Size, Transform},
//! };
//! # use wayland_server::{backend::ObjectId, protocol::wl_surface::WlSurface, Resource};
//! # let display = wayland_server::Display::<()>::new().unwrap();
//! # let dh = display.handle();
//! # let surface = WlSurface::from_id(&dh, ObjectId::null()).unwrap();
//!
//! // Initialize a static damage tracked renderer
//! let mut damage_tracker = OutputDamageTracker::new((800, 600), 1.0, Transform::Normal);
//! # let mut renderer = DummyRenderer::default();
//! # let mut framebuffer = DummyFramebuffer;
//!
//! loop {
//!     // Create the render elements from the surface
//!     let location = Point::from((100, 100));
//!     let render_elements: Vec<WaylandSurfaceRenderElement<DummyRenderer>> =
//!         render_elements_from_surface_tree(&mut renderer, &surface, location, 1.0, 1.0, Kind::Unspecified);
//!
//!     // Render the element(s)
//!     damage_tracker
//!         .render_output(&mut renderer, &mut framebuffer, 0, &*render_elements, [0.8, 0.8, 0.9, 1.0])
//!         .expect("failed to render output");
//! }
//! ```

use std::fmt;

use tracing::{instrument, warn};
use wayland_server::protocol::wl_surface;

use crate::{
    backend::renderer::{
        Color32F, Frame, ImportAll, Renderer, Texture,
        utils::{
            Buffer, DamageSet, DamageSnapshot, OpaqueRegions, RendererSurfaceState,
            RendererSurfaceStateUserData, SurfaceShape, SurfaceView,
        },
    },
    utils::{
        Buffer as BufferCoords, Logical, Physical, Point, Rectangle, Scale, Size, Transform,
        user_data::UserDataMap,
    },
    wayland::{
        alpha_modifier::AlphaModifierSurfaceCachedState,
        compositor::{self, SurfaceData, TraversalAction},
    },
};

use super::{CommitCounter, Element, Id, Kind, RenderElement, UnderlyingStorage};

/// Ways to evaluation the [`Kind`] of a surface.
pub enum KindEvaluation {
    /// Static evaluation, which will always return the same [`Kind`]
    Static(Kind),
    /// Dynamic evaluation, which will return a [`Kind`] based on the [`SurfaceData`]
    Dynamic(fn(&SurfaceData) -> Kind),
    /// Dynamic evaluation, which will return a [`Kind`] based on the [`SurfaceData`] and potentially additional captured context.
    Closure(Box<dyn Fn(&SurfaceData) -> Kind>),
}

impl fmt::Debug for KindEvaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KindEvaluation::Static(kind) => kind.fmt(f),
            _ => f.write_str("Kind::<dynamic>"),
        }
    }
}

impl From<Kind> for KindEvaluation {
    fn from(value: Kind) -> Self {
        KindEvaluation::Static(value)
    }
}

impl<F: Fn(&SurfaceData) -> Kind + 'static> From<F> for KindEvaluation {
    fn from(value: F) -> Self {
        KindEvaluation::Closure(Box::new(value))
    }
}

// TODO: specialization
/*
impl From<fn(&SurfaceData) -> Kind> for KindEvaluation {
    fn from(value: fn(&SurfaceData) -> Kind) -> Self {
        KindEvaluation::Dynamic(value)
    }
}
*/

impl KindEvaluation {
    /// Create a `KindEvaluation` from a pure function.
    ///
    /// Using this instead of the `From`-implementation skips boxing
    /// and thus can provide better performance as it is not relying on dynamic dispatching.
    pub fn from_fn(func: fn(&SurfaceData) -> Kind) -> Self {
        KindEvaluation::Dynamic(func)
    }

    /// Evaluates the `Kind` for a given `SurfaceData` struct.
    pub fn eval(&self, data: &SurfaceData) -> Kind {
        match self {
            KindEvaluation::Static(res) => *res,
            KindEvaluation::Dynamic(func) => func(data),
            KindEvaluation::Closure(func) => func(data),
        }
    }
}

/// Retrieve the [`WaylandSurfaceRenderElement`]s for a surface tree
#[instrument(level = "trace", skip(renderer, location, scale, kind))]
#[profiling::function]
pub fn render_elements_from_surface_tree<R, E>(
    renderer: &mut R,
    surface: &wl_surface::WlSurface,
    location: impl Into<Point<i32, Physical>>,
    scale: impl Into<Scale<f64>>,
    alpha: f32,
    kind: impl Into<KindEvaluation>,
) -> Vec<E>
where
    R: Renderer + ImportAll,
    R::TextureId: Clone + 'static,
    E: From<WaylandSurfaceRenderElement<R>>,
{
    let location = location.into().to_f64();
    let scale = scale.into();
    let kind = kind.into();
    let mut surfaces: Vec<E> = Vec::new();

    compositor::with_surface_tree_downward(
        surface,
        location,
        |_, states, location| {
            let mut location = *location;
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                if let Some(view) = data.lock().unwrap().view() {
                    location += view.offset.to_f64().to_physical(scale);
                    TraversalAction::DoChildren(location)
                } else {
                    TraversalAction::SkipChildren
                }
            } else {
                TraversalAction::SkipChildren
            }
        },
        |surface, states, location| {
            let mut location = *location;
            let kind = kind.eval(states);
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                let has_view = if let Some(view) = data.lock().unwrap().view() {
                    location += view.offset.to_f64().to_physical(scale);
                    true
                } else {
                    false
                };

                if has_view {
                    match WaylandSurfaceRenderElement::from_surface(
                        renderer, surface, states, location, alpha, kind,
                    ) {
                        Ok(Some(surface)) => surfaces.push(surface.into()),
                        Ok(None) => {} // surface is not mapped
                        Err(err) => {
                            warn!("Failed to import surface: {}", err);
                        }
                    };
                }
            }
        },
        |_, _, _| true,
    );

    surfaces
}

/// Texture used for the [`WaylandSurfaceRenderElement`]
#[derive(Debug)]
pub enum WaylandSurfaceTexture<R: Renderer> {
    /// A renderer texture
    Texture(R::TextureId),
    /// A solid color
    SolidColor(Color32F),
}

/// A single surface render element
pub struct WaylandSurfaceRenderElement<R: Renderer> {
    id: Id,
    location: Point<f64, Physical>,
    alpha: f32,
    kind: Kind,

    view: SurfaceView,
    buffer: Buffer,
    buffer_scale: i32,
    buffer_transform: Transform,
    buffer_dimensions: Size<i32, BufferCoords>,
    damage: DamageSnapshot<i32, BufferCoords>,
    opaque_regions: OpaqueRegions<i32, Logical>,
    shape: SurfaceShape,
    texture: WaylandSurfaceTexture<R>,
}

impl<R: Renderer> fmt::Debug for WaylandSurfaceRenderElement<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WaylandSurfaceRenderElement")
            .field("id", &self.id)
            .field("location", &self.location)
            .finish()
    }
}

impl<R: Renderer + ImportAll> WaylandSurfaceRenderElement<R> {
    /// Create a render element from a surface
    #[profiling::function]
    pub fn from_surface(
        renderer: &mut R,
        surface: &wl_surface::WlSurface,
        states: &SurfaceData,
        location: Point<f64, Physical>,
        alpha: f32,
        kind: Kind,
    ) -> Result<Option<Self>, R::Error>
    where
        R::TextureId: Clone + 'static,
    {
        let id = Id::from_wayland_resource(surface);
        crate::backend::renderer::utils::import_surface(renderer, states)?;

        let mut alpha_modifier_state = states.cached_state.get::<AlphaModifierSurfaceCachedState>();
        let alpha_multiplier = alpha_modifier_state.current().multiplier_f32().unwrap_or(1.0);

        let Some(data_ref) = states.data_map.get::<RendererSurfaceStateUserData>() else {
            return Ok(None);
        };
        Ok(Self::from_state(
            renderer,
            id,
            location,
            alpha * alpha_multiplier,
            kind,
            &data_ref.lock().unwrap(),
        ))
    }

    fn from_state(
        renderer: &mut R,
        id: Id,
        location: Point<f64, Physical>,
        alpha: f32,
        kind: Kind,
        data: &RendererSurfaceState,
    ) -> Option<Self>
    where
        R::TextureId: Clone + 'static,
    {
        let buffer = data.buffer()?.clone();

        let texture = if let Ok(spb) = crate::wayland::single_pixel_buffer::get_single_pixel_buffer(&buffer) {
            WaylandSurfaceTexture::SolidColor(Color32F::from(spb.rgba32f()))
        } else {
            WaylandSurfaceTexture::Texture(data.texture(renderer.context_id())?.clone())
        };

        Some(Self {
            id,
            location,
            alpha,
            kind,
            view: data.view()?,
            buffer,
            buffer_scale: data.buffer_scale(),
            buffer_transform: data.buffer_transform(),
            buffer_dimensions: data.buffer_dimensions?,
            damage: data.damage.snapshot(),
            opaque_regions: data
                .opaque_regions()
                .map(OpaqueRegions::from_slice)
                .unwrap_or_default(),
            shape: data.shape.clone(),
            texture,
        })
    }

    fn size(&self, scale: impl Into<Scale<f64>>) -> Size<i32, Physical> {
        ((self.view.dst.to_f64().to_physical(scale).to_point() + self.location).to_i32_round()
            - self.location.to_i32_round())
        .to_size()
    }

    /// Get the buffer dimensions in logical coordinates
    pub fn buffer_size(&self) -> Size<i32, Logical> {
        self.buffer_dimensions
            .to_logical(self.buffer_scale, self.buffer_transform)
    }

    /// Get the view into the surface
    pub fn view(&self) -> SurfaceView {
        self.view
    }

    /// Get the buffer texture
    pub fn texture(&self) -> &WaylandSurfaceTexture<R> {
        &self.texture
    }

    /// Get the buffer
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }
}

/// `damage` of a buffer (its dimensions, scale and transform) shown through `view` as `dst_size`
/// physical pixels, relative to the element, with the pixels around it that linear filtering
/// blends it into.
fn damage_on_output(
    damage: &[Rectangle<i32, BufferCoords>],
    (dimensions, buffer_scale, transform): (Size<i32, BufferCoords>, i32, Transform),
    view: &SurfaceView,
    dst_size: Size<i32, Physical>,
    scale: Scale<f64>,
) -> DamageSet<i32, Physical> {
    // We calculate the scale between to rounded surface size and the scaled surface size and use it
    // to scale the damage to the rounded surface size by multiplying the output scale with the
    // result.
    let surface_scale = dst_size.to_f64() / view.dst.to_f64().to_physical(scale);
    let reach = Size::<i32, Physical>::from((
        filter_reach(view.src.size.w * buffer_scale as f64, dst_size.w),
        filter_reach(view.src.size.h * buffer_scale as f64, dst_size.h),
    ));
    // Filtering blends the texel just outside a crop into the surface's edge too.
    let texel = |reach: i32| if reach > 0 { 1.0 / buffer_scale as f64 } else { 0.0 };
    let margin = Size::<f64, Logical>::from((texel(reach.w), texel(reach.h)));
    let src = Rectangle::new(view.src.loc - margin.to_point(), view.src.size + margin + margin);
    damage
        .iter()
        .filter_map(|rect| {
            rect.to_f64()
                // first bring the damage into logical space
                // Note: We use f64 for this as the damage could
                // be not dividable by the buffer scale without
                // a rest
                .to_logical(buffer_scale as f64, transform, &dimensions.to_f64())
                // then crop by the surface view (viewporter for example could define a src rect)
                .intersection(src)
                // move and scale the cropped rect (viewporter could define a dst size)
                .map(|rect| view.rect_to_global(rect).to_i32_up::<i32>())
                // now bring the damage to physical space
                .map(|rect| rect.to_physical_precise_up(surface_scale * scale))
        })
        .filter_map(|mut rect: Rectangle<i32, Physical>| {
            if rect.is_empty() || (reach.w == 0 && reach.h == 0) {
                return Some(rect);
            }
            rect.loc -= reach.to_point();
            rect.size += reach + reach;
            rect.intersection(Rectangle::from_size(dst_size))
        })
        .collect()
}

/// `shape` of a buffer whose part `src` is drawn `dst` large. Each edge goes to the nearest pixel, so
/// that rectangles which touch leave no gap.
fn shape_on_output(
    shape: &[Rectangle<i32, BufferCoords>],
    src: Rectangle<f64, BufferCoords>,
    dst: Size<i32, Physical>,
) -> impl Iterator<Item = Rectangle<i32, Physical>> {
    let scale = Scale::from((dst.w as f64 / src.size.w, dst.h as f64 / src.size.h));
    let at = move |corner: Point<i32, BufferCoords>| {
        let corner = (corner.to_f64() - src.loc).upscale(scale);
        Point::from((corner.x.round() as i32, corner.y.round() as i32))
    };
    shape
        .iter()
        .map(move |rect| Rectangle::from_extremities(at(rect.loc), at(rect.loc + rect.size)))
}

/// How many pixels past its own a texel shows in, with `texels` stretched over `pixels` by linear
/// filtering: it reaches half a texel past its edge, a pixel samples at its centre.
fn filter_reach(texels: f64, pixels: i32) -> i32 {
    // Less of a texel than this changes no 8-bit colour.
    const UNSEEN: f64 = 1.0 / 512.0;
    if texels <= 0.0 {
        return 0;
    }
    let stretch = pixels as f64 / texels;
    ((stretch - 1.0) / 2.0 - UNSEEN).ceil().max(0.0) as i32
}

impl<R: Renderer + ImportAll> Element for WaylandSurfaceRenderElement<R> {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.damage.current_commit()
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        Rectangle::new(self.location.to_i32_round(), self.size(scale))
    }

    fn src(&self) -> Rectangle<f64, BufferCoords> {
        self.view.src.to_buffer(
            self.buffer_scale as f64,
            self.buffer_transform,
            &self.buffer_size().to_f64(),
        )
    }

    fn transform(&self) -> Transform {
        self.buffer_transform
    }

    fn damage_since(&self, scale: Scale<f64>, commit: Option<CommitCounter>) -> DamageSet<i32, Physical> {
        let damage = self
            .damage
            .damage_since(commit)
            .unwrap_or_else(|| DamageSet::from_slice(&[Rectangle::from_size(self.buffer_dimensions)]));
        let buffer = (self.buffer_dimensions, self.buffer_scale, self.buffer_transform);
        damage_on_output(&damage, buffer, &self.view, self.size(scale), scale)
    }

    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        if self.alpha < 1.0 {
            return OpaqueRegions::default();
        }

        self.opaque_regions
            .iter()
            .map(|r| {
                let loc = r.loc.to_physical_precise_round(scale);
                let size = ((r.size.to_f64().to_physical(scale).to_point() + self.location).to_i32_round()
                    - self.location.to_i32_round())
                .to_size();
                Rectangle::new(loc, size)
            })
            .collect::<OpaqueRegions<_, _>>()
    }

    fn alpha(&self) -> f32 {
        self.alpha
    }

    fn kind(&self) -> Kind {
        self.kind
    }
}

impl<R> RenderElement<R> for WaylandSurfaceRenderElement<R>
where
    R: Renderer + ImportAll,
    R::TextureId: Texture + 'static,
{
    #[inline]
    fn underlying_storage(&self, _renderer: &mut R) -> Option<UnderlyingStorage<'_>> {
        Some(UnderlyingStorage::Wayland(&self.buffer))
    }

    #[instrument(level = "trace", skip(frame))]
    #[profiling::function]
    fn draw(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, BufferCoords>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), R::Error> {
        let shown: Vec<_>;
        let damage = match &self.shape {
            Some(shape) => {
                shown = shape_on_output(shape, src, dst.size)
                    .flat_map(|rect| damage.iter().filter_map(move |damage| damage.intersection(rect)))
                    .collect();
                &shown[..]
            }
            None => damage,
        };
        match self.texture {
            WaylandSurfaceTexture::Texture(ref texture) => frame.render_texture_from_to(
                texture,
                src,
                dst,
                damage,
                opaque_regions,
                self.buffer_transform,
                self.alpha,
            ),
            WaylandSurfaceTexture::SolidColor(color) => frame.draw_solid(dst, damage, color * self.alpha),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The damage of texels (10, 6) 4x2 in a buffer of `dimensions` at `buffer_scale`, shown whole
    /// as `dst` on an output of `scale`.
    fn shown(
        dimensions: (i32, i32),
        buffer_scale: i32,
        transform: Transform,
        dst: (i32, i32),
        scale: f64,
    ) -> Vec<Rectangle<i32, Physical>> {
        let dimensions = Size::<i32, BufferCoords>::from(dimensions);
        let view = SurfaceView {
            src: Rectangle::from_size(dimensions.to_logical(buffer_scale, transform).to_f64()),
            dst: dst.into(),
            offset: (0, 0).into(),
        };
        let size = view.dst.to_f64().to_physical(scale).to_i32_round();
        let damage = [Rectangle::new((10, 6).into(), (4, 2).into())];
        let buffer = (dimensions, buffer_scale, transform);
        damage_on_output(&damage, buffer, &view, size, scale.into()).to_vec()
    }

    fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Physical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    #[test]
    fn rectangles_of_a_shape_that_touch_leave_no_gap_and_none_overlap() {
        let row = |y: i32, w: i32| Rectangle::new((0, y).into(), (w, 1).into());
        let shape = [row(0, 3), row(1, 5), row(2, 4)];
        let shown = |src: (f64, f64, f64, f64), dst: (i32, i32)| {
            let src = Rectangle::new((src.0, src.1).into(), (src.2, src.3).into());
            shape_on_output(&shape, src, dst.into()).collect::<Vec<_>>()
        };
        let whole = (0.0, 0.0, 8.0, 4.0);
        assert_eq!(
            shown(whole, (8, 4)),
            [rect(0, 0, 3, 1), rect(0, 1, 5, 1), rect(0, 2, 4, 1)]
        );
        assert_eq!(
            shown(whole, (10, 5)),
            [rect(0, 0, 4, 1), rect(0, 1, 6, 2), rect(0, 3, 5, 1)]
        );
        assert_eq!(
            shown(whole, (12, 6)),
            [rect(0, 0, 5, 2), rect(0, 2, 8, 1), rect(0, 3, 6, 2)]
        );
        // A crop of the buffer, drawn twice as large.
        assert_eq!(
            shown((2.0, 1.0, 6.0, 3.0), (12, 6)),
            [rect(-4, -2, 6, 2), rect(-4, 0, 10, 2), rect(-4, 2, 8, 2)]
        );
    }

    #[test]
    fn damage_of_a_buffer_shown_pixel_for_pixel_stays_its_own() {
        let n = Transform::Normal;
        assert_eq!(shown((100, 50), 1, n, (100, 50), 1.0), [rect(10, 6, 4, 2)]);
        assert_eq!(shown((100, 50), 2, n, (50, 25), 2.0), [rect(10, 6, 4, 2)]);
        // A viewport that sizes a buffer drawn for the output's scale.
        assert_eq!(shown((200, 100), 1, n, (100, 50), 2.0), [rect(10, 6, 4, 2)]);
        // Logical pixels of 1.5 device pixels round it out, no more.
        assert_eq!(shown((150, 75), 1, n, (100, 50), 1.5), [rect(9, 6, 6, 3)]);
    }

    #[test]
    fn damage_of_a_stretched_buffer_takes_the_pixels_filtering_blends_it_into() {
        let n = Transform::Normal;
        assert_eq!(shown((100, 50), 1, n, (100, 50), 2.0), [rect(19, 11, 10, 6)]);
        assert_eq!(shown((100, 50), 1, n, (100, 50), 1.5), [rect(14, 8, 8, 5)]);
        // At 4 a texel shows in the second pixel past its edge too.
        assert_eq!(shown((100, 50), 1, n, (100, 50), 4.0), [rect(38, 22, 20, 12)]);
    }

    #[test]
    fn a_buffer_stretched_one_way_grows_its_damage_that_way_alone() {
        let n = Transform::Normal;
        assert_eq!(shown((100, 50), 1, n, (200, 50), 1.0), [rect(19, 6, 10, 2)]);
        let turned = shown((100, 50), 1, Transform::_90, (50, 200), 1.0);
        let [r] = turned[..] else {
            panic!("one rectangle, not {turned:?}")
        };
        assert_eq!((r.size.w, r.size.h), (2, 10));
    }

    #[test]
    fn grown_damage_ends_at_the_surface() {
        let size = Size::<i32, BufferCoords>::from((20, 10));
        let view = SurfaceView {
            src: Rectangle::from_size((20.0, 10.0).into()),
            dst: (20, 10).into(),
            offset: (0, 0).into(),
        };
        let whole = damage_on_output(
            &[Rectangle::from_size(size)],
            (size, 1, Transform::Normal),
            &view,
            (40, 20).into(),
            2.0.into(),
        );
        assert_eq!(whole.to_vec(), [rect(0, 0, 40, 20)]);
    }

    #[test]
    fn damage_beside_a_stretched_crop_takes_the_edge_it_blends_into() {
        let beside = |x: i32, src_x: f64, dst: (i32, i32)| {
            let view = SurfaceView {
                src: Rectangle::new((src_x, 0.0).into(), (20.0, 10.0).into()),
                dst: (20, 10).into(),
                offset: (0, 0).into(),
            };
            damage_on_output(
                &[Rectangle::new((x, 4).into(), (1, 1).into())],
                ((100, 10).into(), 1, Transform::Normal),
                &view,
                dst.into(),
                (dst.0 as f64 / 20.0).into(),
            )
            .to_vec()
        };
        assert_eq!(beside(29, 30.0, (40, 20)), [rect(0, 7, 1, 4)], "left of it");
        assert_eq!(beside(50, 30.0, (40, 20)), [rect(39, 7, 1, 4)], "right of it");
        assert_eq!(beside(28, 30.0, (40, 20)), [], "two texels off shows nowhere");
        assert_eq!(
            beside(29, 30.0, (20, 10)),
            [],
            "nor does any beside a crop shown 1:1"
        );
    }

    #[test]
    fn a_shrunk_buffer_reaches_no_further() {
        assert_eq!(filter_reach(200.0, 100), 0);
        assert_eq!(filter_reach(152.0, 152), 0);
        assert_eq!(filter_reach(151.0, 152), 1);
        assert_eq!(filter_reach(0.0, 10), 0);
    }
}
