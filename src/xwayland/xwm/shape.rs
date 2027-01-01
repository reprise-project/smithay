//! The visible shape of an X11 window (SHAPE extension). Xwayland hands over the whole picture of a
//! window and only its input shape.

use std::sync::Arc;

use x11rb::{
    connection::Connection as _,
    errors::ReplyOrIdError,
    protocol::{
        shape::SK,
        xfixes::{ConnectionExt as _, FetchRegionReply},
        xproto::{ConnectionExt as _, Rectangle as XRectangle},
    },
    rust_connection::ConnectionError,
    x11_utils::TryParse,
};

use super::{X11Surface, surface::SharedSurfaceState};
use crate::{
    backend::renderer::utils::{SurfaceShape, set_surface_shape},
    utils::{Logical, Rectangle, Size},
};

/// A window of more rectangles is drawn whole.
const MAX_RECTS: usize = 8192;
/// In the extents of a shape: bounds the answer before it is read, as a shape has at most one rectangle
/// for every two of its pixels.
const MAX_PIXELS: u32 = 1 << 24;

#[derive(Debug, Default)]
pub(super) struct Shape {
    rects: SurfaceShape,
    /// The size of the window as it had too many rectangles.
    refused_at: Option<Size<i32, Logical>>,
}

impl X11Surface {
    /// Reads the shape, whose extents are `at` and `size`. `true` when the window shows otherwise now.
    pub(super) fn update_shape(
        &self,
        shaped: bool,
        at: (i16, i16),
        size: (u16, u16),
    ) -> Result<bool, ReplyOrIdError> {
        let refused = {
            let state = self.state.lock().unwrap();
            state.shape.refused_at == Some(state.last_configure.size)
        };
        let small = u32::from(size.0) * u32::from(size.1) <= MAX_PIXELS;
        let conn = self.conn.upgrade().filter(|_| shaped && small && !refused);
        let answer = match conn {
            Some(conn) => {
                let (region, inside) = (conn.generate_id()?, conn.generate_id()?);
                conn.xfixes_create_region_from_window(region, self.window_id(), SK::BOUNDING)?;
                // The shape can have grown since.
                let (x, y, width, height) = (at.0, at.1, size.0, size.1);
                let extents = XRectangle { x, y, width, height };
                conn.xfixes_create_region(inside, &[extents])?;
                conn.xfixes_intersect_region(region, inside, region)?;
                let (answer, geometry) = (
                    conn.xfixes_fetch_region(region)?,
                    conn.get_geometry(self.window_id())?,
                );
                conn.xfixes_destroy_region(region)?;
                conn.xfixes_destroy_region(inside)?;
                answer.raw_reply_unchecked()?.zip(geometry.reply_unchecked()?)
            }
            None => None,
        };
        let many = answer.as_ref().is_some_and(|(a, _)| a.len() > 32 + MAX_RECTS * 8);
        let rects = match answer.filter(|_| !many) {
            Some((answer, geometry)) => {
                // The picture starts at the outer edge of the border, the shape at the inner one. A managed
                // window loses its border before it shows.
                let border = match self.is_override_redirect() {
                    true => i32::from(geometry.border_width),
                    false => 0,
                };
                let (region, _) = FetchRegionReply::try_parse(&answer).map_err(ConnectionError::from)?;
                let rects = region.rectangles.iter().map(|r| {
                    let at = (i32::from(r.x) + border, i32::from(r.y) + border);
                    Rectangle::new(at.into(), (i32::from(r.width), i32::from(r.height)).into())
                });
                Some(rects.collect::<Arc<[_]>>())
            }
            None => None,
        };

        let mut state = self.state.lock().unwrap();
        if many {
            state.shape.refused_at = Some(state.last_configure.size);
        }
        let changed = state.shape.rects != rects;
        state.shape.rects = rects;
        if changed {
            state.show_shape();
        }
        Ok(changed)
    }
}

impl SharedSurfaceState {
    pub(super) fn show_shape(&self) {
        if let Some(surface) = &self.wl_surface {
            set_surface_shape(surface, self.shape.rects.clone());
        }
    }
}
