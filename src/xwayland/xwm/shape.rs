//! The visible shape of an X11 window (SHAPE extension). Xwayland hands over the whole picture of a
//! window and only its input shape.

use std::sync::Arc;

use x11rb::{
    connection::Connection as _,
    errors::ReplyOrIdError,
    protocol::{
        shape::{ConnectionExt as _, SK, SO},
        xfixes::{ConnectionExt as _, FetchRegionReply},
        xproto::Rectangle as XRectangle,
    },
    rust_connection::ConnectionError,
    x11_utils::TryParse,
};

use super::{X11Surface, surface::SharedSurfaceState};
use crate::{
    backend::renderer::utils::set_surface_shape,
    utils::{Rectangle, x11rb::ServerGrabs},
};

/// A window of more rectangles is drawn whole.
const MAX_RECTS: usize = 8192;
/// In the extents of a shape: bounds the answer before it is read, as a shape has at most one rectangle
/// for every two of its pixels.
const MAX_PIXELS: u32 = 1 << 24;
/// After so many answers with too many rectangles no shape is read any more, of any window: each can
/// keep the event loop waiting for a good part of a second.
const MAX_REFUSED: u8 = 8;

impl X11Surface {
    /// Reads the shape, whose extents are `at` and `size`. `true` when the window shows otherwise now.
    pub(super) fn update_shape(
        &self,
        grabs: &Arc<ServerGrabs>,
        refused: &mut u8,
        shaped: bool,
        at: (i16, i16),
        size: (u16, u16),
    ) -> Result<bool, ReplyOrIdError> {
        let small = u32::from(size.0) * u32::from(size.1) <= MAX_PIXELS;
        let read = shaped && small && *refused < MAX_REFUSED;
        let answer = match self.conn.upgrade().filter(|_| read) {
            Some(conn) => {
                // Else the server serves other clients between the pieces of a large answer.
                let _grab = grabs.grab()?;
                let (region, inside) = (conn.generate_id()?, conn.generate_id()?);
                conn.xfixes_create_region_from_window(region, self.window_id(), SK::BOUNDING)?;
                // The shape can have grown since.
                let (x, y, width, height) = (at.0, at.1, size.0, size.1);
                let extents = XRectangle { x, y, width, height };
                conn.xfixes_create_region(inside, &[extents])?;
                conn.xfixes_intersect_region(region, inside, region)?;
                let answer = conn.xfixes_fetch_region(region)?;
                conn.xfixes_destroy_region(region)?;
                conn.xfixes_destroy_region(inside)?;
                answer.raw_reply_unchecked()?
            }
            None => None,
        };
        let shape = match answer {
            Some(answer) if answer.len() > 32 + MAX_RECTS * 8 => {
                *refused += 1;
                None
            }
            Some(answer) => {
                let (region, _) = FetchRegionReply::try_parse(&answer).map_err(ConnectionError::from)?;
                let rects = region.rectangles.iter().map(|r| {
                    let size = (i32::from(r.width), i32::from(r.height));
                    Rectangle::new((i32::from(r.x), i32::from(r.y)).into(), size.into())
                });
                Some(rects.collect())
            }
            None => None,
        };

        let mut state = self.state.lock().unwrap();
        let changed = state.shape != shape;
        state.shape = shape;
        if changed {
            state.show_shape();
        }
        drop(state);
        self.shape_frame()?;
        Ok(changed)
    }

    /// Xwayland itself looks for the window under the pointer, and a frame without the shape of its
    /// window would be found in the holes.
    pub(super) fn shape_frame(&self) -> Result<(), ConnectionError> {
        let state = self.state.lock().unwrap();
        if let (Some(frame), Some(conn)) = (state.mapped_onto, self.conn.upgrade()) {
            let (set, kind) = (SO::SET, SK::BOUNDING);
            match state.shape {
                Some(_) => conn.shape_combine(set, kind, kind, frame, 0, 0, self.window_id())?,
                // A window without a shape would give its size of now.
                None => conn.shape_mask(set, kind, frame, 0, 0, x11rb::NONE)?,
            };
        }
        Ok(())
    }
}

impl SharedSurfaceState {
    pub(super) fn show_shape(&self) {
        if let Some(surface) = &self.wl_surface {
            set_surface_shape(surface, self.shape.clone());
        }
    }
}
