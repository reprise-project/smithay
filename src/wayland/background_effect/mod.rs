//! Implementation of `ext_background_effect_manager_v1` protocol
//!
//! In order to advertise background effect global call [BackgroundEffectState::new].
//! Currently attached effects are available in double-buffered [BackgroundEffectSurfaceCachedState]
//! When the supported effects change, call [BackgroundEffectState::set_capabilities].
//!
//! ```
//! use smithay::wayland::background_effect::{BackgroundEffectState, ExtBackgroundEffectHandler, Capability};
//! use wayland_server::protocol::wl_surface::WlSurface;
//! use smithay::wayland::compositor;
//!
//! # struct State;
//! # let mut display = wayland_server::Display::<State>::new().unwrap();
//!
//! BackgroundEffectState::new::<State>(
//!     &display.handle(),
//! );
//!
//! impl ExtBackgroundEffectHandler for State {
//!     fn capabilities(&self) -> Capability {
//!         Capability::Blur
//!     }
//!
//!     fn set_blur_region(&mut self, wl_surface: WlSurface, region: compositor::RegionAttributes) {
//!         // Called when blur becomes pending, and awaits surface commit.
//!         // Blur region is stored in wl_surface [BackgroundEffectSurfaceCachedState]
//!     }
//! }
//!
//! smithay::delegate_dispatch2!(State);
//! ```

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use crate::wayland::compositor::{self, Cacheable};
use wayland_protocols::ext::background_effect::v1::server::ext_background_effect_manager_v1::{
    self, ExtBackgroundEffectManagerV1,
};
use wayland_server::{
    DisplayHandle, GlobalDispatch, Resource, Weak, backend::GlobalId, protocol::wl_surface::WlSurface,
};

pub use ext_background_effect_manager_v1::Capability;

mod dispatch;

/// Handler trait for ext background effect events.
pub trait ExtBackgroundEffectHandler: 'static {
    /// Getter for background-effect capabilities of the compositor
    fn capabilities(&self) -> Capability {
        // For now only blur is supported, so it's safe to assume it's supported by default
        Capability::Blur
    }

    /// Called when blur becomes pending, and awaits surface commit.
    /// Blur region is stored in wl_surface [BackgroundEffectSurfaceCachedState]
    fn set_blur_region(&mut self, wl_surface: WlSurface, region: compositor::RegionAttributes) {
        let _ = wl_surface;
        let _ = region;
    }

    /// Called when blur unset becomes pending, and awaits surface commit.
    fn unset_blur_region(&mut self, wl_surface: WlSurface) {
        let _ = wl_surface;
    }
}

/// Cached state for background effect per surface (double-buffered)
///
/// ```no_run
/// use smithay::wayland::compositor;
/// use smithay::wayland::background_effect::BackgroundEffectSurfaceCachedState;
///
/// # let wl_surface = todo!();
/// compositor::with_states(&wl_surface, |states| {
///     let mut modifier_state = states.cached_state.get::<BackgroundEffectSurfaceCachedState>();
///     dbg!(&modifier_state.current().blur_region);
/// });
/// ```
#[derive(Debug, Clone, Default)]
pub struct BackgroundEffectSurfaceCachedState {
    /// Region of the surface that will have its background blurred.
    pub blur_region: Option<compositor::RegionAttributes>,
}

impl Cacheable for BackgroundEffectSurfaceCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        self.clone()
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

/// User data for ext_background_effect_surface_v1
#[derive(Debug)]
pub struct BackgroundEffectSurfaceUserData(Mutex<Weak<WlSurface>>);

impl BackgroundEffectSurfaceUserData {
    fn new(surface: WlSurface) -> Self {
        Self(Mutex::new(surface.downgrade()))
    }

    fn wl_surface(&self) -> Option<WlSurface> {
        self.0.lock().unwrap().upgrade().ok()
    }
}

/// Tracks if a surface already has a background effect object
#[derive(Debug)]
struct BackgroundEffectSurfaceData {
    is_resource_attached: AtomicBool,
}

impl BackgroundEffectSurfaceData {
    fn new() -> Self {
        Self {
            is_resource_attached: AtomicBool::new(false),
        }
    }

    fn set_is_resource_attached(&self, is_attached: bool) {
        self.is_resource_attached.store(is_attached, Ordering::Release)
    }

    fn is_resource_attached(&self) -> bool {
        self.is_resource_attached.load(Ordering::Acquire)
    }
}

type Managers = Arc<Mutex<Vec<Weak<ExtBackgroundEffectManagerV1>>>>;

/// Global data of the [ExtBackgroundEffectManagerV1] global
#[derive(Debug)]
pub struct BackgroundEffectGlobalData {
    managers: Managers,
}

impl BackgroundEffectGlobalData {
    fn add_manager(&self, manager: &ExtBackgroundEffectManagerV1) {
        let mut managers = self.managers.lock().unwrap();
        managers.retain(|manager| manager.upgrade().is_ok());
        managers.push(manager.downgrade());
    }
}

/// Global state for background effect protocol
#[derive(Debug)]
pub struct BackgroundEffectState {
    global: GlobalId,
    managers: Managers,
}

impl BackgroundEffectState {
    /// Regiseter new [ExtBackgroundEffectManagerV1] global
    pub fn new<D>(display: &DisplayHandle) -> BackgroundEffectState
    where
        D: ExtBackgroundEffectHandler
            + GlobalDispatch<ExtBackgroundEffectManagerV1, BackgroundEffectGlobalData>,
    {
        let managers = Managers::default();
        let global = display.create_global::<D, ExtBackgroundEffectManagerV1, _>(
            1,
            BackgroundEffectGlobalData {
                managers: managers.clone(),
            },
        );
        BackgroundEffectState { global, managers }
    }

    /// Returns the [ExtBackgroundEffectManagerV1] global id
    pub fn global(&self) -> GlobalId {
        self.global.clone()
    }

    /// Sends `capabilities` to every bound manager.
    ///
    /// Call it whenever [ExtBackgroundEffectHandler::capabilities] changes; a manager
    /// bound later gets the new value from the handler at bind.
    pub fn set_capabilities(&self, capabilities: Capability) {
        send_capabilities(&self.managers, capabilities);
    }
}

fn send_capabilities(managers: &Managers, capabilities: Capability) {
    managers
        .lock()
        .unwrap()
        .retain(|manager| match manager.upgrade() {
            Ok(manager) => {
                manager.capabilities(capabilities);
                true
            }
            Err(_) => false,
        });
}

#[cfg(test)]
mod tests {
    use super::{BackgroundEffectGlobalData, Capability, Managers, send_capabilities};
    use wayland_protocols::ext::background_effect::v1::server::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1;
    use wayland_server::{Display, Resource, backend::ObjectId};

    #[test]
    fn managers_that_are_gone_are_dropped() {
        let display = Display::<()>::new().unwrap();
        let dh = display.handle();
        let managers = Managers::default();
        let data = BackgroundEffectGlobalData {
            managers: managers.clone(),
        };
        let inert = ExtBackgroundEffectManagerV1::from_id(&dh, ObjectId::null()).unwrap();
        data.add_manager(&inert);
        data.add_manager(&inert);
        assert_eq!(managers.lock().unwrap().len(), 1);

        data.add_manager(&inert);
        send_capabilities(&managers, Capability::empty());
        assert!(managers.lock().unwrap().is_empty());
    }
}
