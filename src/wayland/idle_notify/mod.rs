//! This interface allows clients to monitor user idle status.
//!
//! ```
//! # extern crate wayland_server;
//! # #[macro_use] extern crate smithay;
//! # use smithay::wayland::compositor::{CompositorHandler, CompositorState, CompositorClientState};
//! use smithay::wayland::idle_notify::{IdleNotifierState, IdleNotifierHandler};
//! # use smithay::input::{Seat, SeatHandler, SeatState, pointer::CursorImageStatus};
//! # use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
//! # use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
//!
//! struct State { idle_notifier: IdleNotifierState<Self> }
//! # let mut event_loop = smithay::reexports::calloop::EventLoop::<State>::try_new().unwrap();
//! # let mut display = wayland_server::Display::<State>::new().unwrap();
//! // Create the idle_notifier state
//! let idle_notifier = IdleNotifierState::<State>::new(
//!     &display.handle(),
//!     event_loop.handle(),
//! );
//!
//! let state = State { idle_notifier };
//!
//! // Implement the necessary trait
//! # impl CompositorHandler for State {
//! #     fn compositor_state(&mut self) -> &mut CompositorState { unimplemented!() }
//! #     fn client_compositor_state<'a>(&self, client: &'a wayland_server::Client) -> &'a CompositorClientState { unimplemented!() }
//! #     fn commit(&mut self, surface: &wayland_server::protocol::wl_surface::WlSurface) {}
//! # }
//! # impl SeatHandler for State {
//! #     type KeyboardFocus = WlSurface;
//! #     type PointerFocus = WlSurface;
//! #     type TouchFocus = WlSurface;
//! #     fn seat_state(&mut self) -> &mut SeatState<Self> { unimplemented!() }
//! #     fn focus_changed(&mut self, seat: &Seat<Self>, focused: Option<&WlSurface>) { unimplemented!() }
//! #     fn cursor_image(&mut self, seat: &Seat<Self>, image: CursorImageStatus) { unimplemented!() }
//! # }
//! # impl PointerConstraintsHandler for State {}
//! impl IdleNotifierHandler for State {
//!     fn idle_notifier_state(&mut self) -> &mut IdleNotifierState<Self> {
//!         &mut self.idle_notifier
//!     }
//! }
//!
//! smithay::delegate_dispatch2!(State);
//!
//! // On input you should notify the idle_notifier
//! // state.idle_notifier.notify_activity(&seat);
//! ```

use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{self, AtomicBool},
    },
    time::{Duration, Instant},
};

use calloop::{LoopHandle, RegistrationToken, timer::TimeoutAction};
use wayland_protocols::ext::idle_notify::v1::server::{
    ext_idle_notification_v1::{self, ExtIdleNotificationV1},
    ext_idle_notifier_v1::{self, ExtIdleNotifierV1},
};
use wayland_server::{
    Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource,
    backend::{ClientId, GlobalId},
    protocol::wl_seat::WlSeat,
};

use crate::{
    input::{Seat, SeatHandler},
    wayland::{Dispatch2, GlobalData, GlobalDispatch2},
};

/// Handler trait for ext-idle-notify
pub trait IdleNotifierHandler: Sized {
    /// [`IdleNotifierState`] getter
    fn idle_notifier_state(&mut self) -> &mut IdleNotifierState<Self>;
}

/// How many idle notifications one client may hold; one more is a protocol error.
pub const MAX_NOTIFICATIONS_PER_CLIENT: usize = 16;

/// User data of the [`ExtIdleNotificationV1`] resource
#[derive(Debug)]
pub struct IdleNotificationUserData {
    seat: WlSeat,
    is_idle: AtomicBool,
    timeout: Duration,
    /// When the countdown last restarted other than by seat activity: on creation, on the end
    /// of an inhibition, or on resuming from idle.
    armed_at: Mutex<Instant>,
    timer_token: Mutex<Option<RegistrationToken>>,

    /// If listener was created with `get_input_idle_notification`
    ignore_inhibitor: bool,
}

impl IdleNotificationUserData {
    fn take_timer_token(&self) -> Option<RegistrationToken> {
        self.timer_token.lock().unwrap().take()
    }

    fn set_timer_token(&self, idle: Option<RegistrationToken>) {
        *self.timer_token.lock().unwrap() = idle;
    }

    fn set_idle(&self, idle: bool) {
        self.is_idle.store(idle, atomic::Ordering::Release);
    }

    fn is_idle(&self) -> bool {
        self.is_idle.load(atomic::Ordering::Acquire)
    }

    fn new(seat: WlSeat, timeout: u32, ignore_inhibitor: bool) -> Self {
        Self {
            seat,
            is_idle: AtomicBool::new(false),
            timeout: Duration::from_millis(timeout as u64),
            armed_at: Mutex::new(Instant::now()),
            timer_token: Mutex::new(None),
            ignore_inhibitor,
        }
    }
}

/// The notifications of one `wl_seat` and when it last saw activity.
#[derive(Debug, Default)]
struct SeatNotifications {
    notifications: Vec<ExtIdleNotificationV1>,
    last_activity: Option<Instant>,
}

/// State of ext-idle-notify module
#[derive(Debug)]
pub struct IdleNotifierState<D> {
    global: GlobalId,
    seats: HashMap<WlSeat, SeatNotifications>,
    loop_handle: LoopHandle<'static, D>,
    is_inhibited: bool,
}

impl<D: IdleNotifierHandler> IdleNotifierState<D> {
    /// Create new [`ExtIdleNotifierV1`] global.
    pub fn new(display: &DisplayHandle, loop_handle: LoopHandle<'static, D>) -> Self
    where
        D: GlobalDispatch<ExtIdleNotifierV1, IdleNotifierGlobalData>,
        D: IdleNotifierHandler,
        D: 'static,
    {
        Self::new_with_filter(display, loop_handle, |_| true)
    }

    /// Create new [`ExtIdleNotifierV1`] global, visible to the clients `filter` passes.
    pub fn new_with_filter<F>(display: &DisplayHandle, loop_handle: LoopHandle<'static, D>, filter: F) -> Self
    where
        D: GlobalDispatch<ExtIdleNotifierV1, IdleNotifierGlobalData>,
        D: IdleNotifierHandler,
        D: 'static,
        F: for<'c> Fn(&'c Client) -> bool + Send + Sync + 'static,
    {
        let data = IdleNotifierGlobalData {
            filter: Box::new(filter),
        };
        let global = display.create_global::<D, ExtIdleNotifierV1, _>(2, data);
        Self {
            global,
            seats: HashMap::new(),
            loop_handle,
            is_inhibited: false,
        }
    }

    /// Inhibit entering idle state, eg. by the idle-inhibit protocol
    pub fn set_is_inhibited(&mut self, is_inhibited: bool) {
        if self.is_inhibited == is_inhibited {
            return;
        }

        self.is_inhibited = is_inhibited;

        for notification in self.notifications() {
            let data = notification.data::<IdleNotificationUserData>().unwrap();

            if data.ignore_inhibitor {
                continue;
            }

            if is_inhibited {
                if data.is_idle() {
                    notification.resumed();
                    data.set_idle(false);
                }

                if let Some(token) = data.take_timer_token() {
                    self.loop_handle.remove(token);
                }
            } else {
                self.arm(notification);
            }
        }
    }

    /// Is idle state inhibited, eg. by the idle-inhibit protocol
    pub fn is_inhibited(&mut self) -> bool {
        self.is_inhibited
    }

    /// Should be called whenever activity occurs on a seat, eg. mouse/keyboard input.
    ///
    /// You may want to use [`Self::notify_activity`] instead which accepts a [`Seat`].
    ///
    /// Only idle notifications are touched: the others' timers find the new activity when
    /// they fire and wait out the rest.
    pub fn notify_activity_for_wl_seat(&mut self, seat: &WlSeat) {
        let Some(entry) = self.seats.get_mut(seat) else {
            return;
        };
        entry.last_activity = Some(Instant::now());

        for notification in &self.seats[seat].notifications {
            let data = notification.data::<IdleNotificationUserData>().unwrap();

            if data.is_idle() {
                notification.resumed();
                data.set_idle(false);
                self.arm(notification);
            }
        }
    }

    /// Returns the [`ExtIdleNotifierV1`] global.
    pub fn global(&self) -> GlobalId {
        self.global.clone()
    }

    fn notifications(&self) -> impl Iterator<Item = &ExtIdleNotificationV1> {
        self.seats.values().flat_map(|entry| &entry.notifications)
    }

    /// When `data`'s notification goes idle unless more activity comes.
    fn deadline(&self, data: &IdleNotificationUserData) -> Instant {
        let armed_at = *data.armed_at.lock().unwrap();
        let last_activity = self.seats.get(&data.seat).and_then(|entry| entry.last_activity);
        last_activity.map_or(armed_at, |t| t.max(armed_at)) + data.timeout
    }

    /// Restart `notification`'s countdown from now with a fresh timer.
    fn arm(&self, notification: &ExtIdleNotificationV1) {
        let data = notification.data::<IdleNotificationUserData>().unwrap();

        if let Some(token) = data.take_timer_token() {
            self.loop_handle.remove(token);
        }

        if !data.ignore_inhibitor && self.is_inhibited {
            return;
        }

        *data.armed_at.lock().unwrap() = Instant::now();
        let token = self
            .loop_handle
            .insert_source(calloop::timer::Timer::from_duration(data.timeout), {
                let idle_notification = notification.clone();
                move |_, _, state| {
                    let notifier = state.idle_notifier_state();
                    let data = idle_notification.data::<IdleNotificationUserData>().unwrap();

                    let is_inhibited = !data.ignore_inhibitor && notifier.is_inhibited;
                    if !is_inhibited {
                        let deadline = notifier.deadline(data);
                        if Instant::now() < deadline {
                            return TimeoutAction::ToInstant(deadline);
                        }
                        if !data.is_idle() {
                            idle_notification.idled();
                            data.set_idle(true);
                        }
                    }

                    data.set_timer_token(None);
                    TimeoutAction::Drop
                }
            });

        data.set_timer_token(token.ok());
    }
}

impl<D: IdleNotifierHandler + SeatHandler> IdleNotifierState<D> {
    /// Should be called whenever activity occurs on a seat, eg. mouse/keyboard input.
    pub fn notify_activity(&mut self, seat: &Seat<D>) {
        for seat in &seat.arc.inner.lock().unwrap().known_seats {
            if let Ok(seat) = seat.upgrade() {
                self.notify_activity_for_wl_seat(&seat);
            }
        }
    }
}

#[allow(missing_debug_implementations)]
#[doc(hidden)]
pub struct IdleNotifierGlobalData {
    /// Filter whether the clients can view global.
    filter: Box<dyn for<'c> Fn(&'c Client) -> bool + Send + Sync>,
}

impl<D> GlobalDispatch2<ExtIdleNotifierV1, D> for IdleNotifierGlobalData
where
    D: Dispatch<ExtIdleNotifierV1, GlobalData>,
    D: IdleNotifierHandler,
    D: 'static,
{
    fn bind(
        &self,
        _state: &mut D,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<ExtIdleNotifierV1>,
        data_init: &mut wayland_server::DataInit<'_, D>,
    ) {
        data_init.init(resource, GlobalData);
    }

    fn can_view(&self, client: &Client) -> bool {
        (self.filter)(client)
    }
}

impl<D> Dispatch2<ExtIdleNotifierV1, D> for GlobalData
where
    D: Dispatch<ExtIdleNotificationV1, IdleNotificationUserData>,
    D: IdleNotifierHandler,
    D: 'static,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        resource: &ExtIdleNotifierV1,
        request: ext_idle_notifier_v1::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        let (id, timeout, seat, ignore_inhibitor) = match request {
            ext_idle_notifier_v1::Request::GetIdleNotification { id, timeout, seat } => {
                (id, timeout, seat, false)
            }
            ext_idle_notifier_v1::Request::GetInputIdleNotification { id, timeout, seat } => {
                (id, timeout, seat, true)
            }
            ext_idle_notifier_v1::Request::Destroy => return,
            _ => unimplemented!(),
        };

        let idle_notifier_state = state.idle_notifier_state();
        let held = idle_notifier_state
            .notifications()
            .filter(|n| n.id().same_client_as(&resource.id()))
            .count();
        if held >= MAX_NOTIFICATIONS_PER_CLIENT {
            // The client is killed, so `id` may stay uninitialized.
            resource.post_error(
                0u32,
                format!("more than {MAX_NOTIFICATIONS_PER_CLIENT} idle notifications"),
            );
            return;
        }

        let idle_notification = data_init.init(
            id,
            IdleNotificationUserData::new(seat.clone(), timeout, ignore_inhibitor),
        );
        idle_notifier_state.arm(&idle_notification);
        idle_notifier_state
            .seats
            .entry(seat)
            .or_default()
            .notifications
            .push(idle_notification);
    }
}

impl<D> Dispatch2<ExtIdleNotificationV1, D> for IdleNotificationUserData
where
    D: IdleNotifierHandler,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        _resource: &ExtIdleNotificationV1,
        request: ext_idle_notification_v1::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            ext_idle_notification_v1::Request::Destroy => {}
            _ => unimplemented!(),
        }
    }

    fn destroyed(&self, state: &mut D, _client: ClientId, notification: &ExtIdleNotificationV1) {
        let state = state.idle_notifier_state();
        if let Some(token) = self.take_timer_token() {
            state.loop_handle.remove(token);
        }
        if let Some(entry) = state.seats.get_mut(&self.seat) {
            entry.notifications.retain(|x| x != notification);
        }

        // A dead seat's entry stays while it holds notifications: the per-client cap counts them.
        state.seats.retain(|_, entry| !entry.notifications.is_empty());
    }
}
