use std::{
    cell::RefCell,
    fmt,
    sync::{Mutex, Weak},
};

use tracing::{instrument, trace, warn};
use wayland_server::{
    Client, DisplayHandle, Resource,
    backend::{ClientId, ObjectId},
    protocol::{
        wl_keyboard::{self, KeyState as WlKeyState, WlKeyboard},
        wl_surface::WlSurface,
    },
};

use super::WaylandFocus;
use crate::{
    backend::input::{InputTime, KeyState, Keycode},
    input::{
        Seat, SeatHandler, WeakSeat,
        keyboard::{
            KbdRc, KeyboardHandle, KeyboardTarget, KeymapFile, KeymapFileId, KeysymHandle, ModifiersState,
        },
    },
    utils::{HookId, Serial, iter::new_locked_obj_iter_from_vec},
    wayland::{
        Dispatch2,
        compositor::{add_destruction_hook, remove_destruction_hook, with_states},
        input_method::InputMethodSeat,
        text_input::TextInputSeat,
    },
};

impl<D> KeyboardHandle<D>
where
    D: SeatHandler + 'static,
    <D as SeatHandler>::KeyboardFocus: WaylandFocus,
{
    /// Check if client of given resource currently has keyboard focus
    pub fn client_of_object_has_focus(&self, id: &ObjectId) -> bool {
        self.arc
            .internal
            .lock()
            .unwrap()
            .focus
            .as_ref()
            .map(|f| f.0.same_client_as(id))
            .unwrap_or(false)
    }

    /// Return all raw [`WlKeyboard`] instances for a particular [`Client`]
    pub fn client_keyboards<'a>(&'a self, client: &Client) -> impl Iterator<Item = WlKeyboard> + 'a {
        let guard = self.arc.known_kbds.lock().unwrap();

        new_locked_obj_iter_from_vec(guard, client.id())
    }

    /// Register a new keyboard to this handler
    ///
    /// The keymap will automatically be sent to it
    ///
    /// This should be done first, before anything else is done with this keyboard.
    #[instrument(parent = &self.arc.span, skip(self))]
    pub(crate) fn new_kbd(&self, kbd: WlKeyboard) {
        trace!("Sending keymap to client");

        let guard = self.arc.internal.lock().unwrap();
        let focus = (guard.focus.as_ref())
            .filter(|(focused, _)| !guard.withheld && focused.same_client_as(&kbd.id()));
        let keymap_file = match focus {
            Some(_) => &self.arc.active_keymap,
            None => &self.arc.layout_keymap,
        };
        send_changed_keymap::<D>(&kbd, &keymap_file.read().unwrap());

        if kbd.version() >= 4 {
            kbd.repeat_info(guard.advertised_repeat_rate(kbd.version()), guard.repeat_delay);
        }
        if let Some((focused, serial)) = focus {
            let serialized = guard.mods_state.serialized;
            let keys = serialize_pressed_keys(guard.focus_pressed_keys());
            kbd.enter((*serial).into(), &focused.wl_surface().unwrap(), keys);
            // Modifiers must be send after enter event.
            kbd.modifiers(
                (*serial).into(),
                serialized.depressed,
                serialized.latched,
                serialized.locked,
                serialized.layout_effective,
            );
        }
        self.arc.known_kbds.lock().unwrap().push(kbd.downgrade());
    }
}

impl<D: SeatHandler + 'static> KeyboardHandle<D> {
    /// Attempt to retrieve a [`KeyboardHandle`] from an existing resource
    ///
    /// May return `None` for a valid `WlKeyboard` that was created without
    /// the keyboard capability, or if capability has since been removed.
    pub fn from_resource(seat: &WlKeyboard) -> Option<Self> {
        Some(KeyboardHandle {
            arc: seat.data::<KeyboardUserData<D>>()?.arc.upgrade()?,
        })
    }
}

/// User data for keyboard
pub struct KeyboardUserData<D: SeatHandler> {
    pub(crate) arc: Weak<KbdRc<D>>,
    /// The keymap it was sent last.
    pub(crate) keymap: Mutex<Option<KeymapFileId>>,
}

impl<D: SeatHandler> fmt::Debug for KeyboardUserData<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyboardUserData")
            .field("arc", &self.arc)
            .finish()
    }
}

impl<D> Dispatch2<WlKeyboard, D> for KeyboardUserData<D>
where
    D: 'static,
    D: SeatHandler,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &wayland_server::Client,
        _resource: &WlKeyboard,
        _request: wl_keyboard::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut wayland_server::DataInit<'_, D>,
    ) {
    }

    fn destroyed(&self, _state: &mut D, _client_id: ClientId, keyboard: &WlKeyboard) {
        if let Some(arc) = self.arc.upgrade() {
            arc.known_kbds.lock().unwrap().retain(|k| k.id() != keyboard.id())
        }
    }
}

pub(crate) fn for_each_focused_kbds<D: SeatHandler + 'static>(
    seat: &Seat<D>,
    surface: &WlSurface,
    mut f: impl FnMut(WlKeyboard),
) {
    if let Some(keyboard) = seat.get_keyboard() {
        let inner = keyboard.arc.known_kbds.lock().unwrap();
        for kbd in &*inner {
            let Ok(kbd) = kbd.upgrade() else {
                continue;
            };

            if kbd.id().same_client_as(&surface.id()) {
                f(kbd.clone())
            }
        }
    }
}

/// Sends `kbd` the keymap unless it was the last one it got.
fn send_changed_keymap<D: SeatHandler + 'static>(kbd: &WlKeyboard, keymap_file: &KeymapFile) {
    let Some(data) = kbd.data::<KeyboardUserData<D>>() else {
        return;
    };
    let mut last = data.keymap.lock().unwrap();
    if *last == Some(keymap_file.id()) {
        return;
    }
    match keymap_file.send(kbd) {
        Ok(()) => *last = Some(keymap_file.id()),
        Err(err) => warn!(?err, "Failed to send keymap to client"),
    }
}

/// Serialize keycodes for the `WlKeyboard` interface
pub fn serialize_pressed_keys(keys: impl Iterator<Item = Keycode>) -> Vec<u8> {
    keys.flat_map(|key| (key.raw() - 8).to_ne_bytes()).collect()
}

// WeakSeat doesn't implement `Hash`, but we don't expect a lot of seats anyway,
// so a vector with linear comparison is fine actually.
pub(crate) struct FocusDestroyHook<D: SeatHandler + 'static>(RefCell<Vec<(WeakSeat<D>, HookId)>>);

impl<D: SeatHandler + 'static> FocusDestroyHook<D> {
    pub fn insert(&self, seat: &Seat<D>, hook_id: HookId) -> Option<HookId> {
        let mut set = self.0.borrow_mut();
        set.retain(|(seat, _)| seat.upgrade().is_some());

        if let Some((_, hook)) = set
            .iter_mut()
            .find(|(s, _)| s.upgrade().is_some_and(|s| &s == seat))
        {
            Some(std::mem::replace(hook, hook_id))
        } else {
            set.push((seat.downgrade(), hook_id));
            None
        }
    }

    pub fn remove(&self, seat: &Seat<D>) -> Option<HookId> {
        let mut set = self.0.borrow_mut();
        set.retain(|(seat, _)| seat.upgrade().is_some());
        set.iter()
            .position(|(s, _)| s.upgrade().is_some_and(|s| &s == seat))
            .map(|pos| set.remove(pos).1)
    }
}

impl<D: SeatHandler + 'static> Default for FocusDestroyHook<D> {
    fn default() -> Self {
        FocusDestroyHook(RefCell::new(Vec::new()))
    }
}

pub(crate) fn enter_internal<D: SeatHandler + 'static>(
    surface: &WlSurface,
    seat: &Seat<D>,
    state: &mut D,
    keys: impl Iterator<Item = Keycode>,
    serial: Serial,
) {
    let keyboard = seat.get_keyboard().unwrap();
    *keyboard.arc.last_enter.lock().unwrap() = Some(serial);
    let serialized_keys = serialize_pressed_keys(keys);
    for_each_focused_kbds(seat, surface, |kbd| {
        send_changed_keymap::<D>(&kbd, &keyboard.arc.active_keymap.read().unwrap());
        kbd.enter(serial.into(), surface, serialized_keys.clone())
    });

    let seat_clone = seat.clone();
    let hook_id = add_destruction_hook::<D, _>(surface, move |_, surface| {
        if let Some(client) = surface.client() {
            let keyboard = seat_clone.get_keyboard().unwrap();
            let inner = keyboard.arc.known_kbds.lock().unwrap();
            for kbd in &*inner {
                let Ok(kbd) = kbd.upgrade() else {
                    continue;
                };

                if kbd.client().is_some_and(|c| c == client) {
                    kbd.leave(serial.into(), surface);
                }
            }
        }
    });
    if let Some(old_hook_id) = with_states(surface, |states| {
        states
            .data_map
            .get_or_insert::<FocusDestroyHook<D>, _>(Default::default)
            .insert(seat, hook_id)
    }) {
        remove_destruction_hook(surface, &old_hook_id);
    }

    let text_input = seat.text_input();
    let input_method = seat.input_method();

    if input_method.has_instance() {
        input_method.deactivate_input_method(state);
    }

    // NOTE: Always set focus regardless whether the client actually has the
    // text-input global bound due to clients doing lazy global binding.
    text_input.set_focus(Some(surface.clone()));

    // Notify on `enter` once we have an actual IME, or while the compositor is itself acting
    // as the input method for this seat.
    if input_method.has_instance() || text_input.compositor_input_method() {
        text_input.enter();
    }
}

impl<D: SeatHandler + 'static> KeyboardTarget<D> for WlSurface {
    fn enter(&self, seat: &Seat<D>, state: &mut D, keys: Vec<KeysymHandle<'_>>, serial: Serial) {
        enter_internal(self, seat, state, keys.iter().map(|h| h.raw_code()), serial)
    }

    fn leave(&self, seat: &Seat<D>, state: &mut D, serial: Serial) {
        *seat.get_keyboard().unwrap().arc.last_enter.lock().unwrap() = None;
        for_each_focused_kbds(seat, self, |kbd| kbd.leave(serial.into(), self));
        if let Some(hook_id) = with_states(self, |states| {
            states
                .data_map
                .get::<FocusDestroyHook<D>>()
                .and_then(|hook| hook.remove(seat))
        }) {
            remove_destruction_hook(self, &hook_id);
        };

        let text_input = seat.text_input();
        let input_method = seat.input_method();

        if input_method.has_instance() {
            input_method.deactivate_input_method(state);
        }
        // Send `leave` for a real IME or while the compositor is acting as the input method.
        if input_method.has_instance() || text_input.compositor_input_method() {
            text_input.leave();
        }

        text_input.set_focus(None);
    }

    fn key(
        &self,
        seat: &Seat<D>,
        _data: &mut D,
        key: KeysymHandle<'_>,
        state: KeyState,
        serial: Serial,
        time: InputTime,
    ) {
        for_each_focused_kbds(seat, self, |kbd| {
            kbd.key(
                serial.into(),
                time.millis(),
                key.raw_code().raw() - 8,
                state.into(),
            )
        })
    }

    fn key_repeat(
        &self,
        seat: &Seat<D>,
        _data: &mut D,
        key: KeysymHandle<'_>,
        serial: Serial,
        time: InputTime,
    ) {
        for_each_focused_kbds(seat, self, |kbd| {
            // Older clients repeat keys themselves
            if kbd.version() >= 10 {
                kbd.key(
                    serial.into(),
                    time.millis(),
                    key.raw_code().raw() - 8,
                    WlKeyState::Repeated,
                )
            }
        })
    }

    fn modifiers(&self, seat: &Seat<D>, _data: &mut D, modifiers: ModifiersState, serial: Serial) {
        let keyboard = seat.get_keyboard().unwrap();
        for_each_focused_kbds(seat, self, |kbd| {
            send_changed_keymap::<D>(&kbd, &keyboard.arc.active_keymap.read().unwrap());
            let modifiers = modifiers.serialized;
            kbd.modifiers(
                serial.into(),
                modifiers.depressed,
                modifiers.latched,
                modifiers.locked,
                modifiers.layout_effective,
            );
        })
    }
}

impl From<KeyState> for WlKeyState {
    #[inline]
    fn from(state: KeyState) -> WlKeyState {
        match state {
            KeyState::Pressed => WlKeyState::Pressed,
            KeyState::Released => WlKeyState::Released,
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("Unknown KeyState {0:?}")]
pub struct UnknownKeyState(WlKeyState);

impl TryFrom<WlKeyState> for KeyState {
    type Error = UnknownKeyState;
    #[inline]
    fn try_from(state: WlKeyState) -> Result<Self, Self::Error> {
        match state {
            WlKeyState::Pressed => Ok(KeyState::Pressed),
            WlKeyState::Released => Ok(KeyState::Released),
            x => Err(UnknownKeyState(x)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        input::{
            SeatState,
            keyboard::{Keysym, XkbConfig, xkb},
        },
        utils::SERIAL_COUNTER,
        wayland::{
            compositor::{CompositorClientState, CompositorHandler, CompositorState, SurfaceUserData},
            pointer_constraints::PointerConstraintsHandler,
        },
    };
    use std::{
        io::{ErrorKind, Read},
        os::unix::net::UnixStream,
        sync::Arc,
    };
    use wayland_server::{Display, backend::ClientData};

    impl ClientData for CompositorClientState {}

    struct State {
        compositor: CompositorState,
        seats: SeatState<Self>,
    }
    impl CompositorHandler for State {
        fn compositor_state(&mut self) -> &mut CompositorState {
            &mut self.compositor
        }
        fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
            client.get_data().unwrap()
        }
        fn commit(&mut self, _: &WlSurface) {}
    }
    impl SeatHandler for State {
        type KeyboardFocus = WlSurface;
        type PointerFocus = WlSurface;
        type TouchFocus = WlSurface;
        fn seat_state(&mut self) -> &mut SeatState<Self> {
            &mut self.seats
        }
    }
    impl PointerConstraintsHandler for State {}
    crate::delegate_dispatch2!(State);

    /// The events of `kbd` that wait on its client's socket, a keymap with its size.
    fn heard(dh: &mut DisplayHandle, mut peer: &UnixStream, kbd: &WlKeyboard) -> Vec<(&'static str, u32)> {
        const NAMES: [&str; 6] = ["keymap", "enter", "leave", "key", "modifiers", "repeat_info"];
        dh.flush_clients().unwrap();
        let mut bytes = Vec::new();
        peer.set_nonblocking(true).unwrap();
        let end = peer.read_to_end(&mut bytes).unwrap_err();
        assert_eq!(end.kind(), ErrorKind::WouldBlock);
        let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
            .map(|w| u32::from_ne_bytes(*w))
            .collect();
        let (mut events, mut at) = (Vec::new(), 0);
        while at < words.len() {
            let (opcode, len) = (words[at + 1] as usize & 0xffff, words[at + 1] as usize >> 18);
            if words[at] == kbd.id().protocol_id() {
                let size = if opcode == 0 { words[at + 3] } else { 0 };
                events.push((NAMES[opcode], size));
            }
            at += len;
        }
        events
    }

    #[test]
    fn only_the_focus_hears_a_changed_keymap_and_the_others_at_their_enter() {
        let display = Display::<State>::new().unwrap();
        let mut dh = display.handle();
        let mut state = State {
            compositor: CompositorState::new::<State>(&dh),
            seats: SeatState::new(),
        };
        let mut seat = state.seats.new_seat("seat");
        let handle = seat.add_keyboard(XkbConfig::default(), 600, 25).unwrap();
        let connect = || {
            let (server, peer) = UnixStream::pair().unwrap();
            let data = Arc::new(CompositorClientState::default());
            let client = display.handle().insert_client(server, data).unwrap();
            let surface = SurfaceUserData::test_surface::<State>(&client, &dh);
            (client, peer, surface)
        };
        let bind = |client: &Client| {
            let data = KeyboardUserData {
                arc: Arc::downgrade(&handle.arc),
                keymap: Mutex::new(None),
            };
            let kbd = client
                .create_resource::<WlKeyboard, _, State>(&display.handle(), 7, data)
                .unwrap();
            handle.new_kbd(kbd.clone());
            kbd
        };
        let size = |keymap: &KeymapFile| {
            let mut size = 0;
            keymap.with_fd(true, |_, s| size = s as u32).unwrap();
            size
        };
        let (a, a_peer, a_surface) = connect();
        let (b, b_peer, b_surface) = connect();
        let (a_kbd, b_kbd) = (bind(&a), bind(&b));
        let us = size(&handle.keymap_file());
        for (peer, kbd) in [(&a_peer, &a_kbd), (&b_peer, &b_kbd)] {
            assert_eq!(heard(&mut dh, peer, kbd), [("keymap", us), ("repeat_info", 0)]);
        }
        handle.set_focus(&mut state, Some(a_surface), SERIAL_COUNTER.next_serial());
        assert_eq!(heard(&mut dh, &a_peer, &a_kbd), [("enter", 0), ("modifiers", 0)]);

        // Text typed through a keymap of its own.
        handle.inject_text_keysyms(&mut state, &[Keysym::s, Keysym::_3], InputTime::now());
        let events = heard(&mut dh, &a_peer, &a_kbd);
        let (made, own) = (events[0], events[6]);
        assert!(made.0 == "keymap" && made.1 != us, "{events:?}");
        assert_eq!(own, ("keymap", us));
        assert_eq!(heard(&mut dh, &b_peer, &b_kbd), []);

        // A keymap that stays, as an on-screen keyboard's does.
        let osk = KeymapFile::new(
            &XkbConfig {
                layout: "hu",
                ..XkbConfig::default()
            }
            .compile_keymap(&xkb::Context::new(xkb::CONTEXT_NO_FLAGS))
            .unwrap(),
        );
        handle
            .set_keymap_from_keymap_file(&mut state, osk.clone())
            .unwrap();
        assert_eq!(
            heard(&mut dh, &a_peer, &a_kbd),
            [("keymap", size(&osk)), ("modifiers", 0)]
        );
        let b_late = bind(&b);
        assert_eq!(
            heard(&mut dh, &b_peer, &b_late),
            [("keymap", us), ("repeat_info", 0)]
        );
        handle.set_focus(&mut state, Some(b_surface), SERIAL_COUNTER.next_serial());
        let enter = [("keymap", size(&osk)), ("enter", 0), ("modifiers", 0)];
        assert_eq!(heard(&mut dh, &b_peer, &b_late), enter);
    }
}
