use std::{
    collections::HashMap,
    fmt,
    os::fd::{BorrowedFd, OwnedFd},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use calloop::{LoopHandle, RegistrationToken};
use tracing::{debug, trace, warn};
use x11rb::{
    connection::Connection as _,
    errors::ReplyOrIdError,
    protocol::{
        xfixes::{ConnectionExt as _, SelectionEventMask},
        xproto::{
            Atom, AtomEnum, ChangeWindowAttributesAux, ConnectionExt as _, CreateWindowAux, EventMask,
            GetPropertyReply, PropMode, SELECTION_NOTIFY_EVENT, Screen, SelectionNotifyEvent,
            SelectionRequestEvent, Window as X11Window, WindowClass,
        },
    },
    rust_connection::RustConnection,
    wrapper::ConnectionExt as _,
};

use crate::{
    wayland::selection::SelectionTarget,
    xwayland::xwm::{Atoms, OwnedX11Window},
};

// copied from wlroots - docs say "maximum size can vary widely depending on the implementation"
// and there is no way to query the maximum size, you just get a non-descriptive `Length` error...
pub const INCR_CHUNK_SIZE: usize = 64 * 1024;

#[derive(Debug)]
pub struct XWmSelection {
    pub atom: Atom,

    pub conn: Arc<RustConnection>,
    pub atoms: Atoms,
    pub window: OwnedX11Window,
    pub owner: X11Window,
    pub mime_types: Vec<String>,
    pub timestamp: u32,

    pub pending_transfers: Arc<Mutex<PendingTransfers>>,
    pub incoming: HashMap<X11Window, IncomingTransfer>,
    pub outgoing: HashMap<X11Window, OutgoingTransfer>,
}

/// The longest a read waits for the selection owner's answer.
pub const PENDING_DEADLINE: Duration = Duration::from_secs(10);
/// The same for a read asked after a drop, as some owners make the file only then. GTK 3 waits as
/// long for a drop to end.
pub const DROP_DEADLINE: Duration = Duration::from_secs(5 * 60);
/// The most reads a selection keeps waiting on its owner; a new one ends the one nearest its
/// deadline.
pub const PENDING_MAX: usize = 256;

/// The reads of a selection asked of its X11 owner and not answered yet, by the window the answer
/// comes to.
pub type PendingTransfers = Pending<(OwnedX11Window, OwnedFd)>;

/// Reads waiting on a selection owner, each until its deadline and at most [`PENDING_MAX`] at once.
/// Dropping one closes its window and the reader's pipe.
#[derive(Debug)]
pub struct Pending<T> {
    reads: HashMap<X11Window, Waiting<T>>,
    /// A timer will call [`Pending::expire`].
    armed: bool,
}

#[derive(Debug)]
struct Waiting<T> {
    read: T,
    owner: X11Window,
    until: Instant,
}

impl<T> Default for Pending<T> {
    fn default() -> Self {
        Self {
            reads: HashMap::new(),
            armed: false,
        }
    }
}

impl<T> Pending<T> {
    /// `wait` is at least [`PENDING_DEADLINE`], as the timer looks no sooner.
    pub fn insert(&mut self, window: X11Window, read: T, owner: X11Window, wait: Duration) {
        self.insert_at(window, read, owner, wait, Instant::now());
    }

    fn insert_at(&mut self, window: X11Window, read: T, owner: X11Window, wait: Duration, now: Instant) {
        self.expire(now);
        while self.reads.len() >= PENDING_MAX && !self.reads.contains_key(&window) {
            let next = self.reads.iter().min_by_key(|(_, r)| r.until).map(|(w, _)| *w);
            self.reads.remove(&next.unwrap());
        }
        let until = now + wait;
        self.reads.insert(window, Waiting { read, owner, until });
    }

    pub fn remove(&mut self, window: &X11Window) -> Option<T> {
        self.reads.remove(window).map(|r| r.read)
    }

    /// Ends the reads asked of `owner`, which answers none any more.
    pub fn owner_gone(&mut self, owner: X11Window) {
        self.reads.retain(|_, r| r.owner != owner);
    }

    pub fn contains_key(&self, window: &X11Window) -> bool {
        self.reads.contains_key(window)
    }

    pub fn clear(&mut self) {
        self.reads.clear();
    }

    /// Drops the reads past their deadline at `now`. When to look again, if any read is left: a
    /// read that joins meanwhile can end before those here.
    pub fn expire(&mut self, now: Instant) -> Option<Instant> {
        self.reads.retain(|_, r| now < r.until);
        let next = self.reads.values().map(|r| r.until).min()?;
        Some(next.min(now + PENDING_DEADLINE))
    }

    /// Whether the caller must start a timer for [`Pending::expire`]: reads wait and none runs.
    pub fn arm(&mut self) -> bool {
        let arm = !self.armed && !self.reads.is_empty();
        self.armed |= arm;
        arm
    }

    /// The timer stops: [`Pending::expire`] found no read left.
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

pub struct IncomingTransfer {
    pub token: Option<RegistrationToken>,
    pub window: OwnedX11Window,

    pub incr: bool,
    pub source_data: Vec<u8>,
    pub incr_done: bool,
}

/// The window that the owner's answer to one read of a selection comes to.
pub fn read_window(conn: &Arc<RustConnection>, root: X11Window) -> Result<OwnedX11Window, ReplyOrIdError> {
    let window = conn.generate_id()?;
    conn.create_window(
        x11rb::COPY_DEPTH_FROM_PARENT,
        window,
        root,
        0,
        0,
        1,
        1,
        0,
        WindowClass::INPUT_OUTPUT,
        x11rb::COPY_FROM_PARENT,
        &CreateWindowAux::new().event_mask(EventMask::PROPERTY_CHANGE),
    )?;
    Ok(OwnedX11Window::new(window, conn))
}

impl fmt::Debug for IncomingTransfer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IncomingTransfer")
            .field("token", &self.token)
            .field("window", &self.window)
            .field("incr", &self.incr)
            .field("source_data", &self.source_data)
            .field("incr_done", &self.incr_done)
            .finish()
    }
}

impl IncomingTransfer {
    pub fn read_selection_prop(&mut self, reply: GetPropertyReply) {
        self.source_data.extend(&reply.value)
    }

    pub fn write_selection(&mut self, fd: BorrowedFd<'_>) -> std::io::Result<bool> {
        if self.source_data.is_empty() {
            return Ok(true);
        }

        let len = rustix::io::write(fd, &self.source_data)?;
        self.source_data = self.source_data.split_off(len);

        Ok(self.source_data.is_empty())
    }

    pub fn destroy<D>(mut self, handle: &LoopHandle<'_, D>) {
        if let Some(token) = self.token.take() {
            handle.remove(token);
        }
    }
}

impl Drop for IncomingTransfer {
    fn drop(&mut self) {
        if self.token.is_some() {
            tracing::warn!(
                ?self,
                "IncomingTransfer freed before being removed from EventLoop"
            );
        }
    }
}

pub struct OutgoingTransfer {
    pub conn: Arc<RustConnection>,
    pub token: Option<RegistrationToken>,

    pub incr: bool,
    pub source_data: Vec<u8>,
    pub request: SelectionRequestEvent,

    pub property_set: bool,
    pub flush_property_on_delete: bool,
    /// The final 0-byte data chunk has been sent, denoting the completion of this transfer
    pub sent_finished: bool,
}

impl fmt::Debug for OutgoingTransfer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutgoingTransfer")
            .field("conn", &"...")
            .field("token", &self.token)
            .field("incr", &self.incr)
            .field("source_data", &self.source_data)
            .field("request", &self.request)
            .field("property_set", &self.property_set)
            .field("flush_property_on_delete", &self.flush_property_on_delete)
            .finish()
    }
}

impl OutgoingTransfer {
    pub fn flush_data(&mut self) -> Result<usize, ReplyOrIdError> {
        let len = std::cmp::min(self.source_data.len(), INCR_CHUNK_SIZE);

        if len == 0 {
            // This flush will complete the transfer
            self.sent_finished = true;
        }

        let mut data = self.source_data.split_off(len);
        std::mem::swap(&mut data, &mut self.source_data);

        self.conn.change_property8(
            PropMode::REPLACE,
            self.request.requestor,
            self.request.property,
            self.request.target,
            &data,
        )?;
        self.conn.flush()?;

        let remaining = self.source_data.len();
        self.property_set = true;
        Ok(remaining)
    }

    pub fn destroy<D>(mut self, handle: &LoopHandle<'_, D>) {
        if let Some(token) = self.token.take() {
            handle.remove(token);
        }
    }
}

impl Drop for OutgoingTransfer {
    fn drop(&mut self) {
        if self.token.is_some() {
            tracing::warn!(
                ?self,
                "OutgoingTransfer freed before being removed from EventLoop"
            );
        }
    }
}

impl XWmSelection {
    pub fn new(
        conn: &Arc<RustConnection>,
        screen: &Screen,
        atoms: &Atoms,
        atom: Atom,
    ) -> Result<Self, ReplyOrIdError> {
        let window = conn.generate_id()?;
        conn.create_window(
            screen.root_depth,
            window,
            screen.root,
            0,
            0,
            10,
            10,
            0,
            WindowClass::INPUT_OUTPUT,
            screen.root_visual,
            &CreateWindowAux::new().event_mask(EventMask::PROPERTY_CHANGE),
        )?;

        if atom == atoms.CLIPBOARD {
            conn.set_selection_owner(window, atoms.CLIPBOARD_MANAGER, x11rb::CURRENT_TIME)?;
        }
        conn.xfixes_select_selection_input(
            window,
            atom,
            SelectionEventMask::SET_SELECTION_OWNER
                | SelectionEventMask::SELECTION_WINDOW_DESTROY
                | SelectionEventMask::SELECTION_CLIENT_CLOSE,
        )?;
        conn.flush()?;

        debug!(
            selection_window = ?window,
            ?atom,
            "Selection init",
        );

        Ok(XWmSelection {
            atom,
            conn: conn.clone(),
            atoms: *atoms,
            window: OwnedX11Window::new(window, conn),
            owner: x11rb::NONE,
            mime_types: Vec::new(),
            timestamp: x11rb::CURRENT_TIME,
            pending_transfers: Arc::new(Mutex::new(Pending::default())),
            incoming: HashMap::new(),
            outgoing: HashMap::new(),
        })
    }

    pub fn window_destroyed<D>(&mut self, window: &X11Window, loop_handle: &LoopHandle<'_, D>) -> bool {
        (if let Some(transfer) = self.incoming.remove(window) {
            transfer.destroy(loop_handle);
            true
        } else {
            false
        }) || (if let Some(transfer) = self.outgoing.remove(window) {
            transfer.destroy(loop_handle);
            true
        } else {
            false
        }) || self.pending_transfers.lock().unwrap().remove(window).is_some()
    }

    /// Removes every transfer's source from the loop and drops the reads still asked of the owner.
    pub fn end_transfers(&mut self, remove: &dyn Fn(RegistrationToken)) {
        for (_, mut transfer) in self.incoming.drain() {
            if let Some(token) = transfer.token.take() {
                remove(token);
            }
        }
        for (_, mut transfer) in self.outgoing.drain() {
            if let Some(token) = transfer.token.take() {
                remove(token);
            }
        }
        self.pending_transfers.lock().unwrap().clear();
    }

    pub fn has_window(&self, window: &X11Window) -> bool {
        self.window == *window
            || self.incoming.contains_key(window)
            || self.pending_transfers.lock().unwrap().contains_key(window)
    }

    pub fn type_(&self) -> Option<SelectionTarget> {
        match self.atom {
            x if x == self.atoms.CLIPBOARD => Some(SelectionTarget::Clipboard),
            x if x == self.atoms.PRIMARY => Some(SelectionTarget::Primary),
            _ => None,
        }
    }
}

pub enum OutgoingAction {
    Done,
    DoneReading,
    WaitForReadable,
}

pub fn read_selection_callback(
    conn: &RustConnection,
    atoms: &Atoms,
    fd: BorrowedFd<'_>,
    transfer: &mut OutgoingTransfer,
) -> Result<OutgoingAction, ReplyOrIdError> {
    let mut buf = [0; INCR_CHUNK_SIZE];
    let Ok(len) = rustix::io::read(fd, &mut buf) else {
        debug!(
            requestor = transfer.request.requestor,
            "File descriptor closed, aborting transfer."
        );
        send_selection_notify_resp(conn, &transfer.request, false)?;
        return Ok(OutgoingAction::Done);
    };
    trace!(
        requestor = transfer.request.requestor,
        "Transfer became readable, read {} bytes", len
    );

    transfer.source_data.extend_from_slice(&buf[..len]);
    if transfer.source_data.len() >= INCR_CHUNK_SIZE {
        if !transfer.incr {
            // start incr transfer
            trace!(
                requestor = transfer.request.requestor,
                "Transfer became incremental",
            );
            watch_property_deletes(conn, transfer.request.requestor)?;
            conn.change_property32(
                PropMode::REPLACE,
                transfer.request.requestor,
                transfer.request.property,
                atoms.INCR,
                &[INCR_CHUNK_SIZE as u32],
            )?;
            conn.flush()?;
            transfer.incr = true;
            transfer.property_set = true;
            transfer.flush_property_on_delete = true;
            send_selection_notify_resp(conn, &transfer.request, true)?;
        } else if transfer.property_set {
            // got more bytes, waiting for property delete
            transfer.flush_property_on_delete = true;
        } else {
            // got more bytes, property deleted
            let len = transfer.flush_data()?;
            trace!(
                requestor = transfer.request.requestor,
                "Send data chunk: {} bytes", len
            );
        }
    }

    if len == 0 {
        if transfer.incr {
            debug!("Incr transfer completed");
            if !transfer.property_set {
                let len = transfer.flush_data()?;
                trace!(
                    requestor = transfer.request.requestor,
                    "Send data chunk: {} bytes", len
                );
            }
            transfer.flush_property_on_delete = true;
            Ok(OutgoingAction::DoneReading)
        } else {
            let len = transfer.flush_data()?;
            debug!("Non-Incr transfer completed with {} bytes", len);
            send_selection_notify_resp(conn, &transfer.request, true)?;
            Ok(OutgoingAction::Done)
        }
    } else {
        Ok(OutgoingAction::WaitForReadable)
    } // nothing to be done, buffered the bytes
}

/// An incremental transfer sends each chunk once the requestor deletes the property, so the
/// window manager needs its PropertyNotify events. A requestor window it never selected them on,
/// such as GTK's InputOnly selection window, would stall the transfer after the first chunk.
fn watch_property_deletes(conn: &RustConnection, requestor: X11Window) -> Result<(), ReplyOrIdError> {
    let mask = conn.get_window_attributes(requestor)?.reply()?.your_event_mask;
    if !mask.contains(EventMask::PROPERTY_CHANGE) {
        conn.change_window_attributes(
            requestor,
            &ChangeWindowAttributesAux::new().event_mask(mask | EventMask::PROPERTY_CHANGE),
        )?;
    }
    Ok(())
}

pub enum IncomingAction {
    Done,
    WaitForProperty,
    WaitForWritable,
}

pub fn write_selection_callback(
    fd: BorrowedFd<'_>,
    conn: &RustConnection,
    atoms: &Atoms,
    transfer: &mut IncomingTransfer,
) -> Result<IncomingAction, ReplyOrIdError> {
    match transfer.write_selection(fd) {
        Ok(true) => {
            if transfer.incr {
                conn.delete_property(*transfer.window, atoms._WL_SELECTION)?;
                Ok(IncomingAction::WaitForProperty)
            } else {
                debug!(?transfer, "Non-Incr Transfer complete!");
                Ok(IncomingAction::Done)
            }
        }
        Ok(false) => Ok(IncomingAction::WaitForWritable),
        Err(err) => {
            warn!(?err, "Transfer errored");
            if transfer.incr {
                // even if it failed, we still need to drain the incr transfer
                conn.delete_property(*transfer.window, atoms._WL_SELECTION)?;
                Ok(IncomingAction::WaitForProperty)
            } else {
                Ok(IncomingAction::Done)
            }
        }
    }
}

pub fn send_selection_notify_resp(
    conn: &RustConnection,
    req: &SelectionRequestEvent,
    success: bool,
) -> Result<(), ReplyOrIdError> {
    conn.send_event(
        false,
        req.requestor,
        EventMask::NO_EVENT,
        SelectionNotifyEvent {
            response_type: SELECTION_NOTIFY_EVENT,
            sequence: 0,
            time: req.time,
            requestor: req.requestor,
            selection: req.selection,
            target: req.target,
            property: if success {
                req.property
            } else {
                AtomEnum::NONE.into()
            },
        },
    )?;
    conn.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;

    #[test]
    fn a_silent_x11_owner_keeps_at_most_256_transfers() {
        const OWNER: X11Window = 1000;
        let start = Instant::now();
        let mut pending = Pending::default();
        let mut readers = HashMap::new();
        for window in 0..300u32 {
            let writer = [0, 299].contains(&window).then(|| {
                let (reader, writer) = std::io::pipe().unwrap();
                readers.insert(window, reader);
                OwnedFd::from(writer)
            });
            let at = start + Duration::from_millis(window.into());
            pending.insert_at(window, writer, OWNER, PENDING_DEADLINE, at);
        }
        assert_eq!(pending.reads.len(), PENDING_MAX);
        assert!(!pending.contains_key(&43) && pending.contains_key(&44) && pending.contains_key(&299));
        let mut read = Vec::new();
        assert_eq!(
            readers.get_mut(&0).unwrap().read_to_end(&mut read).unwrap(),
            0,
            "the oldest read's pipe is closed"
        );

        assert!(pending.arm());
        assert!(!pending.arm(), "one timer per selection");
        let next = pending.expire(start + PENDING_DEADLINE + Duration::from_millis(280));
        assert_eq!(next, Some(start + PENDING_DEADLINE + Duration::from_millis(281)));
        assert_eq!(pending.reads.len(), 19);
        assert_eq!(pending.expire(start + PENDING_DEADLINE * 2), None);
        assert!(pending.reads.is_empty());
        assert_eq!(readers.get_mut(&299).unwrap().read_to_end(&mut read).unwrap(), 0);
        pending.disarm();
        pending.insert(7, None, OWNER, PENDING_DEADLINE);
        assert!(pending.arm(), "a read after the timer stopped starts another");
        pending.clear();

        let (long, short) = (0, 1);
        pending.insert_at(long, None, OWNER, DROP_DEADLINE, start);
        assert_eq!(pending.expire(start), Some(start + PENDING_DEADLINE));
        let joined = start + PENDING_DEADLINE / 2;
        pending.insert_at(short, None, OWNER + 1, PENDING_DEADLINE, joined);
        assert_eq!(pending.expire(joined), Some(joined + PENDING_DEADLINE));
        pending.expire(joined + PENDING_DEADLINE);
        assert!(pending.contains_key(&long) && !pending.contains_key(&short));
        pending.owner_gone(OWNER + 1);
        assert!(pending.contains_key(&long), "another owner went");
        let last = start + DROP_DEADLINE - Duration::from_secs(1);
        assert_eq!(pending.expire(last), Some(start + DROP_DEADLINE));
        pending.owner_gone(OWNER);
        assert!(pending.reads.is_empty());
    }
}
