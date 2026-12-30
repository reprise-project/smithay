//! Helper utilities for using x11rb as an event source in calloop.
//!
//! The primary use for this module is XWayland integration but is also widely useful for an X11
//! backend in a compositor.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, Weak},
    thread::{JoinHandle, spawn},
    time::{Duration, Instant},
};

use tracing::{error, warn};
use x11rb::{
    connection::Connection as _,
    errors::ConnectionError,
    protocol::{
        Event,
        xproto::{Atom, CLIENT_MESSAGE_EVENT, ClientMessageEvent, ConnectionExt as _, EventMask, Window},
    },
    rust_connection::RustConnection,
};

use calloop::{
    EventSource, Poll, PostAction, Readiness, Token, TokenFactory,
    channel::Event as ChannelEvent,
    ping::{Ping, PingError, PingSource, make_ping},
};

/// With more events waiting than this the server is grabbed, as a client that never pauses would fill
/// the memory. Programs that pause stay far below it: at most 36 waited, while Steam started.
const MAX_WAITING: usize = 1024;

/// How long the events of one turn may take, so that the loop's other sources get theirs.
const TURN: Duration = Duration::from_millis(5);

/// Grabs of the X server by one connection. They nest here: the server ends all of them with the
/// first `UngrabServer`.
#[derive(Debug)]
pub struct ServerGrabs {
    connection: Arc<RustConnection>,
    held: Mutex<u32>,
}

impl ServerGrabs {
    /// None held yet.
    pub fn new(connection: Arc<RustConnection>) -> Arc<Self> {
        Arc::new(Self {
            connection,
            held: Mutex::new(0),
        })
    }

    /// Queues a grab that lasts until it is dropped.
    pub fn grab(self: &Arc<Self>) -> Result<ServerGrab, ConnectionError> {
        let mut held = self.held.lock().unwrap();
        if *held == 0 {
            self.connection.grab_server()?;
        }
        *held += 1;
        Ok(ServerGrab(self.clone()))
    }
}

/// A grab of the X server, see [`ServerGrabs`].
#[derive(Debug)]
pub struct ServerGrab(Arc<ServerGrabs>);

impl Drop for ServerGrab {
    fn drop(&mut self) {
        let mut held = self.0.held.lock().unwrap();
        *held -= 1;
        if *held == 0 {
            let _ = self.0.connection.ungrab_server();
            let _ = self.0.connection.flush();
        }
    }
}

/// The events that the thread read and the event loop did not take yet.
#[derive(Debug, Default)]
struct Waiting {
    events: VecDeque<ChannelEvent<Event>>,
    /// Keeps X clients from sending until all `events` are taken.
    grab: Option<ServerGrab>,
}

/// Integration of an x11rb X11 connection with calloop.
///
/// It works by spawning an extra thread that reads events from the X11 connection and queues them
/// for the event loop.
///
/// See [1] for why this extra thread is necessary. The single-thread solution proposed on that
/// page does not work with calloop, since it requires checking something on every main loop
/// iteration. Calloop only allows "when an FD becomes readable".
///
/// [1]: https://docs.rs/x11rb/0.8.1/x11rb/event_loop_integration/index.html#threads-and-races
#[derive(Debug)]
pub struct X11Source {
    connection: Arc<RustConnection>,
    waiting: Option<Arc<Mutex<Waiting>>>,
    ping: Ping,
    wake: PingSource,
    event_thread: Option<JoinHandle<()>>,
    close_window: Window,
    close_type: Atom,
}

impl X11Source {
    /// Create a new X11 source.
    ///
    /// The returned instance will use `SendRequest` to cause a `ClientMessageEvent` to be sent to
    /// the given window with the given type. The expectation is that this is a window that was
    /// created by us. Thus, the event reading thread will wake up and check an internal exit flag,
    /// then exit.
    ///
    /// Without `grabs`, X clients are never slowed down to what the event loop takes.
    pub fn new(
        connection: Arc<RustConnection>,
        close_window: Window,
        close_type: Atom,
        grabs: Option<Arc<ServerGrabs>>,
    ) -> Self {
        let (ping, wake) = make_ping().expect("Failed to create a Ping.");
        let waiting = Arc::<Mutex<Waiting>>::default();
        let event_thread = Some(spawn({
            let (conn, waiting, ping) = (connection.clone(), Arc::downgrade(&waiting), ping.clone());
            move || run_event_thread(conn, waiting, ping, grabs)
        }));

        Self {
            connection,
            waiting: Some(waiting),
            ping,
            wake,
            event_thread,
            close_window,
            close_type,
        }
    }
}

impl Drop for X11Source {
    fn drop(&mut self) {
        // Signal the worker thread to exit by dropping the queue.
        self.waiting.take();

        // Send an event to wake up the worker so that it actually exits
        let event = ClientMessageEvent {
            response_type: CLIENT_MESSAGE_EVENT,
            format: 8,
            sequence: 0,
            window: self.close_window,
            type_: self.close_type,
            data: [0; 20].into(),
        };

        let _ = self
            .connection
            .send_event(false, self.close_window, EventMask::NO_EVENT, event);
        let _ = self.connection.flush();

        // Wait for the worker thread to exit
        self.event_thread.take().map(|handle| handle.join());
    }
}

impl EventSource for X11Source {
    type Event = ChannelEvent<Event>;
    type Metadata = ();
    type Ret = ();
    type Error = PingError;

    #[profiling::function]
    fn process_events<C>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: C,
    ) -> Result<PostAction, PingError>
    where
        C: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        let Some(waiting) = &self.waiting else {
            return Ok(PostAction::Remove);
        };
        let (start, ping) = (Instant::now(), &self.ping);
        let mut closed = false;
        self.wake.process_events(readiness, token, |(), &mut ()| {
            while start.elapsed() < TURN {
                let event = {
                    let mut waiting = waiting.lock().unwrap();
                    let event = waiting.events.pop_front();
                    if event.is_none() {
                        waiting.grab = None;
                    }
                    event
                };
                let Some(event) = event else { return };
                closed = matches!(event, ChannelEvent::Closed);
                if closed {
                    warn!("Event thread exited");
                }
                callback(event, &mut ());
                if closed {
                    return;
                }
            }
            ping.ping();
        })?;
        Ok(if closed {
            PostAction::Remove
        } else {
            PostAction::Continue
        })
    }

    fn register(&mut self, poll: &mut Poll, factory: &mut TokenFactory) -> calloop::Result<()> {
        self.wake.register(poll, factory)
    }

    fn reregister(&mut self, poll: &mut Poll, factory: &mut TokenFactory) -> calloop::Result<()> {
        self.wake.reregister(poll, factory)
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.wake.unregister(poll)
    }
}

/// This thread reads X11 events from the connection and queues them.
///
/// This is run in an extra thread since sending an X11 request or waiting for the reply to an X11
/// request can both read X11 events from the underlying socket which are then saved in the
/// RustConnection. Thus, readability of the underlying socket is not enough to guarantee we do not
/// miss wakeups.
///
/// This thread will call wait_for_event(). RustConnection then ensures internally to wake us up
/// when an event arrives. So far, this seems to be the only safe way to integrate x11rb with
/// calloop.
fn run_event_thread(
    connection: Arc<RustConnection>,
    waiting: Weak<Mutex<Waiting>>,
    ping: Ping,
    grabs: Option<Arc<ServerGrabs>>,
) {
    loop {
        let event = match connection.wait_for_event() {
            Ok(event) => ChannelEvent::Msg(event),
            Err(err) => {
                // Connection errors are most likely permanent. Thus, exit the thread.
                error!("Event thread exiting due to connection error {}", err);
                ChannelEvent::Closed
            }
        };
        let closed = matches!(event, ChannelEvent::Closed);
        // The queue is dropped in X11Source's Drop impl.
        let Some(waiting) = waiting.upgrade() else { break };
        let mut waiting = waiting.lock().unwrap();
        waiting.events.push_back(event);
        let grab = waiting.events.len() > MAX_WAITING && waiting.grab.is_none();
        if grab {
            waiting.grab = grabs.as_ref().and_then(|grabs| grabs.grab().ok());
        }
        drop(waiting);
        if grab {
            // Not under the lock, which the event loop takes.
            let _ = connection.flush();
        }
        ping.ping();
        if closed {
            break;
        }
    }
}
