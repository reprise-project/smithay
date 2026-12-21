// TODO calloop source
// - poll POLLHUP/POLLIN on close_fd
// - poll for accept

use calloop::{
    EventSource, Interest, Mode, Poll, PostAction, Readiness, Token, TokenFactory, generic::Generic,
};
use rustix::{
    event::{PollFd, PollFlags, Timespec, poll},
    fs::{FileType, fstat},
};
use std::{
    io,
    os::unix::{
        io::OwnedFd,
        net::{UnixListener, UnixStream},
    },
};

/// Clients accepted per wake; the level-triggered listen fd wakes again for the rest, so a
/// connect loop cannot hold the event loop inside `process_events`.
const ACCEPT_BATCH: usize = 8;

/// Security context listener event source.
///
/// This implements [`EventSource`] and may be inserted into an event loop. An accept error
/// other than `WouldBlock` is returned from `process_events`, or removes the source when `close_fd`
/// hung up.
#[derive(Debug)]
pub struct SecurityContextListenerSource {
    listen_fd: Generic<UnixListener>,
    close_fd: Generic<OwnedFd>,
}

impl SecurityContextListenerSource {
    pub(super) fn new(listen_fd: UnixListener, close_fd: OwnedFd) -> io::Result<Self> {
        if !matches!(
            FileType::from_raw_mode(fstat(&close_fd)?.st_mode),
            FileType::Fifo | FileType::Socket
        ) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "close_fd is neither a pipe nor a socket",
            ));
        }
        listen_fd.set_nonblocking(true)?;
        let listen_fd = Generic::new(listen_fd, Interest::READ, Mode::Level);
        // close_fd.set_nonblocking(true);
        // XXX POLLHUP
        let close_fd = Generic::new(close_fd, Interest::READ, Mode::Level);
        Ok(Self { listen_fd, close_fd })
    }
}

/// Whether the close event of `close_fd` is due.
fn hung_up(close_fd: &OwnedFd) -> bool {
    let mut fds = [PollFd::new(close_fd, PollFlags::IN)];
    poll(
        &mut fds,
        Some(&Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        }),
    )
    .is_ok_and(|ready| ready > 0)
}

impl EventSource for SecurityContextListenerSource {
    type Event = UnixStream;
    type Metadata = ();
    type Ret = ();
    type Error = io::Error;

    fn process_events<F: FnMut(Self::Event, &mut ())>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: F,
    ) -> io::Result<PostAction> {
        let close_fd = &self.close_fd;
        let accepted = self.listen_fd.process_events(readiness, token, |_, socket| {
            for _ in 0..ACCEPT_BATCH {
                match socket.accept() {
                    Ok((stream, _)) => callback(stream, &mut ()),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        break;
                    }
                    // A caller that disables the source on an error loses the close event of the same
                    // wake, and would again each time it enables the source.
                    Err(_) if hung_up(close_fd.get_ref()) => return Ok(PostAction::Remove),
                    // The listen fd is level-triggered, so swallowing the error would wake the
                    // loop again at once; the caller decides whether to pause or remove the source.
                    Err(err) => return Err(err),
                }
            }
            Ok(PostAction::Continue)
        })?;
        if let PostAction::Remove = accepted {
            return Ok(accepted);
        }

        self.close_fd
            .process_events(readiness, token, |_, _fd| Ok(PostAction::Remove))
    }

    fn register(&mut self, poll: &mut Poll, token_factory: &mut TokenFactory) -> calloop::Result<()> {
        self.listen_fd.register(poll, token_factory)?;
        self.close_fd.register(poll, token_factory)
    }

    fn reregister(&mut self, poll: &mut Poll, token_factory: &mut TokenFactory) -> calloop::Result<()> {
        self.listen_fd.reregister(poll, token_factory)?;
        self.close_fd.reregister(poll, token_factory)
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.close_fd.unregister(poll)?;
        self.listen_fd.unregister(poll)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calloop::EventLoop;
    use std::{cell::Cell, rc::Rc, time::Duration};

    fn listener() -> (tempfile::TempDir, std::path::PathBuf, UnixListener) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sock");
        let listener = UnixListener::bind(&path).unwrap();
        (dir, path, listener)
    }

    fn insert(event_loop: &EventLoop<'static, ()>, source: SecurityContextListenerSource) -> Rc<Cell<usize>> {
        let accepted = Rc::new(Cell::new(0));
        let count = accepted.clone();
        event_loop
            .handle()
            .insert_source(source, move |_stream, _, _| count.set(count.get() + 1))
            .unwrap();
        accepted
    }

    #[test]
    fn pending_connects_are_accepted_a_batch_per_wake() {
        let (_dir, path, listener) = listener();
        let (_close_write, close_read) = rustix::pipe::pipe().unwrap();
        let mut event_loop = EventLoop::<()>::try_new().unwrap();
        let accepted = insert(
            &event_loop,
            SecurityContextListenerSource::new(listener, close_read).unwrap(),
        );
        let _clients: Vec<_> = (0..20).map(|_| UnixStream::connect(&path).unwrap()).collect();

        let mut per_wake = Vec::new();
        for _ in 0..4 {
            let before = accepted.get();
            event_loop.dispatch(Duration::ZERO, &mut ()).unwrap();
            per_wake.push(accepted.get() - before);
        }
        assert_eq!(per_wake, [8, 8, 4, 0]);
    }

    #[test]
    fn hang_up_during_a_batch_removes_the_source() {
        let (_dir, path, listener) = listener();
        let (close_write, close_read) = rustix::pipe::pipe().unwrap();
        let mut event_loop = EventLoop::<()>::try_new().unwrap();
        let accepted = insert(
            &event_loop,
            SecurityContextListenerSource::new(listener, close_read).unwrap(),
        );
        let _clients: Vec<_> = (0..20).map(|_| UnixStream::connect(&path).unwrap()).collect();
        drop(close_write);

        event_loop.dispatch(Duration::ZERO, &mut ()).unwrap();
        assert_eq!(accepted.get(), ACCEPT_BATCH);
        event_loop.dispatch(Duration::ZERO, &mut ()).unwrap();
        assert_eq!(
            accepted.get(),
            ACCEPT_BATCH,
            "a removed source accepts no more clients"
        );
    }

    #[test]
    fn hang_up_with_a_failing_accept_removes_the_source() {
        // Its clients' addresses are not Unix ones, which fails each accept.
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = tcp.local_addr().unwrap();
        let (close_write, close_read) = rustix::pipe::pipe().unwrap();
        let mut event_loop = EventLoop::<()>::try_new().unwrap();
        let source =
            SecurityContextListenerSource::new(UnixListener::from(OwnedFd::from(tcp)), close_read).unwrap();
        insert(&event_loop, source);
        let _client = std::net::TcpStream::connect(addr).unwrap();
        event_loop
            .dispatch(Duration::ZERO, &mut ())
            .expect_err("an accept error is the caller's while the sandbox lives");

        let _client = std::net::TcpStream::connect(addr).unwrap();
        drop(close_write);
        event_loop.dispatch(Duration::ZERO, &mut ()).unwrap();
        std::net::TcpStream::connect(addr).expect_err("the removed source closed its socket");
    }
}
