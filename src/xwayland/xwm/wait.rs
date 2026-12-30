//! Tells the compositor while its event loop may be waiting for the X server.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

type Observer = Rc<dyn Fn(bool)>;

thread_local! {
    static OBSERVER: RefCell<Option<Observer>> = const { RefCell::new(None) };
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Calls `observer` with true as this thread starts work that may wait for replies of the X
/// server, and with false once that work is done. `None` ends that.
///
/// Such a wait has no limit, and an X client that keeps the server busy lasts it out: a
/// compositor can time the work and end the server, which turns the pending replies into errors.
/// The work covers [`X11Wm::start_wm`](super::X11Wm::start_wm), each X event with what
/// [`XwmHandler`](super::XwmHandler) does for it, selection transfers, drags over X11 windows,
/// [`X11Wm::set_input_focus`](super::X11Wm::set_input_focus) and
/// [`X11Surface::get_client_pid`](super::X11Surface::get_client_pid).
pub fn observe_server_waits(observer: Option<Rc<dyn Fn(bool)>>) {
    OBSERVER.set(observer);
}

/// Work that may wait for the X server, until dropped. Nested stretches count as one.
pub(super) struct ServerWait(());

impl ServerWait {
    pub(super) fn begin() -> Self {
        if DEPTH.replace(DEPTH.get() + 1) == 0 {
            tell(true);
        }
        ServerWait(())
    }
}

impl Drop for ServerWait {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get() - 1);
        if DEPTH.get() == 0 {
            tell(false);
        }
    }
}

fn tell(waiting: bool) {
    let observer = OBSERVER.with_borrow(Clone::clone);
    if let Some(observer) = observer {
        observer(waiting);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_waits_are_told_once() {
        let told = Rc::new(RefCell::new(Vec::new()));
        let heard = told.clone();
        observe_server_waits(Some(Rc::new(move |waiting| heard.borrow_mut().push(waiting))));
        {
            let _outer = ServerWait::begin();
            drop(ServerWait::begin());
            assert_eq!(*told.borrow(), [true]);
        }
        assert_eq!(*told.borrow(), [true, false]);
        observe_server_waits(None);
        drop(ServerWait::begin());
        assert_eq!(told.borrow().len(), 2);
    }
}
