// The transaction model for handling surface states in Smithay
//
// The caching logic in `cache.rs` provides surfaces with a queue of
// pending states identified with numeric commit ids, allowing the compositor
// to precisely control *when* a state become active. This file is the second
// half: these identified states are grouped into transactions, which allow the
// synchronization of updates across surfaces.
//
// There are 2 main cases when the state of multiple surfaces must be updated
// atomically:
// - synchronized subsurface must have their state updated at the same time as their parents
// - The upcoming `wp_transaction` protocol
//
// In these situations, the individual states in a surface queue are grouped into a transaction
// and are all applied atomically when the transaction itself is applied. The logic for creating
// new transactions is currently the following:
//
// - Each surface has an implicit "pending" transaction, into which its newly committed state is
//   recorded
// - Furthermore, on commit, the pending transaction of all synchronized child subsurfaces is merged
//   into the current surface's pending transaction, and a new implicit transaction is started for those
//   children (logic is implemented in `handlers.rs`, in `PrivateSurfaceData::commit`).
// - Then, still on commit, if the surface is not a synchronized subsurface, its pending transaction is
//   directly applied
//
// This last step will change once we have support for explicit synchronization (and further in the future,
// of the wp_transaction protocol). Explicit synchronization introduces a notion of blockers: the transaction
// cannot be applied before all blockers are released, and thus must wait for it to be the case.
//
// For those situations, the (currently unused) `TransactionQueue` will come into play. It is a per-client
// queue of transactions, that stores and applies them by both respecting their topological order
// (ensuring that for each surface, states are applied in the correct order) and that all transactions
// wait before all their blockers are resolved to be merged. If a blocker is cancelled, the whole transaction
// it blocks is cancelled as well, and simply dropped. Thanks to the logic of `Cache::apply_state`, the
// associated state will be applied automatically when the next valid transaction is applied, ensuring
// global coherence.

// A significant part of the logic of this module is not yet used,
// but will be once proper transaction & blockers support is
// added to smithay
use std::{
    collections::HashSet,
    fmt,
    sync::{Arc, Mutex, atomic::AtomicBool},
};

use wayland_server::{DisplayHandle, Resource, Weak, backend::ObjectId, protocol::wl_surface::WlSurface};

use crate::utils::Serial;

use super::{CompositorHandler, tree::PrivateSurfaceData};

/// Types potentially blocking state changes
pub trait Blocker {
    /// Retrieve the current state of the blocker
    fn state(&self) -> BlockerState;
}

/// States of a [`Blocker`]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockerState {
    /// The block is pending and not resolved yet
    Pending,
    /// The block got released and changes can be applied
    Released,
    /// The block got cancelled and changes should be discarded
    Cancelled,
}

/// A simple [`Blocker`] barrier
#[derive(Debug, Clone)]
pub struct Barrier(Arc<AtomicBool>);

impl PartialEq for Barrier {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Barrier {}

impl Barrier {
    /// Initialize a new [`Barrier`] with the provided state
    pub fn new(signaled: bool) -> Self {
        Self(Arc::new(AtomicBool::new(signaled)))
    }

    /// Query if this barrier has been signaled
    #[inline]
    pub fn is_signaled(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Signal this barrier
    #[inline]
    pub fn signal(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Release)
    }
}

impl Blocker for Barrier {
    fn state(&self) -> BlockerState {
        if self.is_signaled() {
            BlockerState::Released
        } else {
            BlockerState::Pending
        }
    }
}

#[derive(Default)]
struct TransactionState {
    surfaces: Vec<(Weak<WlSurface>, Serial)>,
    blockers: Vec<Box<dyn Blocker + Send>>,
}

impl TransactionState {
    fn insert(&mut self, surface: WlSurface, id: Serial) {
        if let Some(place) = self.surfaces.iter_mut().find(|place| place.0 == surface) {
            // the surface is already in the list, update the serial
            if place.1 < id {
                place.1 = id;
            }
        } else {
            // the surface is not in the list, insert it
            self.surfaces.push((surface.downgrade(), id));
        }
    }
}

enum TransactionInner {
    Data(TransactionState),
    Fused(Arc<Mutex<TransactionInner>>),
}

pub(crate) struct PendingTransaction {
    inner: Arc<Mutex<TransactionInner>>,
}

impl Default for PendingTransaction {
    fn default() -> Self {
        PendingTransaction {
            inner: Arc::new(Mutex::new(TransactionInner::Data(Default::default()))),
        }
    }
}

impl PendingTransaction {
    fn with_inner_state<T, F: FnOnce(&mut TransactionState) -> T>(&self, f: F) -> T {
        let mut next = self.inner.clone();
        loop {
            let tmp = match *next.lock().unwrap() {
                TransactionInner::Data(ref mut state) => return f(state),
                TransactionInner::Fused(ref into) => into.clone(),
            };
            next = tmp;
        }
    }

    pub(crate) fn insert_state(&self, surface: WlSurface, id: Serial) {
        self.with_inner_state(|state| state.insert(surface, id))
    }

    pub(crate) fn add_blocker<B: Blocker + Send + 'static>(&self, blocker: B) {
        self.with_inner_state(|state| state.blockers.push(Box::new(blocker) as Box<_>))
    }

    pub(crate) fn is_same_as(&self, other: &PendingTransaction) -> bool {
        let ptr1 = self.with_inner_state(|state| state as *const _);
        let ptr2 = other.with_inner_state(|state| state as *const _);
        ptr1 == ptr2
    }

    pub(crate) fn merge_into(&self, into: &PendingTransaction) {
        if self.is_same_as(into) {
            // nothing to do
            return;
        }
        // extract our pending surfaces and change our link
        let mut next = self.inner.clone();
        let my_state;
        loop {
            let tmp = {
                let mut guard = next.lock().unwrap();
                match *guard {
                    TransactionInner::Data(ref mut state) => {
                        my_state = std::mem::take(state);
                        *guard = TransactionInner::Fused(into.inner.clone());
                        break;
                    }
                    TransactionInner::Fused(ref into) => into.clone(),
                }
            };
            next = tmp;
        }
        // fuse our surfaces into our new transaction state
        self.with_inner_state(|state| {
            for (surface, id) in my_state.surfaces {
                if let Ok(surface) = surface.upgrade() {
                    state.insert(surface, id);
                }
            }
            state.blockers.extend(my_state.blockers);
        });
    }

    pub(crate) fn finalize(mut self) -> Transaction {
        // When finalizing a transaction, this *must* be the last handle to this transaction
        loop {
            let inner = match Arc::try_unwrap(self.inner) {
                Ok(mutex) => mutex.into_inner().unwrap(),
                Err(_) => panic!("Attempting to finalize a transaction but handle is not the last."),
            };
            match inner {
                TransactionInner::Data(TransactionState {
                    surfaces, blockers, ..
                }) => return Transaction { surfaces, blockers },
                TransactionInner::Fused(into) => self.inner = into,
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Transaction {
    surfaces: Vec<(Weak<WlSurface>, Serial)>,
    blockers: Vec<Box<dyn Blocker + Send>>,
}

impl fmt::Debug for Box<dyn Blocker + Send> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Blocker").field("state", &self.state()).finish()
    }
}

impl Transaction {
    /// Computes the global state of the transaction with regard to its blockers
    ///
    /// The logic is:
    ///
    /// - if at least one blocker is cancelled, the transaction is cancelled
    /// - otherwise, if at least one blocker is pending, the transaction is pending
    /// - otherwise, all blockers are released, and the transaction is also released
    pub(crate) fn state(&self) -> BlockerState {
        // In case all of our surfaces have been destroyed we can cancel this transaction
        // as we won't apply its state anyway
        if !self.surfaces.iter().any(|surface| surface.0.is_alive()) {
            return BlockerState::Cancelled;
        }

        use BlockerState::*;
        self.blockers
            .iter()
            .fold(Released, |acc, blocker| match (acc, blocker.state()) {
                (Cancelled, _) | (_, Cancelled) => Cancelled,
                (Pending, _) | (_, Pending) => Pending,
                (Released, Released) => Released,
            })
    }

    pub(crate) fn apply<C: CompositorHandler + 'static>(self, dh: &DisplayHandle, state: &mut C) {
        for (surface, id) in self.surfaces {
            let Ok(surface) = surface.upgrade() else {
                continue;
            };

            PrivateSurfaceData::with_states(&surface, |states| {
                states.cached_state.apply_state(id, dh);
            });

            PrivateSurfaceData::invoke_post_commit_hooks::<C>(state, dh, &surface);

            tracing::trace!("Calling user implementation for wl_surface.commit");

            state.commit(&surface);
        }
    }
}

// This queue should be per-client
#[derive(Debug, Default)]
pub(crate) struct TransactionQueue {
    transactions: Vec<Transaction>,
    // the surfaces of `transactions` that lived when these joined
    waiting: HashSet<ObjectId>,
}

impl TransactionQueue {
    /// Returns `t` when it can be applied at once, `None` when it is cancelled or joins the queue.
    pub(crate) fn push(&mut self, t: Transaction) -> Option<Transaction> {
        let state = t.state();
        if state == BlockerState::Cancelled {
            return None;
        }
        // a surface that already waits is a dependency on the earlier transaction
        let live = || {
            t.surfaces
                .iter()
                .filter(|(s, _)| s.is_alive())
                .map(|(s, _)| s.id())
        };
        if state == BlockerState::Released && !live().any(|id| self.waiting.contains(&id)) {
            return Some(t);
        }
        self.waiting.extend(live());
        self.transactions.push(t);
        None
    }

    pub(crate) fn take_ready(&mut self) -> Vec<Transaction> {
        self.waiting.clear();
        let transactions = std::mem::take(&mut self.transactions);
        transactions.into_iter().filter_map(|t| self.push(t)).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::{io::Write, os::unix::net::UnixStream};

    use wayland_server::{Client, Display, backend::ClientData};

    use super::*;
    use crate::wayland::compositor::{
        CompositorClientState, CompositorState, SurfaceAttributes, SurfaceUserData, add_blocker,
        handlers::SubsurfaceState, with_states,
    };

    #[derive(Default)]
    struct TestClientData {
        compositor: CompositorClientState,
    }

    impl ClientData for TestClientData {}

    struct TestState {
        compositor: CompositorState,
        // each applied surface, with the number its commit had
        applied: Vec<(WlSurface, i32)>,
    }

    impl CompositorHandler for TestState {
        fn compositor_state(&mut self) -> &mut CompositorState {
            &mut self.compositor
        }
        fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
            &client.get_data::<TestClientData>().unwrap().compositor
        }
        fn commit(&mut self, surface: &WlSurface) {
            let number = with_states(surface, |s| {
                s.cached_state.get::<SurfaceAttributes>().current().buffer_scale
            });
            self.applied.push((surface.clone(), number));
        }
    }

    crate::delegate_dispatch2!(TestState);

    struct Setup {
        display: Display<TestState>,
        state: TestState,
        client: Client,
        peer: UnixStream,
    }

    impl Setup {
        fn new() -> Self {
            let display = Display::<TestState>::new().unwrap();
            let (server, peer) = UnixStream::pair().unwrap();
            let client = (display.handle())
                .insert_client(server, Arc::new(TestClientData::default()))
                .unwrap();
            let state = TestState {
                compositor: CompositorState::new::<TestState>(&display.handle()),
                applied: Vec::new(),
            };
            Setup {
                display,
                state,
                client,
                peer,
            }
        }

        fn surface(&self) -> WlSurface {
            SurfaceUserData::test_surface::<TestState>(&self.client, &self.display.handle())
        }

        fn synced_child(&self, parent: &WlSurface) -> WlSurface {
            let child = self.surface();
            PrivateSurfaceData::set_parent(&child, parent).unwrap();
            set_sync(&child, true);
            child
        }

        fn commit(&mut self, surface: &WlSurface, number: i32) {
            with_states(surface, |s| {
                s.cached_state.get::<SurfaceAttributes>().pending().buffer_scale = number;
            });
            PrivateSurfaceData::commit(surface, &self.display.handle(), &mut self.state);
        }

        fn commit_held(&mut self, surface: &WlSurface, number: i32) -> Barrier {
            let barrier = Barrier::new(false);
            add_blocker(surface, barrier.clone());
            self.commit(surface, number);
            barrier
        }

        fn clear(&mut self, barrier: &Barrier) {
            barrier.signal();
            self.walk();
        }

        fn walk(&mut self) {
            let client = self.client.clone();
            (self.state.client_compositor_state(&client))
                .blocker_cleared(&mut self.state, &self.display.handle());
        }

        fn destroy(&mut self, surface: &WlSurface) {
            // wl_surface.destroy, opcode 0, 8 bytes
            let request = [surface.id().protocol_id(), 8 << 16].map(u32::to_ne_bytes);
            self.peer.write_all(&request.concat()).unwrap();
            self.display.dispatch_clients(&mut self.state).unwrap();
        }

        fn applied(&mut self) -> Vec<(WlSurface, i32)> {
            std::mem::take(&mut self.state.applied)
        }
    }

    fn set_sync(surface: &WlSurface, sync: bool) {
        with_states(surface, |s| {
            let sub = s.data_map.get_or_insert_threadsafe(|| SubsurfaceState {
                sync: AtomicBool::new(sync),
            });
            sub.sync.store(sync, std::sync::atomic::Ordering::Release);
        });
    }

    #[test]
    fn commits_of_one_surface_apply_in_their_order() {
        let mut t = Setup::new();
        let (a, b) = (t.surface(), t.surface());
        let first = t.commit_held(&a, 1);
        t.commit(&a, 2);
        let second = t.commit_held(&a, 3);
        t.commit(&a, 4);
        t.commit(&b, 5);
        assert_eq!(t.applied(), [(b, 5)]);
        t.clear(&second);
        assert_eq!(t.applied(), []);
        let third = t.commit_held(&a, 6);
        t.clear(&first);
        assert_eq!(t.applied(), [1, 2, 3, 4].map(|n| (a.clone(), n)));
        t.commit(&a, 7);
        assert_eq!(t.applied(), []);
        t.clear(&third);
        t.commit(&a, 8);
        assert_eq!(t.applied(), [6, 7, 8].map(|n| (a.clone(), n)));
    }

    #[test]
    fn a_parent_and_its_synced_child_apply_together() {
        let mut t = Setup::new();
        let parent = t.surface();
        let child = t.synced_child(&parent);
        let held = t.commit_held(&child, 1);
        t.commit(&parent, 1);
        t.commit(&parent, 2);
        set_sync(&child, false);
        t.commit(&child, 3);
        assert_eq!(t.applied(), []);
        t.clear(&held);
        // the parent's second commit takes the child along again
        let order = [(&child, 1), (&parent, 1), (&child, 1), (&parent, 2), (&child, 3)];
        assert_eq!(t.applied(), order.map(|(s, n)| (s.clone(), n)));
    }

    #[test]
    fn a_dead_surface_holds_nothing_back() {
        let mut t = Setup::new();
        let (stuck, parent) = (t.surface(), t.surface());
        let child = t.synced_child(&stuck);
        t.commit_held(&stuck, 1);
        PrivateSurfaceData::unset_parent(&child);
        PrivateSurfaceData::set_parent(&child, &parent).unwrap();
        t.commit(&parent, 2);
        t.destroy(&child);
        let next = t.surface();
        assert_eq!(next.id().protocol_id(), child.id().protocol_id());
        t.commit(&next, 3);
        // the dead surface still waits, the one with its number does not
        assert_eq!(t.applied(), [(next, 3)]);
        t.walk();
        assert_eq!(t.applied(), [(parent, 2)]);
    }

    #[test]
    fn waiting_commits_go_with_their_client() {
        let mut t = Setup::new();
        let (a, b) = (t.surface(), t.surface());
        let (first, never) = (t.commit_held(&a, 1), t.commit_held(&b, 1));
        t.commit(&a, 2);
        first.signal();
        t.peer.shutdown(std::net::Shutdown::Both).unwrap();
        t.display.dispatch_clients(&mut t.state).unwrap();
        t.walk();
        assert_eq!(t.applied(), []);
        assert_eq!(Arc::strong_count(&never.0), 1, "its commit left the queue");
    }
}
