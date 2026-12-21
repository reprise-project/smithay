use indexmap::IndexMap;

use super::{ElementInstanceState, ElementState, Id};

/// Finds the elements of a frame that were in the last one too, unchanged and in the same order
/// among each other.
///
/// Only their order counts and not their z-index, which shifts with every element that appears or
/// goes away above them. Any others are treated as gone from their old place and new in their new one.
#[derive(Debug, Default)]
pub(super) struct StackOrder {
    /// The z-index in the last frame of each element of this one, `None` for one that did not stay.
    last_z_index: Vec<Option<usize>>,
    /// Whether the element of the last frame with this z-index stayed.
    stayed: Vec<bool>,
    /// The element ending the best run of each length found so far.
    run_ends: Vec<usize>,
    /// The element before each one in its run.
    run_previous: Vec<Option<usize>>,
}

impl StackOrder {
    /// Start a frame following one that showed `last`.
    pub(super) fn begin(&mut self, last: &IndexMap<Id, ElementState>) {
        self.last_z_index.clear();
        self.stayed.clear();
        self.stayed
            .resize(last.values().map(|s| s.last_instances.len()).sum(), false);
    }

    /// Add the next element from the front, with the last state of its id.
    pub(super) fn push(&mut self, last: Option<&ElementState>, instance: &ElementInstanceState) {
        let last_z_index = last
            .into_iter()
            .flat_map(|s| &s.last_instances)
            .find(|(z_index, i)| i == instance && !self.stayed[*z_index])
            .map(|(z_index, _)| *z_index);
        if let Some(z_index) = last_z_index {
            self.stayed[z_index] = true;
        }
        self.last_z_index.push(last_z_index);
    }

    /// Drop the fewest elements that leave the others in their last order: raising one window over
    /// many restacks that window alone.
    pub(super) fn settle(&mut self) {
        if self.last_z_index.iter().flatten().is_sorted() {
            return;
        }

        // The longest increasing subsequence, by patience sorting.
        self.run_ends.clear();
        self.run_previous.clear();
        for (index, z_index) in self.last_z_index.iter().enumerate() {
            let Some(z_index) = z_index else {
                self.run_previous.push(None);
                continue;
            };
            let length = self
                .run_ends
                .partition_point(|end| self.last_z_index[*end] < Some(*z_index));
            self.run_previous
                .push(length.checked_sub(1).map(|l| self.run_ends[l]));
            match self.run_ends.get_mut(length) {
                Some(end) => *end = index,
                None => self.run_ends.push(index),
            }
        }

        let mut next = self.run_ends.last().copied();
        for index in (0..self.last_z_index.len()).rev() {
            if next == Some(index) {
                next = self.run_previous[index];
            } else if let Some(z_index) = self.last_z_index[index].take() {
                self.stayed[z_index] = false;
            }
        }
    }

    /// The z-index in the last frame of the element now at `z_index`, if it stayed.
    pub(super) fn last_z_index(&self, z_index: usize) -> Option<usize> {
        self.last_z_index[z_index]
    }

    /// Whether the element with this z-index in the last frame stayed.
    pub(super) fn stayed(&self, last_z_index: usize) -> bool {
        self.stayed[last_z_index]
    }

    /// The z-index now of the lowest element that stayed and was above `last_z_index`.
    pub(super) fn lowest_above(&self, last_z_index: usize) -> Option<usize> {
        self.last_z_index
            .iter()
            .rposition(|z| z.is_some_and(|z| z < last_z_index))
    }
}
