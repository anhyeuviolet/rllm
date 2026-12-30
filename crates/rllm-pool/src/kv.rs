//! Paged KV memory shared by the sessions of one model.
//!
//! Every session owns a slot: a fixed range of addresses wide enough for the longest request.
//! Pages are put behind those addresses as the session grows and go back to the pool when it
//! closes, so kernels always see contiguous arrays. Opening a session sets aside every page it
//! may ever need. Growing therefore cannot run out, whatever the other sessions do.
//!
//! Nothing here knows a model family: the caller lists the arrays and their sizes.

use crate::backend::PoolError;

/// One array of the cache: `unit_bytes` for every started group of `unit_tokens` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvArray {
    pub unit_tokens: u64,
    pub unit_bytes: u64,
}

/// Where the arrays of a session lie inside its slot.
#[derive(Debug, Clone)]
pub struct KvLayout {
    arrays: Vec<KvArray>,
    offsets: Vec<u64>,
    span: u64,
    page_bytes: u64,
    max_tokens: u64,
}

impl KvLayout {
    pub fn new(arrays: Vec<KvArray>, max_tokens: u64, page_bytes: u64) -> Result<Self, PoolError> {
        let bad = |what: &str| PoolError::InvalidShardingConfig(format!("KV layout: {what}"));
        if arrays.is_empty() || max_tokens == 0 || !page_bytes.is_power_of_two() {
            return Err(bad("needs arrays, tokens and a power-of-two page"));
        }
        if arrays
            .iter()
            .any(|a| a.unit_tokens == 0 || a.unit_bytes == 0)
        {
            return Err(bad("an array has an empty unit"));
        }
        let mut layout = Self {
            arrays,
            offsets: Vec::new(),
            span: 0,
            page_bytes,
            max_tokens,
        };
        for i in 0..layout.arrays.len() {
            layout.offsets.push(layout.span);
            layout.span += layout.array_pages(i, max_tokens) as u64 * page_bytes;
        }
        Ok(layout)
    }

    fn array_pages(&self, array: usize, tokens: u64) -> usize {
        let a = self.arrays[array];
        let units = tokens.div_ceil(a.unit_tokens);
        // Requests of any length get here before they are refused.
        units.saturating_mul(a.unit_bytes).div_ceil(self.page_bytes) as usize
    }

    /// Pages a session of `tokens` tokens holds.
    pub fn pages(&self, tokens: u64) -> usize {
        (0..self.arrays.len())
            .map(|i| self.array_pages(i, tokens))
            .sum()
    }

    pub fn arrays(&self) -> usize {
        self.arrays.len()
    }
    pub fn array(&self, array: usize) -> KvArray {
        self.arrays[array]
    }
    /// First byte of an array, counted from the start of the slot.
    pub fn offset(&self, array: usize) -> u64 {
        self.offsets[array]
    }
    /// Bytes of address space one slot takes.
    pub fn span(&self) -> u64 {
        self.span
    }
    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }
    pub fn max_tokens(&self) -> u64 {
        self.max_tokens
    }
}

/// Puts physical pages behind the addresses of a slot.
pub trait PageMapper {
    type Page;
    fn map(&mut self, slot: usize, offset: u64, page: &Self::Page) -> Result<(), PoolError>;
    /// Removes every mapping in `offset..offset + bytes`, which is fully mapped. No kernel may
    /// still use the range.
    fn unmap(&mut self, slot: usize, offset: u64, bytes: u64) -> Result<(), PoolError>;
}

struct Slot<P> {
    reserved: usize,
    capacity: u64,
    /// The pages of each array, in address order.
    mapped: Vec<Vec<P>>,
}

/// Why a session cannot be opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// It would not fit an empty pool either. Waiting does not help.
    Never,
    /// Other sessions hold the pages or the slots. It may fit later.
    NotNow,
}

pub struct KvPool<M: PageMapper> {
    layout: KvLayout,
    slots: Vec<Option<Slot<M::Page>>>,
    free: Vec<M::Page>,
    total: usize,
    reserved: usize,
    peak_mapped: usize,
    mapper: M,
}

impl<M: PageMapper> KvPool<M> {
    pub fn new(layout: KvLayout, slots: usize, pages: Vec<M::Page>, mapper: M) -> Self {
        Self {
            layout,
            slots: (0..slots).map(|_| None).collect(),
            total: pages.len(),
            free: pages,
            reserved: 0,
            peak_mapped: 0,
            mapper,
        }
    }

    pub fn layout(&self) -> &KvLayout {
        &self.layout
    }
    pub fn mapper(&self) -> &M {
        &self.mapper
    }
    pub fn mapper_mut(&mut self) -> &mut M {
        &mut self.mapper
    }
    pub fn total_pages(&self) -> usize {
        self.total
    }
    /// Pages set aside for the open sessions, mapped or not.
    pub fn reserved_pages(&self) -> usize {
        self.reserved
    }
    pub fn mapped_pages(&self) -> usize {
        self.total - self.free.len()
    }
    pub fn peak_mapped_pages(&self) -> usize {
        self.peak_mapped
    }
    pub fn open_sessions(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Whether a session of up to `tokens` tokens could be opened now.
    pub fn check(&self, tokens: u64) -> Result<(), Refusal> {
        let pages = self.layout.pages(tokens);
        if tokens == 0
            || tokens > self.layout.max_tokens
            || pages > self.total
            || self.slots.is_empty()
        {
            Err(Refusal::Never)
        } else if pages > self.total - self.reserved || self.slots.iter().all(Option::is_some) {
            Err(Refusal::NotNow)
        } else {
            Ok(())
        }
    }

    /// How many sessions of up to so many tokens, from the first on, could be open together beside
    /// those that are open now.
    pub fn fit(&self, tokens: &[u64]) -> usize {
        let slots = self.slots.iter().filter(|slot| slot.is_none()).count();
        let mut free = self.total - self.reserved;
        let fits = |&&tokens: &&u64| {
            let pages = self.layout.pages(tokens);
            let fits = self.check(tokens).is_ok() && pages <= free;
            if fits {
                free -= pages;
            }
            fits
        };
        tokens.iter().take(slots).take_while(fits).count()
    }

    /// Gives pages back to the card until the pool has `total`, which must not be fewer than the
    /// open sessions have set aside, nor more than it has now.
    pub fn shrink(&mut self, total: usize) -> Result<(), PoolError> {
        if total > self.total || total < self.reserved {
            return Err(PoolError::BackendFailure(format!(
                "a KV pool of {} pages, {} of them set aside, cannot shrink to {total}",
                self.total, self.reserved
            )));
        }
        // No more pages are mapped than set aside, so as many are free.
        self.free.truncate(self.free.len() - (self.total - total));
        self.total = total;
        Ok(())
    }

    /// Opens a session of up to `tokens` tokens and returns its slot. Maps nothing yet.
    pub fn open(&mut self, tokens: u64) -> Result<usize, PoolError> {
        self.check(tokens).map_err(|why| {
            PoolError::BackendFailure(format!(
                "no room for a session of {tokens} tokens ({why:?}): needs {} pages, {} of {} are set aside by {} sessions in {} slots",
                self.layout.pages(tokens),
                self.reserved,
                self.total,
                self.open_sessions(),
                self.slots.len()
            ))
        })?;
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .expect("checked above");
        let reserved = self.layout.pages(tokens);
        self.reserved += reserved;
        self.slots[slot] = Some(Slot {
            reserved,
            capacity: tokens,
            mapped: (0..self.layout.arrays()).map(|_| Vec::new()).collect(),
        });
        Ok(slot)
    }

    /// Backs the first `tokens` tokens of a session. Calls `fresh(offset)` for every page added.
    pub fn grow(
        &mut self,
        slot: usize,
        tokens: u64,
        mut fresh: impl FnMut(&mut M, u64) -> Result<(), PoolError>,
    ) -> Result<(), PoolError> {
        let Some(session) = self.slots.get_mut(slot).and_then(Option::as_mut) else {
            return Err(PoolError::BackendFailure(format!(
                "KV slot {slot} is closed"
            )));
        };
        if tokens > session.capacity {
            return Err(PoolError::BackendFailure(format!(
                "a session of {} tokens cannot grow to {tokens}",
                session.capacity
            )));
        }
        for (array, mapped) in session.mapped.iter_mut().enumerate() {
            let pages = self.layout.array_pages(array, tokens);
            while mapped.len() < pages {
                let offset =
                    self.layout.offset(array) + mapped.len() as u64 * self.layout.page_bytes;
                let page = self.free.pop().ok_or_else(|| {
                    PoolError::BackendFailure("a page set aside for a session is gone".into())
                })?;
                if let Err(e) = self.mapper.map(slot, offset, &page) {
                    self.free.push(page);
                    return Err(e);
                }
                mapped.push(page);
                self.peak_mapped = self.peak_mapped.max(self.total - self.free.len());
                fresh(&mut self.mapper, offset)?;
            }
        }
        Ok(())
    }

    /// Returns the pages of a session. No kernel may still use them. If unmapping fails the slot
    /// and its remaining pages stay out of use, because something may still reach them.
    pub fn close(&mut self, slot: usize) -> Result<(), PoolError> {
        let Some(session) = self.slots.get_mut(slot).and_then(Option::as_mut) else {
            return Err(PoolError::BackendFailure(format!(
                "KV slot {slot} is closed"
            )));
        };
        for (array, pages) in session.mapped.iter_mut().enumerate() {
            if pages.is_empty() {
                continue;
            }
            let bytes = pages.len() as u64 * self.layout.page_bytes;
            self.mapper.unmap(slot, self.layout.offset(array), bytes)?;
            self.free.append(pages);
        }
        self.reserved -= session.reserved;
        self.slots[slot] = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const PAGE: u64 = 1024;

    #[derive(Default)]
    struct Mock {
        live: BTreeMap<(usize, u64), u32>,
        fail_map: bool,
        fail_unmap: bool,
    }
    impl PageMapper for Mock {
        type Page = u32;
        fn map(&mut self, slot: usize, offset: u64, page: &u32) -> Result<(), PoolError> {
            if self.fail_map {
                return Err(PoolError::BackendFailure("map".into()));
            }
            assert!(offset.is_multiple_of(PAGE));
            assert!(!self.live.values().any(|p| p == page), "page in use twice");
            assert_eq!(self.live.insert((slot, offset), *page), None);
            Ok(())
        }
        fn unmap(&mut self, slot: usize, offset: u64, bytes: u64) -> Result<(), PoolError> {
            if self.fail_unmap {
                return Err(PoolError::BackendFailure("unmap".into()));
            }
            for at in (offset..offset + bytes).step_by(PAGE as usize) {
                assert!(self.live.remove(&(slot, at)).is_some());
            }
            Ok(())
        }
    }

    /// Two arrays of 64 bytes per token and one of 16 bytes per started group of 4.
    fn pool(slots: usize, pages: u32) -> KvPool<Mock> {
        let token = KvArray {
            unit_tokens: 1,
            unit_bytes: 64,
        };
        let group = KvArray {
            unit_tokens: 4,
            unit_bytes: 16,
        };
        let layout = KvLayout::new(vec![token, token, group], 100, PAGE).unwrap();
        KvPool::new(layout, slots, (0..pages).collect(), Mock::default())
    }
    fn grow(pool: &mut KvPool<Mock>, slot: usize, tokens: u64) -> Result<(), PoolError> {
        pool.grow(slot, tokens, |_, _| Ok(()))
    }

    #[test]
    fn layout_counts_started_units_and_rounds_arrays_to_pages() {
        let p = pool(1, 0);
        let l = p.layout();
        // 100 tokens: 6,400 bytes twice and 400 bytes.
        assert_eq!(l.pages(100), 7 + 7 + 1);
        assert_eq!((l.offset(1), l.offset(2), l.span()), (7168, 14336, 15360));
        assert_eq!(
            [l.pages(0), l.pages(1), l.pages(16), l.pages(17)],
            [0, 3, 3, 5]
        );
        let one = KvArray {
            unit_tokens: 1,
            unit_bytes: 0,
        };
        assert!(KvLayout::new(vec![one], 1, PAGE).is_err());
        assert_eq!(p.check(u64::MAX), Err(Refusal::Never));
        assert!(KvLayout::new(vec![], 1, PAGE).is_err());
    }

    /// As many as `fit` says do open one after the other, and the next one does not.
    #[test]
    fn those_that_fit_together_all_open() {
        for (slots, asked) in [
            (3, vec![32, 32]),
            (3, vec![32, 17, 1]),
            (3, vec![33, 1, 1]),
            (1, vec![1, 1]),
            (3, vec![u64::MAX, 1]),
            (3, vec![]),
        ] {
            let mut p = pool(slots, 10);
            let fits = p.fit(&asked);
            for (i, &tokens) in asked.iter().enumerate().take(fits + 1) {
                assert_eq!(p.open(tokens).is_ok(), i < fits, "{asked:?}, {i} of {fits}");
            }
        }
        let mut p = pool(3, 10);
        assert_eq!(p.fit(&[32, 32, 1]), 2);
        p.open(32).unwrap();
        assert_eq!(p.fit(&[32, 32]), 1);
        assert_eq!(p.fit(&[33, 1]), 0, "nobody behind one that does not fit");
    }

    #[test]
    fn an_open_session_always_gets_the_pages_it_was_promised() {
        let mut p = pool(3, 10);
        let a = p.open(32).unwrap();
        assert_eq!((p.reserved_pages(), p.mapped_pages()), (5, 0));
        // Five pages are free, but none may be promised twice.
        assert_eq!(p.check(33), Err(Refusal::NotNow));
        let b = p.open(32).unwrap();
        assert_eq!(p.check(1), Err(Refusal::NotNow));
        assert!(p.open(1).is_err());
        for tokens in 1..=32 {
            grow(&mut p, b, tokens).unwrap();
            grow(&mut p, a, tokens).unwrap();
        }
        assert_eq!((p.mapped_pages(), p.peak_mapped_pages()), (10, 10));
        assert!(grow(&mut p, a, 33).is_err());
        p.close(a).unwrap();
        assert_eq!((p.reserved_pages(), p.mapped_pages()), (5, 5));
        assert!(grow(&mut p, a, 1).is_err());
        assert!(p.close(a).is_err());
        p.close(b).unwrap();
        assert!(p.mapper().live.is_empty());
        for tokens in [0, 101, 80] {
            assert_eq!(p.check(tokens), Err(Refusal::Never), "{tokens}");
        }
    }

    #[test]
    fn a_pool_shrinks_to_what_its_sessions_have_set_aside() {
        let mut p = pool(2, 20);
        // Five pages of 32 tokens, three of them mapped.
        let a = p.open(32).unwrap();
        grow(&mut p, a, 1).unwrap();
        for wrong in [21, 4] {
            assert!(p.shrink(wrong).is_err());
            assert_eq!((p.total_pages(), p.mapped_pages()), (20, 3));
        }
        p.shrink(20).unwrap();
        p.shrink(10).unwrap();
        assert_eq!((p.total_pages(), p.mapped_pages()), (10, 3));
        // The session keeps its pages, and another gets those that are left, not one more.
        let b = p.open(32).unwrap();
        grow(&mut p, a, 32).unwrap();
        grow(&mut p, b, 32).unwrap();
        assert_eq!((p.total_pages(), p.mapped_pages()), (10, 10));
        p.close(b).unwrap();
        p.shrink(5).unwrap();
        assert_eq!(p.check(1), Err(Refusal::NotNow));
        p.close(a).unwrap();
        assert_eq!((p.total_pages(), p.mapped_pages()), (5, 0));
        assert_eq!(p.check(32), Ok(()));
        assert_eq!(p.check(40), Err(Refusal::Never));
    }

    #[test]
    fn slots_limit_sessions_and_are_reused_lowest_first() {
        let mut p = pool(2, 100);
        assert_eq!((p.open(1).unwrap(), p.open(1).unwrap()), (0, 1));
        assert_eq!(p.check(1), Err(Refusal::NotNow));
        p.close(0).unwrap();
        assert_eq!(p.open(1).unwrap(), 0);
        assert_eq!(pool(0, 100).check(1), Err(Refusal::Never));
    }

    #[test]
    fn fresh_pages_are_reported_once_in_order() {
        let mut p = pool(1, 20);
        let slot = p.open(40).unwrap();
        let mut seen = Vec::new();
        for tokens in [16, 16, 17, 40] {
            p.grow(slot, tokens, |_, at| {
                seen.push(at);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(seen, [0, 7168, 14336, 1024, 8192, 2048, 9216]);
    }

    #[test]
    fn failed_calls_lose_no_page_and_reuse_nothing_that_is_still_mapped() {
        let mut p = pool(2, 10);
        let a = p.open(32).unwrap();
        grow(&mut p, a, 1).unwrap();
        p.mapper_mut().fail_map = true;
        assert!(grow(&mut p, a, 32).is_err());
        assert_eq!(p.mapped_pages(), 3);
        p.mapper_mut().fail_map = false;
        grow(&mut p, a, 32).unwrap();
        p.mapper_mut().fail_unmap = true;
        assert!(p.close(a).is_err());
        assert_eq!((p.reserved_pages(), p.open_sessions()), (5, 1));
        let b = p.open(32).unwrap();
        assert_ne!(a, b);
        grow(&mut p, b, 32).unwrap();
        p.mapper_mut().fail_unmap = false;
        p.close(a).unwrap();
        p.close(b).unwrap();
        assert_eq!((p.reserved_pages(), p.mapped_pages()), (0, 0));
    }
}
