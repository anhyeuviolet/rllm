//! Prompt prefixes kept in host memory, so that a later request need not read them again.
//!
//! A prompt is cut into blocks of [`BLOCK`] tokens. Every full block has a chunk of KV bytes
//! ([`Block`]), and some block boundaries also have a snapshot of the model state ([`Snapshot`]).
//! The store does not know what the bytes mean: how many arrays a block has and how large they
//! are is up to the user, and so is when to snapshot (see [`snapshot_marks`]).
//!
//! Keys. The key of a block is the SHA-256 of the key of the block before it and the tokens of
//! the block. The first key comes from the KV format and the manifest hash, so a store never
//! mixes bytes of two formats or two checkpoints. A key is only a way to find an entry: a hit
//! also needs the very same tokens and the very same parent entry (by id), block after block,
//! so two different token sequences that share a key can never give each other's bytes.
//!
//! Images. Two images of one grid have the same tokens. So the key of a block that touches an
//! image is the SHA-256 of its key as above and of every [`ImageMark`] of it: the id of the image
//! and where it starts in the block. A hit needs the very same marks as well, block after block, as
//! it needs the very same tokens. A block that touches no image has the key it had before images.
//!
//! Extras. A block and a snapshot can carry the bytes of a layer beside the model: the MTP layer.
//! They are no part of the key, and an entry without them is as good as one with them for a prompt
//! that does not ask for them. A prompt that does ([`PrefixStore::begin_with_extras`]) finds only
//! what has them from its first block on, and what it reads again fills them in: the block or
//! snapshot that is there gets the extras of the one that is put.
//!
//! Threads. A [`PrefixStore`] has one owner thread and every method takes `&mut self` or `&self`;
//! it has no lock. Other threads, such as the one that copies KV down from the card, only hold
//! `Arc`s: they build a [`Block`], send it to the owner, and the owner puts it in. Results of
//! [`PrefixStore::find`] hold `Arc`s too, and may be sent to another thread.
//!
//! Bytes. The cap counts what the store holds: the arrays of its blocks, 4 bytes for each token
//! kept to compare, and its snapshots. A block or snapshot that the store dropped, but that a
//! [`Hit`] still holds, is no longer counted. The memory of the process can then exceed the cap
//! by the entries of the hits that are alive, which are the restores in progress. That is the
//! price of letting a restore go on while the store drops what is unused.
//!
//! Dropping. Nothing goes until the cap is reached. Then a replaced snapshot goes first, the
//! one used longest ago of them, and when there is none the snapshot or unfinished block used
//! longest ago. A snapshot is replaced if its block has one block after it, and that branch
//! has a snapshot further on: a later turn of a conversation has taken its place. Of the
//! replaced ones those go first that a long read kept on its way ([`snapshot_marks`]). A fork,
//! where two branches start, is the start of several prompts and is never replaced. A branch
//! that only has blocks of a [`Pending`] that is open does not count, because if it ends
//! at once the old snapshot is all that is left. Only the snapshot goes, and the blocks that
//! a later snapshot needs stay; the blocks that no snapshot needs any more go with it. An entry
//! larger than the cap, or one that cannot fit next to the blocks its own chain needs, is
//! refused before anything is dropped.
//!
//! Writing. The user copies KV block by block while it reads the prompt, and the snapshot comes
//! later, so a block may be in the store with no snapshot after it. [`PrefixStore::begin`]
//! returns a [`Pending`] for that, and [`PrefixStore::end`] drops the blocks of it that no
//! snapshot needs. Call `end` as soon as the last snapshot is in, or the request is cancelled,
//! and not when the answer is done. A `Pending` that is lost without `end` leaves such blocks
//! until the cap needs the room.
//! A block that a `Pending` put and found [`Put::Present`] is kept for it until its own `end`,
//! so two requests with one start may write at once and one ending does not take the blocks
//! of the other. Blocks can still go: the cap may need the room for them, and a `Pending` that
//! only looked ([`PrefixStore::missing`]) does not keep any. Then the next put gets
//! [`Put::Lost`]. The user calls `missing` to see where the chain now ends, and puts the
//! blocks from there again, which it can if it still has their bytes, such as the KV on the
//! card or [`Hit::blocks`]. If it gets `Lost` again at once it stops writing; reading is not
//! affected.

use crate::prompt_image::PromptImage;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{
        Arc,
        mpsc::{Receiver, Sender},
    },
};

/// Tokens in a block. A snapshot is only at a multiple of it.
pub const BLOCK: usize = 2048;
/// The cap of [`PrefixStore::new`], in bytes.
pub const DEFAULT_CAP: usize = 16 << 30;
/// A read of more tokens than these keeps snapshots on its way. As many as the default context has,
/// so that no server without a larger one ever does.
pub const LONG_READ: usize = 262_144;
/// Tokens between two snapshots on the way: 7 to 11 s of reading (estimated), for 65 MB each.
pub const WAY: usize = 131_072;
const _: () = assert!(WAY.is_multiple_of(BLOCK));

pub type Key = [u8; 32];
/// The model state at a multiple of [`BLOCK`], as bytes that only the user can read.
pub type Snapshot = Arc<Box<[u8]>>;

/// How a block key follows from the key before it and the tokens of the block.
type Chain = fn(&Key, &[u32]) -> Key;

fn sha_chain(parent: &Key, tokens: &[u32]) -> Key {
    let mut hash = Sha256::new();
    hash.update(parent);
    let mut buf = [0u8; 4 * 256];
    for part in tokens.chunks(256) {
        for (to, token) in buf.chunks_mut(4).zip(part) {
            to.copy_from_slice(&token.to_le_bytes());
        }
        hash.update(&buf[..4 * part.len()]);
    }
    hash.finalize().into()
}

/// An image that a block of a prompt touches: its id, where it starts in tokens from the start of
/// the block (below zero when it began in a block before), and its grid. The id of the server holds
/// the grid already; the mark holds it too, so that the key never leans on how an id was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageMark {
    pub id: [u8; 32],
    pub start: i64,
    pub rows: u32,
    pub cols: u32,
}

/// The images that block `index` of a prompt with `images` touches, in order.
pub fn image_marks(images: &[PromptImage], index: usize) -> Vec<ImageMark> {
    let (from, to) = (index * BLOCK, (index + 1) * BLOCK);
    let touches = |image: &&PromptImage| image.start < to && image.end() > from;
    let mark = |image: &PromptImage| ImageMark {
        id: image.id,
        start: image.start as i64 - from as i64,
        rows: image.rows,
        cols: image.cols,
    };
    images.iter().filter(touches).map(mark).collect()
}

/// How the key of a block that touches images follows from the key of its tokens.
type Marked = fn(&Key, &[ImageMark]) -> Key;

/// A prompt as [`PrefixStore::begin_with_images`] takes it: its tokens, whether it needs the extras,
/// and its images.
pub type Asked<'a> = (&'a [u32], bool, &'a [PromptImage]);

fn sha_marked(key: &Key, marks: &[ImageMark]) -> Key {
    let mut hash = Sha256::new();
    hash.update(key);
    hash.update(b"images");
    hash.update((marks.len() as u64).to_le_bytes());
    for mark in marks {
        hash.update(mark.id);
        hash.update(mark.start.to_le_bytes());
        hash.update(mark.rows.to_le_bytes());
        hash.update(mark.cols.to_le_bytes());
    }
    hash.finalize().into()
}

fn root_key(kv_format: &str, manifest_hash: &str) -> Key {
    let mut hash = Sha256::new();
    for part in [kv_format, manifest_hash] {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    hash.finalize().into()
}

/// The raw bytes of the arrays of one block of KV.
pub struct Block {
    arrays: Vec<Box<[u8]>>,
    /// Those of the layer beside the model, if it read the block too.
    extras: Vec<Box<[u8]>>,
}

impl Block {
    pub fn new(arrays: Vec<Vec<u8>>) -> Self {
        Self::with_extras(arrays, Vec::new())
    }
    pub fn with_extras(arrays: Vec<Vec<u8>>, extras: Vec<Vec<u8>>) -> Self {
        let boxed = |arrays: Vec<Vec<u8>>| arrays.into_iter().map(Vec::into_boxed_slice).collect();
        Self {
            arrays: boxed(arrays),
            extras: boxed(extras),
        }
    }
    pub fn arrays(&self) -> &[Box<[u8]>] {
        &self.arrays
    }
    pub fn extras(&self) -> &[Box<[u8]>] {
        &self.extras
    }
    pub fn bytes(&self) -> usize {
        self.arrays
            .iter()
            .chain(&self.extras)
            .map(|a| a.len())
            .sum()
    }
    /// Frees it, and on Linux first gives the whole pages inside its arrays back to the system.
    fn give_back(self) {
        #[cfg(target_os = "linux")]
        {
            let mut block = self;
            for array in block.arrays.iter_mut().chain(&mut block.extras) {
                release_pages(array);
            }
        }
    }
}

/// Frees the blocks that a store dropped ([`PrefixStore::drop_into`]) as they come, on a thread of
/// its own, until every sender is gone. A block that nobody else holds gives its pages back to the
/// system first, on Linux. Without that, glibc keeps the freed arrays in the arena of the thread
/// that made them, and only later arrays can use them again, never a snapshot, which is larger
/// than what an arena takes. Once the store holds more snapshots and fewer blocks than it once did,
/// the process held the difference for good. A block that a [`Hit`] still holds is left alone, and
/// frees as before when the hit goes.
pub fn empty_bin(dropped: Receiver<Arc<Block>>) {
    for block in dropped {
        if let Some(block) = Arc::into_inner(block) {
            block.give_back();
        }
    }
}

/// Tells Linux that the whole pages inside `bytes` are not needed: they stop counting in the
/// memory of the process, and read as zeros until written again.
#[cfg(target_os = "linux")]
fn release_pages(bytes: &mut [u8]) {
    // SAFETY: only reads a constant of the system.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let Some(page) = usize::try_from(page).ok().filter(|&p| p > 0) else {
        return;
    };
    let start = bytes.as_mut_ptr() as usize;
    let first = start.next_multiple_of(page);
    let end = (start + bytes.len()) / page * page;
    if end > first {
        // SAFETY: `first..end` lies inside `bytes`, which the caller holds alone and frees next
        // without reading. On private anonymous memory, which the heap is, MADV_DONTNEED only
        // makes those pages read as zeros.
        unsafe { libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_DONTNEED) };
    }
}

/// What [`PrefixStore::find`] found: the longest prefix with a snapshot and all its blocks.
pub struct Hit {
    /// Tokens at the start of the prompt that this hit covers: `blocks.len() * BLOCK`.
    pub tokens: usize,
    pub blocks: Vec<Arc<Block>>,
    pub snapshot: Snapshot,
    /// What the layer beside the model needs at the end of the last block. There if the prompt
    /// asked for extras, and maybe if not.
    pub extra: Option<Snapshot>,
}

/// The outcome of putting a block or a snapshot in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Put {
    Added,
    /// The store has it already.
    Present,
    /// Too large for the cap, or no room that can be made without dropping the chain it needs.
    NoRoom,
    /// The blocks before it are not all in the store, now or in this order, or the key is that
    /// of other tokens, which keep it.
    Lost,
    /// Not a block of this prompt, or not a multiple of [`BLOCK`].
    Invalid,
}

/// One prompt on its way in. The user keeps it between calls and passes it back.
pub struct Pending {
    /// Tokens of the full blocks of the prompt.
    tokens: Vec<u32>,
    len: usize,
    keys: Vec<Key>,
    /// The images that each full block touches. Empty for each without.
    images: Vec<Box<[ImageMark]>>,
    /// Ids of the entries of the blocks known to be in the store, from the first block on.
    ids: Vec<u64>,
    common: usize,
    /// Whether it asks for the extras of blocks and snapshots.
    extras: bool,
    /// Whether it keeps snapshots on its way ([`marks_on_the_way`]), as [`PrefixStore::find`] saw it.
    long: bool,
    /// Entries this one added or put and found there, and keeps open until `end`.
    owned: Vec<(Key, u64)>,
}

impl Pending {
    #[cfg(test)]
    pub(crate) fn keys(&self) -> &[Key] {
        &self.keys
    }
    /// Tokens at the start that the store had in blocks when [`PrefixStore::find`] looked, at
    /// most the last multiple of [`BLOCK`] before the end. Zero before `find`.
    pub fn common(&self) -> usize {
        self.common
    }
    /// The blocks that the prompt can use: those that end before its last token.
    fn usable(&self) -> usize {
        self.len.saturating_sub(1) / BLOCK
    }
}

struct Entry {
    id: u64,
    parent: Option<Key>,
    parent_id: u64,
    children: u32,
    tokens: Box<[u32]>,
    /// Compared as the tokens are: a hit needs the very same images at the very same places.
    images: Box<[ImageMark]>,
    block: Arc<Block>,
    snapshot: Option<Snapshot>,
    /// Goes with the snapshot.
    extra: Option<Snapshot>,
    /// The snapshot was kept on the way of a long read.
    way: bool,
    used: u64,
    /// Snapshots in the blocks after it.
    below: u32,
    /// How many [`Pending`]s that put it have not ended yet.
    open: u32,
    /// A prompt that waits needs its snapshot ([`PrefixStore::hold`]).
    held: bool,
}

impl Entry {
    /// Whether a later snapshot has taken its place, see the module notes.
    fn replaced(&self) -> bool {
        self.snapshot.is_some() && self.children == 1 && self.below > 0 && !self.held
    }
    /// The class in which it goes when room is needed, the lowest first. Those on the way of a long
    /// read go before the others that were replaced, so that a read takes no more from other prompts
    /// for keeping them than the newest needs, which nothing has replaced yet.
    fn class(&self) -> u8 {
        match self.replaced() {
            true if self.way => 0,
            true => 1,
            false => 2,
        }
    }
    fn snapshot_bytes(&self) -> usize {
        let parts = [&self.snapshot, &self.extra].into_iter().flatten();
        parts.map(|bytes| bytes.len()).sum()
    }
}

fn weight(block: &Block) -> usize {
    block.bytes() + 4 * BLOCK
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub bytes: usize,
    pub cap: usize,
    pub blocks: usize,
    pub snapshots: usize,
    /// Blocks that no snapshot is after. They exist only while a [`Pending`] is open.
    pub orphans: usize,
}

pub struct PrefixStore {
    root: Key,
    chain: Chain,
    marked: Marked,
    cap: usize,
    bytes: usize,
    tick: u64,
    next_id: u64,
    map: HashMap<Key, Entry>,
    /// The entries that the last [`PrefixStore::hold`] marked.
    held: Vec<Key>,
    bin: Option<Sender<Arc<Block>>>,
    /// Tests only: check every choice of what to drop against the plain definition.
    #[cfg(test)]
    audit: bool,
}

/// The multiples of [`WAY`] above `from` and below `len`, if more than [`LONG_READ`] tokens lie
/// between the two, and else none: where a long read keeps snapshots on its way, so that one that is
/// cut off is gone on with from the last of them and not from the start.
///
/// Once the read ends whole, the one at its end has taken their place, and by the rule for that
/// ("Dropping" above) they are the first to go when room is needed. Until then they serve a
/// prompt that was changed behind one of them. While the read goes on, that rule holds for all but
/// the newest of them.
fn marks_on_the_way(len: usize, from: usize) -> impl Iterator<Item = usize> {
    let long = len.saturating_sub(from) > LONG_READ;
    let end = if long { len } else { 0 };
    ((from / WAY + 1) * WAY..end).step_by(WAY)
}

/// Where to snapshot a prompt of `len` tokens: multiples of [`BLOCK`] that are
///
/// - below `len`, because at least one token must be left to read after a restore;
/// - above `from`, the tokens a restore already covers (zero for none);
/// - among the last one below `len`; `common`, the tokens in blocks that another prompt in the
///   store has in common with this one; and the last one in `shared`, the tokens other prompts
///   are likely to have in common with this one; and, with more than [`LONG_READ`] tokens to read,
///   those that `marks_on_the_way` gives.
///
/// Ascending, without repeats.
pub fn snapshot_marks(len: usize, from: usize, common: usize, shared: Option<usize>) -> Vec<usize> {
    let last = len.saturating_sub(1) / BLOCK * BLOCK;
    let mut marks: Vec<usize> = [Some(last), Some(common), shared]
        .into_iter()
        .flatten()
        .map(|m| m.min(last) / BLOCK * BLOCK)
        .filter(|&m| m > from)
        .chain(marks_on_the_way(len, from))
        .collect();
    marks.sort_unstable();
    marks.dedup();
    marks
}

impl PrefixStore {
    pub fn new(kv_format: &str, manifest_hash: &str) -> Self {
        Self::with_cap(kv_format, manifest_hash, DEFAULT_CAP)
    }

    pub fn with_cap(kv_format: &str, manifest_hash: &str, cap: usize) -> Self {
        Self {
            root: root_key(kv_format, manifest_hash),
            chain: sha_chain,
            marked: sha_marked,
            cap,
            bytes: 0,
            tick: 0,
            next_id: 1,
            map: HashMap::new(),
            held: Vec::new(),
            bin: None,
            #[cfg(test)]
            audit: true,
        }
    }

    /// Another cap, for tests that fill a store first.
    #[cfg(test)]
    pub(crate) fn set_cap(&mut self, cap: usize) {
        self.cap = cap;
    }

    pub fn stats(&self) -> Stats {
        let mut covered = std::collections::HashSet::new();
        for (key, entry) in &self.map {
            let mut at = (entry.snapshot.is_some()).then_some(*key);
            while let Some(k) = at {
                if !covered.insert(k) {
                    break;
                }
                at = self.map[&k].parent;
            }
        }
        Stats {
            bytes: self.bytes,
            cap: self.cap,
            blocks: self.map.len(),
            snapshots: self.map.values().filter(|e| e.snapshot.is_some()).count(),
            orphans: self.map.len() - covered.len(),
        }
    }

    /// From now on gives the blocks it drops to `bin`. Freeing a long prompt returns gigabytes to
    /// the system, for which the owner thread may not have the time.
    pub fn drop_into(&mut self, bin: Sender<Arc<Block>>) {
        self.bin = Some(bin);
    }

    /// Whether a prompt of `blocks` blocks of `block_bytes` bytes each and one snapshot after
    /// them fit the cap at all. If not, putting them in would only push others out.
    pub fn fits(&self, blocks: usize, block_bytes: usize, snapshot_bytes: usize) -> bool {
        Self::need(blocks, block_bytes, snapshot_bytes) <= self.cap
    }

    /// The bytes that so much takes of a cap.
    pub fn need(blocks: usize, block_bytes: usize, snapshot_bytes: usize) -> usize {
        blocks * (block_bytes + 4 * BLOCK) + snapshot_bytes
    }

    /// Hashes the prompt once. Nothing is looked up or stored yet.
    pub fn begin(&self, prompt: &[u32]) -> Pending {
        self.begin_with_extras(prompt, false)
    }

    /// As [`PrefixStore::begin`], for a prompt that needs the extras too, if `extras` says so.
    pub fn begin_with_extras(&self, prompt: &[u32], extras: bool) -> Pending {
        self.begin_with_images(prompt, extras, &[])
    }

    /// As [`PrefixStore::begin_with_extras`], for a prompt with `images`, which
    /// [`crate::prompt_image::check_images`] took. The key of a block that touches one holds
    /// its id and where it starts in the block too; a block that touches none has the key it
    /// would have without images.
    pub fn begin_with_images(
        &self,
        prompt: &[u32],
        extras: bool,
        images: &[PromptImage],
    ) -> Pending {
        let full = prompt.len() / BLOCK * BLOCK;
        let mut keys = Vec::with_capacity(full / BLOCK);
        let mut marks = Vec::with_capacity(full / BLOCK);
        let mut key = self.root;
        for (index, block) in prompt[..full].chunks(BLOCK).enumerate() {
            key = (self.chain)(&key, block);
            let touched = image_marks(images, index);
            if !touched.is_empty() {
                key = (self.marked)(&key, &touched);
            }
            keys.push(key);
            marks.push(touched.into_boxed_slice());
        }
        Pending {
            tokens: prompt[..full].to_vec(),
            len: prompt.len(),
            keys,
            images: marks,
            ids: Vec::new(),
            common: 0,
            extras,
            long: false,
            owned: Vec::new(),
        }
    }

    /// The blocks from the first on that are there with all that `p` asks for. Needs `sync`.
    fn complete(&self, p: &Pending) -> usize {
        let has = |key: &&Key| !p.extras || !self.map[*key].block.extras.is_empty();
        p.keys[..p.ids.len()].iter().take_while(has).count()
    }

    /// Looks for the longest prefix that has a snapshot and every block before it, short of the
    /// last token. Counts as a use of that snapshot, and sets [`Pending::common`], which counts
    /// blocks without extras too.
    pub fn find(&mut self, p: &mut Pending) -> Option<Hit> {
        p.ids.clear();
        self.sync(p, p.usable());
        p.common = p.ids.len() * BLOCK;
        let m = (1..=self.complete(p)).rev().find(|&m| {
            let entry = &self.map[&p.keys[m - 1]];
            entry.snapshot.is_some() && (!p.extras || entry.extra.is_some())
        });
        let from = m.map_or(0, |m| m * BLOCK);
        p.long = marks_on_the_way(p.len, from).next().is_some();
        let m = m?;
        self.tick += 1;
        let blocks = p.keys[..m]
            .iter()
            .map(|k| self.map[k].block.clone())
            .collect();
        let entry = self.map.get_mut(&p.keys[m - 1])?;
        entry.used = self.tick;
        Some(Hit {
            tokens: m * BLOCK,
            blocks,
            snapshot: entry.snapshot.clone()?,
            extra: entry.extra.clone(),
        })
    }

    /// The snapshot that [`PrefixStore::find`] would find for such a prompt, and the tokens up to it.
    /// Hashes no block after the first that is not there.
    fn locate(&self, asked: &Asked<'_>) -> Option<(Key, usize)> {
        let &(prompt, extras, images) = asked;
        let usable = prompt.len().saturating_sub(1) / BLOCK;
        let (mut key, mut parent, mut found) = (self.root, 0, None);
        let blocks = prompt.as_chunks::<BLOCK>().0.iter();
        for (index, block) in blocks.take(usable).enumerate() {
            key = (self.chain)(&key, block);
            let touched = image_marks(images, index);
            if !touched.is_empty() {
                key = (self.marked)(&key, &touched);
            }
            let same = |e: &&Entry| {
                e.parent_id == parent && e.tokens[..] == block[..] && *e.images == *touched
            };
            let with = |e: &&Entry| !extras || !e.block.extras.is_empty();
            let Some(entry) = self.map.get(&key).filter(same).filter(with) else {
                break;
            };
            parent = entry.id;
            if entry.snapshot.is_some() && (!extras || entry.extra.is_some()) {
                found = Some((key, (index + 1) * BLOCK));
            }
        }
        found
    }

    /// The tokens that [`PrefixStore::find`] would find for such a prompt, and nothing else: it
    /// counts as no use.
    pub fn known(&self, prompt: &[u32], extras: bool, images: &[PromptImage]) -> usize {
        let found = self.locate(&(prompt, extras, images));
        found.map_or(0, |(_, tokens)| tokens)
    }

    /// Whether `next` can be read and saved before the prompts `passed`, which came before it,
    /// without taking from the store what each of them would find there now. If so, what they would
    /// find counts as used now, as it would had they opened, and as replaced by nothing until the
    /// next call: then all else that can go goes before it. If not, nothing changes. `block` and
    /// `snapshot` are the most bytes that one of each takes.
    pub fn hold(
        &mut self,
        next: &Asked<'_>,
        passed: &[Asked<'_>],
        block: usize,
        snapshot: usize,
    ) -> bool {
        let whole = |tokens: usize| tokens / BLOCK * (block + 4 * BLOCK);
        let found: Vec<_> = passed.iter().filter_map(|p| self.locate(p)).collect();
        // Once all else has gone: what is held, and all of the next prompt with a snapshot at each
        // of the marks of `snapshot_marks`.
        let held: usize = (found.iter())
            .map(|(_, tokens)| whole(*tokens) + snapshot)
            .sum();
        let marks = 3 + marks_on_the_way(next.0.len(), 0).count();
        let own = whole(next.0.len().saturating_sub(1)) + marks * snapshot;
        if !found.is_empty() && held + own > self.cap {
            return false;
        }
        for key in std::mem::take(&mut self.held) {
            if let Some(entry) = self.map.get_mut(&key) {
                entry.held = false;
            }
        }
        for (key, _) in found {
            self.tick += 1;
            let tick = self.tick;
            if let Some(entry) = self.map.get_mut(&key) {
                (entry.used, entry.held) = (tick, true);
            }
            self.held.push(key);
        }
        true
    }

    /// The index of the first block of the prompt that is not in the store, or not with the extras
    /// that it asks for, and so the first that a copy has to supply. Blocks that others have added
    /// since count as there.
    pub fn missing(&self, p: &mut Pending) -> usize {
        self.sync(p, p.keys.len());
        self.complete(p)
    }

    /// Whether the snapshot at `at` is there for the chain of this prompt.
    pub fn has_snapshot(&self, p: &mut Pending, at: usize) -> bool {
        let m = at / BLOCK;
        if !at.is_multiple_of(BLOCK) || m == 0 || m > p.keys.len() {
            return false;
        }
        self.sync(p, m);
        p.ids.len() >= m && self.map[&p.keys[m - 1]].snapshot.is_some()
    }

    /// Puts block `index` of the prompt in. Blocks go in order; a block that the store has
    /// already is [`Put::Present`] and the bytes given are dropped, unless they bring the extras
    /// that it lacks and there is room for those.
    pub fn put_block(&mut self, p: &mut Pending, index: usize, block: Arc<Block>) -> Put {
        if index >= p.keys.len() {
            return Put::Invalid;
        }
        self.sync(p, index + 1);
        if index < p.ids.len() {
            // Keep it for this one too until it ends.
            let owned = (p.keys[index], p.ids[index]);
            if !p.owned.contains(&owned) {
                if let Some(entry) = self.map.get_mut(&owned.0) {
                    entry.open += 1;
                }
                p.owned.push(owned);
            }
            self.fill_in(&p.keys[index], block);
            return Put::Present;
        }
        let key = p.keys[index];
        if index > p.ids.len() || self.map.contains_key(&key) {
            return Put::Lost;
        }
        let parent = (index > 0).then(|| p.keys[index - 1]);
        let need = weight(&block);
        if !self.make_room(need, parent.as_ref()) {
            return Put::NoRoom;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.tick += 1;
        if let Some(entry) = parent.and_then(|k| self.map.get_mut(&k)) {
            entry.children += 1;
        }
        let tokens = p.tokens[index * BLOCK..(index + 1) * BLOCK].into();
        let entry = Entry {
            id,
            parent,
            parent_id: p.ids.last().copied().unwrap_or(0),
            children: 0,
            tokens,
            images: p.images[index].clone(),
            block,
            snapshot: None,
            extra: None,
            way: false,
            used: self.tick,
            below: 0,
            open: 1,
            held: false,
        };
        self.map.insert(key, entry);
        self.bytes += need;
        p.ids.push(id);
        p.owned.push((key, id));
        Put::Added
    }

    /// Puts `block` in the place of the one at `key`, whose arrays are the same, if it alone has
    /// extras. Without room for them the old one stays, good for prompts that do not ask for them.
    fn fill_in(&mut self, key: &Key, block: Arc<Block>) {
        let old = &self.map[key].block;
        if block.extras.is_empty() || !old.extras.is_empty() {
            return;
        }
        let more = weight(&block).saturating_sub(weight(old));
        if self.make_room(more, Some(key))
            && let Some(entry) = self.map.get_mut(key)
        {
            self.bytes += weight(&block);
            self.bytes -= weight(&entry.block);
            let old = std::mem::replace(&mut entry.block, block);
            if let Some(bin) = &self.bin {
                let _ = bin.send(old);
            }
        }
    }

    /// Puts the snapshot at `at` tokens in. Needs the blocks before it.
    pub fn put_snapshot(&mut self, p: &mut Pending, at: usize, bytes: Vec<u8>) -> Put {
        self.put_snapshot_with(p, at, bytes, None)
    }

    /// As [`PrefixStore::put_snapshot`], with the extra that belongs to it. One that is there
    /// without gets it, if there is room.
    pub fn put_snapshot_with(
        &mut self,
        p: &mut Pending,
        at: usize,
        bytes: Vec<u8>,
        extra: Option<Vec<u8>>,
    ) -> Put {
        let m = at / BLOCK;
        if !at.is_multiple_of(BLOCK) || m == 0 || m > p.keys.len() {
            return Put::Invalid;
        }
        self.sync(p, m);
        if p.ids.len() < m {
            return Put::Lost;
        }
        let key = p.keys[m - 1];
        // A long read puts snapshots far before the end of the blocks that it found in the store, and
        // does not put those blocks again: they must not go to make room. Other reads keep the
        // blocks up to the snapshot, as they did before there were any on the way.
        let keep = match p.long {
            true => p.keys[p.ids.len() - 1],
            false => key,
        };
        let extra = extra.map(|extra| Arc::new(extra.into_boxed_slice()));
        let more = extra.as_ref().map_or(0, |extra| extra.len());
        if self.map[&key].snapshot.is_some() {
            if more > 0
                && self.map[&key].extra.is_none()
                && self.make_room(more, Some(&keep))
                && let Some(entry) = self.map.get_mut(&key)
            {
                entry.extra = extra;
                self.bytes += more;
            }
            return Put::Present;
        }
        let need = bytes.len() + more;
        if !self.make_room(need, Some(&keep)) {
            return Put::NoRoom;
        }
        self.tick += 1;
        self.bytes += need;
        if let Some(entry) = self.map.get_mut(&key) {
            entry.snapshot = Some(Arc::new(bytes.into_boxed_slice()));
            entry.extra = extra;
            entry.way = p.long && at.is_multiple_of(WAY) && m < p.usable();
            entry.used = self.tick;
        }
        self.count_below(&key, true);
        Put::Added
    }

    /// Ends the writing of a prompt, done or cancelled: the blocks it added that no snapshot
    /// is after, and that no other prompt built on, go.
    pub fn end(&mut self, p: Pending) {
        for (key, id) in &p.owned {
            if let Some(entry) = self.map.get_mut(key).filter(|e| e.id == *id) {
                entry.open -= 1;
            }
        }
        for (key, id) in p.owned.into_iter().rev() {
            if self.map.get(&key).is_some_and(|e| e.id == id) {
                self.prune(key, None, false);
            }
        }
    }

    /// Drops everything. What an open [`Pending`] puts after that is [`Put::Lost`], or starts anew.
    pub fn clear(&mut self) {
        self.bytes = 0;
        for (_, entry) in self.map.drain() {
            if let Some(bin) = &self.bin {
                let _ = bin.send(entry.block);
            }
        }
    }

    /// Makes `p.ids` the blocks of the prompt that are in the store now, from the first block on
    /// and up to `upto` blocks.
    fn sync(&self, p: &mut Pending, upto: usize) {
        while let Some(&id) = p.ids.last() {
            if self
                .map
                .get(&p.keys[p.ids.len() - 1])
                .is_some_and(|e| e.id == id)
            {
                break;
            }
            p.ids.pop();
        }
        while p.ids.len() < upto.min(p.keys.len()) {
            let i = p.ids.len();
            let parent = p.ids.last().copied().unwrap_or(0);
            match self.map.get(&p.keys[i]) {
                Some(e)
                    if e.parent_id == parent
                        && *e.tokens == p.tokens[i * BLOCK..(i + 1) * BLOCK]
                        && e.images == p.images[i] =>
                {
                    p.ids.push(e.id);
                }
                _ => break,
            }
        }
    }

    /// Drops what is needed so that `need` more bytes fit. `keep` is the entry that the caller
    /// is about to build on: its chain stays.
    fn make_room(&mut self, need: usize, keep: Option<&Key>) -> bool {
        if self.bytes + need <= self.cap {
            return true;
        }
        let keep_id = keep.map(|k| self.map[k].id);
        if self.chain_bytes(keep) + need > self.cap {
            return false;
        }
        while self.bytes + need > self.cap {
            let Some(victim) = self.victim(keep_id) else {
                return false;
            };
            if let Some(entry) = self.map.get_mut(&victim)
                && entry.snapshot.is_some()
            {
                self.bytes -= entry.snapshot_bytes();
                (entry.snapshot, entry.extra) = (None, None);
                self.count_below(&victim, false);
            }
            self.prune(victim, keep, true);
        }
        true
    }

    /// What no dropping can free while `keep` is built on: its blocks and the ones before it,
    /// and its own snapshot.
    fn chain_bytes(&self, keep: Option<&Key>) -> usize {
        let mut sum = 0;
        let mut at = keep.copied();
        while let Some(k) = at {
            let entry = &self.map[&k];
            sum += weight(&entry.block);
            at = entry.parent;
        }
        sum + keep.map_or(0, |k| self.map[k].snapshot_bytes())
    }

    /// Counts a snapshot that is put at `key`, or taken from it, in the blocks before it.
    fn count_below(&mut self, key: &Key, put: bool) {
        let mut at = self.map[key].parent;
        while let Some(entry) = at.and_then(|k| self.map.get_mut(&k)) {
            entry.below = if put {
                entry.below + 1
            } else {
                entry.below - 1
            };
            at = entry.parent;
        }
    }

    /// The replaced snapshot used longest ago, one of those on the way if there is any, or else the
    /// snapshot or the block with nothing after it used longest ago, other than the entry `keep_id`. A block that an open
    /// [`Pending`] put can go too, so that a lost `Pending` does not hold bytes for good; the
    /// `Pending` gets [`Put::Lost`].
    fn victim(&self, keep_id: Option<u64>) -> Option<Key> {
        let victim = self
            .map
            .iter()
            .filter(|(_, e)| Some(e.id) != keep_id && (e.snapshot.is_some() || e.children == 0))
            .min_by_key(|(_, e)| (e.class(), e.used, e.id))
            .map(|(k, _)| *k);
        #[cfg(test)]
        if self.audit {
            assert_eq!(victim, tests::victim_by_definition(self, keep_id));
        }
        victim
    }

    /// Drops the block at `key` if no snapshot and no block follows it, then the same for the
    /// blocks before it. Never the block `keep`, and unless `force`, never a block whose
    /// [`Pending`] is still open.
    fn prune(&mut self, key: Key, keep: Option<&Key>, force: bool) {
        let mut at = Some(key);
        while let Some(k) = at.take() {
            let Some(entry) = self.map.get(&k) else {
                break;
            };
            let held = entry.children > 0 || entry.snapshot.is_some() || (entry.open > 0 && !force);
            if Some(&k) == keep || held {
                break;
            }
            let Some(entry) = self.map.remove(&k) else {
                break;
            };
            self.bytes -= weight(&entry.block);
            if let Some(parent) = entry.parent.and_then(|pk| self.map.get_mut(&pk)) {
                parent.children -= 1;
            }
            at = entry.parent;
            if let Some(bin) = &self.bin {
                // Without a receiver the block goes here.
                let _ = bin.send(entry.block);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashSet, time::Instant};

    const KV: &str = "fp8-v1";
    const MAN: &str = "manifest-a";

    const _: () = {
        const fn send<T: Send>() {}
        send::<PrefixStore>();
        send::<Pending>();
        send::<Hit>();
        send::<Arc<Block>>();
    };

    fn fnv(tokens: &[u32]) -> u64 {
        tokens.iter().fold(0xcbf2_9ce4_8422_2325, |h, &t| {
            (h ^ t as u64).wrapping_mul(0x100_0000_01b3)
        })
    }

    fn fill(seed: u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| (seed >> (i % 8 * 8)) as u8 ^ i as u8)
            .collect()
    }

    /// Fake bytes of block `k` of a prompt. They depend on every token up to its end, as KV does.
    fn block_of(prompt: &[u32], k: usize) -> Arc<Block> {
        let h = fnv(&prompt[..(k + 1) * BLOCK]);
        let sizes = [8 + h as usize % 5, 3 + (h >> 8) as usize % 4];
        Arc::new(Block::new(vec![fill(h, sizes[0]), fill(!h, sizes[1])]))
    }

    fn snapshot_of(prompt: &[u32], at: usize) -> Vec<u8> {
        let h = fnv(&prompt[..at]);
        fill(h ^ 0x55, 20 + h as usize % 30)
    }

    fn toks(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| seed * 1_000_003 + i).collect()
    }

    fn cat(parts: &[&[u32]]) -> Vec<u32> {
        parts.concat()
    }

    fn stored(put: Put) -> bool {
        matches!(put, Put::Added | Put::Present)
    }

    /// Everything the store holds must add up, whatever the calls before.
    fn check(store: &PrefixStore) {
        let mut bytes = 0;
        let mut ids = HashSet::new();
        for (key, e) in &store.map {
            bytes += weight(&e.block) + e.snapshot_bytes();
            assert!(e.extra.is_none() || e.snapshot.is_some());
            assert_eq!(e.tokens.len(), BLOCK);
            assert!(ids.insert(e.id));
            let kids = store
                .map
                .values()
                .filter(|c| c.parent.as_ref() == Some(key))
                .count();
            assert_eq!(e.children as usize, kids);
            // A block with nothing after it is there only while a writer of it is open.
            assert!(kids > 0 || e.snapshot.is_some() || e.open > 0);
            match e.parent {
                Some(pk) => assert_eq!(e.parent_id, store.map[&pk].id),
                None => assert_eq!(e.parent_id, 0),
            }
            let below = store
                .map
                .iter()
                .filter(|(k2, e2)| e2.snapshot.is_some() && is_below(store, key, k2))
                .count();
            assert_eq!(e.below as usize, below);
        }
        assert_eq!(bytes, store.bytes);
        assert!(bytes <= store.cap);
    }

    /// Whether `b` is a block after `a`.
    fn is_below(store: &PrefixStore, a: &Key, b: &Key) -> bool {
        let mut at = store.map[b].parent;
        while let Some(k) = at {
            if &k == a {
                return true;
            }
            at = store.map[&k].parent;
        }
        false
    }

    /// Each block is open as many times as there are writers that hold it.
    fn check_owners(store: &PrefixStore, open: &[&Pending]) {
        for (key, e) in &store.map {
            let holders = open
                .iter()
                .filter(|p| p.owned.contains(&(*key, e.id)))
                .count();
            assert_eq!(e.open as usize, holders);
        }
    }

    /// What [`PrefixStore::victim`] must give, from the definition and not from the counters.
    pub(super) fn victim_by_definition(store: &PrefixStore, keep_id: Option<u64>) -> Option<Key> {
        let replaced = |key: &Key, e: &Entry| {
            let kids = store
                .map
                .values()
                .filter(|c| c.parent.as_ref() == Some(key))
                .count();
            let later = store
                .map
                .iter()
                .any(|(k2, e2)| e2.snapshot.is_some() && is_below(store, key, k2));
            e.snapshot.is_some() && kids == 1 && later && !e.held
        };
        store
            .map
            .iter()
            .filter(|(k, e)| {
                let leaf = !store.map.values().any(|c| c.parent.as_ref() == Some(*k));
                Some(e.id) != keep_id && (e.snapshot.is_some() || leaf)
            })
            .min_by_key(|(k, e)| (!(replaced(k, e) && e.way), !replaced(k, e), e.used, e.id))
            .map(|(k, _)| *k)
    }

    fn check_hit(prompt: &[u32], hit: &Hit) {
        assert!(hit.tokens < prompt.len() && hit.tokens.is_multiple_of(BLOCK) && hit.tokens > 0);
        assert_eq!(hit.blocks.len(), hit.tokens / BLOCK);
        for (k, block) in hit.blocks.iter().enumerate() {
            assert_eq!(block.arrays(), block_of(prompt, k).arrays());
        }
        assert_eq!(hit.snapshot[..], snapshot_of(prompt, hit.tokens)[..]);
    }

    /// Puts the blocks from the first that is missing up to `upto`. On `Lost` it looks where the
    /// chain ends and puts again from there, once, as the user is meant to.
    fn put_blocks(store: &mut PrefixStore, p: &mut Pending, prompt: &[u32], upto: usize) -> bool {
        let strong = (store.chain)(&[0; 32], &[1]) == sha_chain(&[0; 32], &[1]);
        for _ in 0..2 {
            let mut lost = false;
            for k in store.missing(p)..upto {
                match store.put_block(p, k, block_of(prompt, k)) {
                    Put::Added | Put::Present => {}
                    Put::Lost => {
                        // With real hashes, a block that is there is always the right one.
                        assert!(!strong || !store.map.contains_key(&p.keys[p.ids.len()]));
                        lost = true;
                        break;
                    }
                    _ => return false,
                }
            }
            if !lost {
                return true;
            }
        }
        false
    }

    /// Puts the blocks up to `mark` and the snapshot there, as a reader of the prompt would.
    fn write_to(store: &mut PrefixStore, p: &mut Pending, prompt: &[u32], mark: usize) -> bool {
        put_blocks(store, p, prompt, mark / BLOCK)
            && stored(store.put_snapshot(p, mark, snapshot_of(prompt, mark)))
    }

    /// One whole request: look up, then write at the marks. Gives the tokens of the hit.
    fn run(store: &mut PrefixStore, prompt: &[u32], shared: Option<usize>) -> Option<usize> {
        let mut p = store.begin(prompt);
        let hit = store.find(&mut p);
        if let Some(hit) = &hit {
            check_hit(prompt, hit);
        }
        let from = hit.as_ref().map_or(0, |h| h.tokens);
        for mark in snapshot_marks(prompt.len(), from, p.common(), shared) {
            if !store.has_snapshot(&mut p, mark) && !write_to(store, &mut p, prompt, mark) {
                break;
            }
        }
        store.end(p);
        check(store);
        check_owners(store, &[]);
        hit.map(|h| h.tokens)
    }

    fn find(store: &mut PrefixStore, prompt: &[u32]) -> Option<usize> {
        let mut p = store.begin(prompt);
        let hit = store.find(&mut p)?;
        check_hit(prompt, &hit);
        Some(hit.tokens)
    }

    fn store(cap: usize) -> PrefixStore {
        PrefixStore::with_cap(KV, MAN, cap)
    }

    #[test]
    fn marks_follow_the_three_rules() {
        let marks = snapshot_marks;
        assert_eq!(marks(0, 0, 0, None), Vec::<usize>::new());
        assert_eq!(marks(2047, 0, 0, None), Vec::<usize>::new());
        assert_eq!(marks(2048, 0, 0, None), Vec::<usize>::new());
        assert_eq!(marks(2049, 0, 0, None), [2048]);
        assert_eq!(marks(4096, 0, 0, None), [2048]);
        assert_eq!(marks(4097, 0, 0, None), [4096]);
        assert_eq!(marks(262_144, 0, 0, None), [260_096]);
        // The last mark in the shared part, and none past the last mark of the prompt.
        assert_eq!(marks(10_000, 0, 0, Some(5000)), [4096, 8192]);
        assert_eq!(marks(10_000, 0, 0, Some(4096)), [4096, 8192]);
        assert_eq!(marks(10_000, 0, 0, Some(3000)), [2048, 8192]);
        assert_eq!(marks(10_000, 0, 0, Some(99_999)), [8192]);
        assert_eq!(marks(10_000, 0, 0, Some(100)), [8192]);
        assert_eq!(marks(4096, 0, 0, Some(4096)), [2048]);
        // The longest part in common with a prompt of the store.
        assert_eq!(marks(10_000, 0, 6144, None), [6144, 8192]);
        assert_eq!(marks(10_000, 0, 6144, Some(6144)), [6144, 8192]);
        assert_eq!(marks(10_000, 0, 99_999, None), [8192]);
        // A restore covers up to `from`, so it cannot be snapshotted again.
        assert_eq!(marks(10_000, 6144, 6144, Some(4096)), [8192]);
        assert_eq!(marks(10_000, 8192, 8192, Some(8192)), Vec::<usize>::new());
    }

    /// `block_of` with an extra of five bytes.
    fn whole_block(prompt: &[u32], k: usize) -> Arc<Block> {
        let arrays = block_of(prompt, k);
        let arrays = arrays.arrays().iter().map(|a| a.to_vec()).collect();
        Arc::new(Block::with_extras(arrays, vec![fill(k as u64, 5)]))
    }

    /// Writes a prompt with extras up to its last mark. Gives the tokens of the hit before.
    fn run_whole(store: &mut PrefixStore, prompt: &[u32]) -> Option<usize> {
        let mut p = store.begin_with_extras(prompt, true);
        let hit = store.find(&mut p);
        for (k, block) in hit.iter().flat_map(|hit| hit.blocks.iter().enumerate()) {
            assert_eq!(*block.extras()[0], fill(k as u64, 5)[..]);
        }
        if let Some(hit) = &hit {
            assert_eq!(hit.extra.as_ref().map(|extra| extra.len()), Some(4));
            check_hit(prompt, hit);
        }
        let from = hit.as_ref().map_or(0, |h| h.tokens);
        for mark in snapshot_marks(prompt.len(), from, p.common(), None) {
            for k in store.missing(&mut p)..mark / BLOCK {
                store.put_block(&mut p, k, whole_block(prompt, k));
            }
            let state = snapshot_of(prompt, mark);
            store.put_snapshot_with(&mut p, mark, state, Some(vec![1; 4]));
        }
        store.end(p);
        check(store);
        check_owners(store, &[]);
        hit.map(|h| h.tokens)
    }

    #[test]
    fn extras_are_found_whole_or_not_and_filled_in() {
        let prompt = toks(1, 3 * BLOCK + 1);
        let mut s = store(usize::MAX);
        // Without extras, with snapshots after two blocks and after three.
        assert_eq!(run(&mut s, &prompt, Some(2 * BLOCK)), None);
        let before = s.stats();
        let mut p = s.begin_with_extras(&prompt, true);
        assert!(s.find(&mut p).is_none());
        assert_eq!((p.common(), s.missing(&mut p)), (3 * BLOCK, 0));
        for k in 0..2 {
            let put = s.put_block(&mut p, k, whole_block(&prompt, k));
            assert_eq!((put, s.missing(&mut p)), (Put::Present, k + 1));
        }
        // All blocks up to there, but no extra of the snapshot yet.
        let find = |s: &mut PrefixStore, extras| {
            let mut p = s.begin_with_extras(&prompt, extras);
            let hit = s.find(&mut p);
            hit.map(|hit| (hit.tokens, hit.extra.map(|extra| extra.to_vec())))
        };
        assert_eq!(find(&mut s, true), None);
        let state = snapshot_of(&prompt, 2 * BLOCK);
        let put = s.put_snapshot_with(&mut p, 2 * BLOCK, state.clone(), Some(vec![9; 4]));
        assert_eq!(put, Put::Present);
        check(&s);
        assert_eq!(s.stats().bytes, before.bytes + 2 * 5 + 4);
        assert_eq!(find(&mut s, true), Some((2 * BLOCK, Some(vec![9; 4]))));
        assert_eq!(find(&mut s, false), Some((3 * BLOCK, None)));
        // The last snapshot gets its extra, but its block has none: that is not whole.
        let last = snapshot_of(&prompt, 3 * BLOCK);
        s.put_snapshot_with(&mut p, 3 * BLOCK, last, Some(vec![8; 4]));
        assert_eq!(find(&mut s, true).map(|hit| hit.0), Some(2 * BLOCK));
        // What comes without them takes none away.
        assert_eq!(s.put_block(&mut p, 0, block_of(&prompt, 0)), Put::Present);
        assert_eq!(s.put_snapshot(&mut p, 2 * BLOCK, state), Put::Present);
        assert_eq!(find(&mut s, true).map(|hit| hit.0), Some(2 * BLOCK));
        s.end(p);
        check(&s);
        assert_eq!(s.stats().blocks, before.blocks);
        assert_eq!(run_whole(&mut s, &prompt), Some(2 * BLOCK));
        assert_eq!(run_whole(&mut s, &prompt), Some(3 * BLOCK));
    }

    #[test]
    fn extras_stay_out_without_room_and_count_towards_the_cap() {
        let prompt = toks(1, BLOCK + 1);
        let mut full = store(usize::MAX);
        run(&mut full, &prompt, None);
        let mut s = store(full.stats().bytes);
        assert_eq!(run(&mut s, &prompt, None), None);
        assert_eq!(run_whole(&mut s, &prompt), None);
        assert_eq!(s.stats().bytes, full.stats().bytes);
        assert_eq!(find(&mut s, &prompt), Some(BLOCK));
        // Prompts with and without push each other out of a store for a few of them.
        let mut s = store(5 * full.stats().bytes);
        let (mut hits, mut misses) = (0, 0);
        for i in 0..60u32 {
            let own = toks(1 + i * i % 5, 2 * BLOCK + 1 + (i % 2) as usize * BLOCK);
            let hit = match i % 3 {
                0 => run(&mut s, &own, None),
                _ => run_whole(&mut s, &own),
            };
            *(if hit.is_some() {
                &mut hits
            } else {
                &mut misses
            }) += 1;
        }
        assert!(hits > 5 && misses > 5, "{hits} hits, {misses} misses");
    }

    #[test]
    fn prompts_around_a_block_reuse_what_they_can() {
        // (length, tokens of the hit the same prompt gets, and the same prompt plus a tail)
        let cases = [
            (2047, None),
            (2048, None),
            (2049, Some(2048)),
            (4096, Some(2048)),
            (4097, Some(4096)),
        ];
        for (len, hit) in cases {
            let mut s = store(usize::MAX);
            let prompt = toks(1, len);
            assert_eq!(run(&mut s, &prompt, None), None, "len {len}");
            assert_eq!(find(&mut s, &prompt), hit, "len {len}");
            assert_eq!(run(&mut s, &prompt, None), hit, "again, len {len}");
            let longer = cat(&[&prompt, &toks(2, 5)]);
            assert_eq!(find(&mut s, &longer), hit, "longer, len {len}");
            // A shorter one must keep a token to read.
            let shorter = &prompt[..len.min(4096) / BLOCK * BLOCK];
            let expect = hit.filter(|&h| h < shorter.len());
            assert_eq!(find(&mut s, shorter), expect, "shorter, len {len}");
            // Another prompt does not share anything.
            assert_eq!(find(&mut s, &toks(3, len)), None);
            check(&s);
        }
    }

    #[test]
    fn a_prompt_of_262144_tokens_costs_little() {
        let prompt = toks(1, 262_144);
        let mut s = store(usize::MAX);
        // Small arrays: this measures the store, not the copy of the KV.
        let block = |k: usize| Arc::new(Block::new(vec![vec![k as u8; 64]; 3]));
        let t = Instant::now();
        let mut p = s.begin(&prompt);
        let begin = t.elapsed();
        assert!(s.find(&mut p).is_none());
        let first_find = t.elapsed();
        let marks = snapshot_marks(prompt.len(), 0, p.common(), Some(100_000));
        assert_eq!(marks, [98_304, 260_096]);
        for k in 0..260_096 / BLOCK {
            assert_eq!(s.put_block(&mut p, k, block(k)), Put::Added);
        }
        assert_eq!(s.put_snapshot(&mut p, 98_304, vec![1; 64]), Put::Added);
        assert_eq!(s.put_snapshot(&mut p, 260_096, vec![2; 64]), Put::Added);
        s.end(p);
        let stored_in = t.elapsed();
        let t = Instant::now();
        let mut p = s.begin(&prompt);
        let hit = s.find(&mut p).unwrap();
        let second_find = t.elapsed();
        assert_eq!(hit.tokens, 260_096);
        assert_eq!(hit.blocks.len(), 127);
        let mut other = prompt.clone();
        other[200_000] ^= 1;
        let t = Instant::now();
        let mut p = s.begin(&other);
        let hit = s.find(&mut p).unwrap();
        let forked_find = t.elapsed();
        assert_eq!(hit.tokens, 98_304);
        eprintln!(
            "262144 tokens: begin {begin:?}, first find {first_find:?} (with begin), whole write {stored_in:?}, \
             begin+find hit {second_find:?}, begin+find on a fork {forked_find:?}"
        );
        check(&s);
    }

    #[test]
    fn prompts_that_share_a_start_then_branch() {
        let start = toks(9, 50_000);
        let a = cat(&[&start, &toks(1, 10_000)]);
        let b = cat(&[&start, &toks(2, 10_000)]);
        let c = cat(&[&start, &toks(3, 12_000)]);
        // With the shared part given, the first prompt snapshots there and the second finds it.
        let mut s = store(usize::MAX);
        assert_eq!(run(&mut s, &a, Some(50_000)), None);
        assert_eq!(find(&mut s, &a), Some(59_392));
        assert_eq!(run(&mut s, &b, Some(50_000)), Some(49_152));
        assert_eq!(run(&mut s, &c, Some(50_000)), Some(49_152));
        // 29 blocks of `a`, and the blocks of `b` (5) and `c` (6) after the shared 24.
        let stats = s.stats();
        assert_eq!(
            (stats.blocks, stats.snapshots, stats.orphans),
            (29 + 5 + 6, 4, 0)
        );
        assert_eq!(find(&mut s, &a), Some(59_392));
        assert_eq!(find(&mut s, &b), Some(59_392));
        // Without the hint, the second prompt finds the fork itself and snapshots there.
        let mut s = store(usize::MAX);
        assert_eq!(run(&mut s, &a, None), None);
        assert_eq!(find(&mut s, &b), None);
        assert_eq!(run(&mut s, &b, None), None);
        assert_eq!(run(&mut s, &c, None), Some(49_152));
        assert_eq!(find(&mut s, &cat(&[&start, &toks(4, 3000)])), Some(49_152));
        assert_eq!(s.stats().orphans, 0);
    }

    #[test]
    fn a_cancelled_write_leaves_no_orphans() {
        let prompt = toks(1, 5 * BLOCK + 10);
        let mut s = store(usize::MAX);
        // No snapshot yet: everything goes.
        let mut p = s.begin(&prompt);
        for k in 0..3 {
            assert_eq!(s.put_block(&mut p, k, block_of(&prompt, k)), Put::Added);
        }
        assert_eq!(s.stats().orphans, 3);
        s.end(p);
        check(&s);
        assert_eq!((s.stats().blocks, s.stats().bytes), (0, 0));
        // A snapshot in the middle keeps the blocks up to it only.
        let mut p = s.begin(&prompt);
        for k in 0..4 {
            assert_eq!(s.put_block(&mut p, k, block_of(&prompt, k)), Put::Added);
        }
        assert_eq!(
            s.put_snapshot(&mut p, 2 * BLOCK, snapshot_of(&prompt, 2 * BLOCK)),
            Put::Added
        );
        s.end(p);
        check(&s);
        let stats = s.stats();
        assert_eq!((stats.blocks, stats.snapshots, stats.orphans), (2, 1, 0));
        let want = weight(&block_of(&prompt, 0))
            + weight(&block_of(&prompt, 1))
            + snapshot_of(&prompt, 2 * BLOCK).len();
        assert_eq!(stats.bytes, want);
        assert_eq!(find(&mut s, &prompt), Some(2 * BLOCK));
    }

    #[test]
    fn two_writers_of_one_prompt_keep_each_others_blocks() {
        let prompt = toks(1, 4 * BLOCK + 10);
        let mut s = store(usize::MAX);
        let mut a = s.begin(&prompt);
        let mut b = s.begin(&prompt);
        for k in 0..2 {
            assert_eq!(s.put_block(&mut a, k, block_of(&prompt, k)), Put::Added);
        }
        assert_eq!(s.missing(&mut b), 2);
        assert_eq!(s.put_block(&mut b, 1, block_of(&prompt, 1)), Put::Present);
        assert_eq!(s.put_block(&mut b, 2, block_of(&prompt, 2)), Put::Added);
        // `a` is done: blocks `b` built on stay.
        s.end(a);
        assert_eq!(s.stats().blocks, 3);
        // `b` is cancelled with no snapshot: all go, including the ones `a` added.
        s.end(b);
        check(&s);
        assert_eq!((s.stats().blocks, s.stats().bytes), (0, 0));
        // And with a snapshot all stay.
        let mut a = s.begin(&prompt);
        let mut b = s.begin(&prompt);
        assert!(write_to(&mut s, &mut a, &prompt, 2 * BLOCK));
        assert!(write_to(&mut s, &mut b, &prompt, 3 * BLOCK));
        s.end(a);
        s.end(b);
        check(&s);
        assert_eq!(
            (s.stats().blocks, s.stats().snapshots, s.stats().orphans),
            (3, 2, 0)
        );
    }

    /// A hash that only looks at the first token of a block, so that blocks clash.
    fn clash(_: &Key, tokens: &[u32]) -> Key {
        let mut key = [0; 32];
        key[0] = tokens[0] as u8;
        key
    }

    /// A hash with seven values, for random calls to meet clashes and other blocks.
    fn weak(_: &Key, tokens: &[u32]) -> Key {
        let mut key = [0; 32];
        key[0] = (tokens.iter().fold(0u32, |a, &t| a.wrapping_add(t)) % 7) as u8;
        key
    }

    fn block_of_kind(first: u32, seed: u32) -> Vec<u32> {
        let mut t = toks(seed, BLOCK);
        t[0] = first;
        t
    }

    #[test]
    fn the_same_key_with_other_tokens_is_not_a_hit() {
        let x = cat(&[&block_of_kind(7, 1), &block_of_kind(8, 1), &toks(5, 5)]);
        let y = cat(&[&block_of_kind(7, 2), &block_of_kind(8, 1), &toks(5, 5)]);
        let z = cat(&[&block_of_kind(9, 1), &block_of_kind(8, 1), &toks(5, 5)]);
        let mut s = store(usize::MAX);
        s.chain = clash;
        assert_eq!(run(&mut s, &x, None), None);
        assert_eq!(find(&mut s, &x), Some(2 * BLOCK));
        // `y` has the key of the first block of `x` but not its tokens.
        assert_eq!(find(&mut s, &y), None);
        let mut p = s.begin(&y);
        assert_eq!(p.keys, s.begin(&x).keys);
        assert_eq!(s.put_block(&mut p, 0, block_of(&y, 0)), Put::Lost);
        assert_eq!(s.put_block(&mut p, 1, block_of(&y, 1)), Put::Lost);
        assert_eq!(s.put_snapshot(&mut p, 2 * BLOCK, vec![1]), Put::Lost);
        s.end(p);
        assert_eq!(run(&mut s, &y, None), None);
        assert_eq!(find(&mut s, &y), None);
        assert_eq!(find(&mut s, &x), Some(2 * BLOCK));
        // `z` shares the second block with `x`, with the same key and tokens, and a first block
        // that is not the first block of `x`: the second block must not be taken for its own.
        assert_eq!(run(&mut s, &z, None), None);
        assert_eq!(find(&mut s, &z), None);
        let mut p = s.begin(&z);
        assert_eq!(s.put_block(&mut p, 0, block_of(&z, 0)), Put::Added);
        assert_eq!(s.put_block(&mut p, 1, block_of(&z, 1)), Put::Lost);
        s.end(p);
        assert_eq!(find(&mut s, &x), Some(2 * BLOCK));
        assert_eq!(
            (s.stats().blocks, s.stats().snapshots, s.stats().orphans),
            (2, 1, 0)
        );
    }

    /// An image of `rows` x `cols` tokens from `start` on, called `id`. The store reads no vector.
    fn picture(start: usize, rows: u32, cols: u32, id: u8) -> PromptImage {
        PromptImage {
            start,
            rows,
            cols,
            id: [id; 32],
            vectors: Arc::from([]),
        }
    }

    /// `run` for a prompt with images.
    fn run_images(
        store: &mut PrefixStore,
        prompt: &[u32],
        images: &[PromptImage],
    ) -> Option<usize> {
        let known = store.known(prompt, false, images);
        let mut p = store.begin_with_images(prompt, false, images);
        let hit = store.find(&mut p);
        assert_eq!(known, hit.as_ref().map_or(0, |h| h.tokens));
        if let Some(hit) = &hit {
            check_hit(prompt, hit);
        }
        let from = hit.as_ref().map_or(0, |h| h.tokens);
        for mark in snapshot_marks(prompt.len(), from, p.common(), None) {
            if !store.has_snapshot(&mut p, mark) && !write_to(store, &mut p, prompt, mark) {
                break;
            }
        }
        store.end(p);
        check(store);
        hit.map(|h| h.tokens)
    }

    fn find_images(
        store: &mut PrefixStore,
        prompt: &[u32],
        images: &[PromptImage],
    ) -> Option<usize> {
        let mut p = store.begin_with_images(prompt, false, images);
        store.find(&mut p).map(|hit| hit.tokens)
    }

    #[test]
    fn blocks_mark_the_images_they_touch() {
        let images = [picture(10, 8, 8, 1), picture(1900, 16, 22, 2)];
        let marks = |index| image_marks(&images, index);
        let mark = |id: u8, start: i64, (rows, cols)| ImageMark {
            id: [id; 32],
            start,
            rows,
            cols,
        };
        assert_eq!(marks(0), [mark(1, 10, (8, 8)), mark(2, 1900, (16, 22))]);
        // It began 148 tokens before the second block, and ends 204 tokens into it.
        assert_eq!(marks(1), [mark(2, 1900 - 2048, (16, 22))]);
        assert_eq!(marks(2), []);
        assert_eq!(image_marks(&[picture(2048, 1, 1, 3)], 0), []);
        assert_eq!(image_marks(&[picture(2047, 1, 1, 3)], 1), []);
        assert_eq!(
            image_marks(&[picture(2047, 1, 2, 3)], 1),
            [mark(3, -1, (1, 2))]
        );
        // A block without images has the key of before; one with has another.
        let prompt = toks(1, 3 * BLOCK + 1);
        let s = store(usize::MAX);
        let plain = s.begin(&prompt);
        let with = s.begin_with_images(&prompt, false, &[picture(2 * BLOCK + 5, 2, 2, 4)]);
        assert_eq!(plain.keys[..2], with.keys[..2]);
        assert_ne!(plain.keys[2], with.keys[2]);
        let elsewhere = s.begin_with_images(&prompt, false, &[picture(2 * BLOCK + 6, 2, 2, 4)]);
        assert_ne!(elsewhere.keys[2], with.keys[2]);
        let other = s.begin_with_images(&prompt, false, &[picture(2 * BLOCK + 5, 2, 2, 5)]);
        assert_ne!(other.keys[2], with.keys[2]);
        // The same id over the same tokens with the grid turned is another key too.
        let wide = s.begin_with_images(&prompt, false, &[picture(2 * BLOCK + 5, 2, 3, 4)]);
        let tall = s.begin_with_images(&prompt, false, &[picture(2 * BLOCK + 5, 3, 2, 4)]);
        assert_ne!(wide.keys[2], tall.keys[2]);
    }

    /// The same tokens and grid with another image find nothing of the first, and the same image
    /// finds it all.
    #[test]
    fn the_same_tokens_with_another_image_are_not_a_hit() {
        let prompt = toks(1, 3 * BLOCK + 9);
        // An image across the end of the first block, as `over_a_chunk` of `vision.py`.
        let a = [picture(1900, 16, 22, 1)];
        let b = [picture(1900, 16, 22, 2)];
        let mut s = store(usize::MAX);
        assert_eq!(run_images(&mut s, &prompt, &a), None);
        assert_eq!(find_images(&mut s, &prompt, &a), Some(3 * BLOCK));
        assert_eq!(find_images(&mut s, &prompt, &b), None);
        assert_eq!(find(&mut s, &prompt), None);
        // The same image a block later, with the same tokens, is another prompt too.
        let later = [picture(1900 + BLOCK, 16, 22, 1)];
        assert_eq!(find_images(&mut s, &prompt, &later), None);
        // The text alone finds nothing of it, and what it keeps the image does not find.
        assert_eq!(run(&mut s, &prompt, None), None);
        assert_eq!(find(&mut s, &prompt), Some(3 * BLOCK));
        assert_eq!(find_images(&mut s, &prompt, &a), Some(3 * BLOCK));
        assert_eq!(run_images(&mut s, &prompt, &b), None);
        assert_eq!(find_images(&mut s, &prompt, &b), Some(3 * BLOCK));
        // An image in the last part, which no block holds, changes no key.
        let tail = [picture(3 * BLOCK + 2, 2, 2, 7)];
        assert_eq!(find_images(&mut s, &prompt, &tail), Some(3 * BLOCK));
        check(&s);
    }

    /// With keys that clash whatever the images, a hit still needs the very same images.
    #[test]
    fn the_same_key_with_another_image_is_not_a_hit() {
        let prompt = toks(1, 2 * BLOCK + 9);
        let (a, b) = ([picture(100, 4, 4, 1)], [picture(100, 4, 4, 2)]);
        let mut s = store(usize::MAX);
        s.marked = |key, _| *key;
        assert_eq!(run_images(&mut s, &prompt, &a), None);
        let mut p = s.begin_with_images(&prompt, false, &b);
        assert_eq!(p.keys, s.begin(&prompt).keys);
        assert!(s.find(&mut p).is_none());
        assert_eq!(s.put_block(&mut p, 0, block_of(&prompt, 0)), Put::Lost);
        s.end(p);
        assert_eq!(find(&mut s, &prompt), None);
        assert_eq!(find_images(&mut s, &prompt, &a), Some(2 * BLOCK));
        check(&s);
    }

    /// The bytes of one prompt of two blocks and a bit more, with its snapshot.
    fn one_prompt_bytes(prompt: &[u32]) -> usize {
        weight(&block_of(prompt, 0))
            + weight(&block_of(prompt, 1))
            + snapshot_of(prompt, 2 * BLOCK).len()
    }

    #[test]
    fn the_least_recently_used_snapshot_goes_and_its_blocks_with_it() {
        let [a, b, c] = [1, 2, 3].map(|n| toks(n, 2 * BLOCK + 1));
        let cap = one_prompt_bytes(&a) + one_prompt_bytes(&b) + 100;
        let mut s = store(cap);
        run(&mut s, &a, None);
        run(&mut s, &b, None);
        assert_eq!(s.stats().bytes, one_prompt_bytes(&a) + one_prompt_bytes(&b));
        // Using `a` makes `b` the oldest.
        assert_eq!(find(&mut s, &a), Some(2 * BLOCK));
        run(&mut s, &c, None);
        assert_eq!(find(&mut s, &b), None);
        assert_eq!(find(&mut s, &a), Some(2 * BLOCK));
        assert_eq!(find(&mut s, &c), Some(2 * BLOCK));
        let stats = s.stats();
        assert_eq!((stats.blocks, stats.snapshots, stats.orphans), (4, 2, 0));
        assert_eq!(stats.bytes, one_prompt_bytes(&a) + one_prompt_bytes(&c));
        // One snapshot among several with a block in common: the common block stays.
        let d = cat(&[&a[..BLOCK], &toks(4, BLOCK + 1)]);
        let mut s = store(cap);
        run(&mut s, &a, None);
        run(&mut s, &d, None);
        assert_eq!(s.stats().blocks, 3);
        run(&mut s, &b, None);
        run(&mut s, &c, None);
        check(&s);
        assert_eq!(s.stats().orphans, 0);
    }

    #[test]
    fn a_hit_keeps_what_the_store_dropped() {
        let [a, b] = [1, 2].map(|n| toks(n, 2 * BLOCK + 1));
        let mut s = store(one_prompt_bytes(&a) + 10);
        run(&mut s, &a, None);
        let mut p = s.begin(&a);
        let hit = s.find(&mut p).unwrap();
        run(&mut s, &b, None);
        assert_eq!(find(&mut s, &a), None);
        // The store counts only `b`, and the hit still has the bytes of `a`.
        assert_eq!(s.stats().bytes, one_prompt_bytes(&b));
        check_hit(&a, &hit);
        assert!(hit.blocks.iter().all(|b| Arc::strong_count(b) == 1));
        assert_eq!(Arc::strong_count(&hit.snapshot), 1);
        // Hits that were taken before and are still held stay valid if the store itself goes.
        drop(s);
        check_hit(&a, &hit);
    }

    #[test]
    fn a_cleared_store_is_empty_and_goes_on() {
        let a = toks(1, 3 * BLOCK + 1);
        let mut s = store(usize::MAX);
        run(&mut s, &a, None);
        let mut open = s.begin(&a);
        assert_eq!(s.put_block(&mut open, 0, block_of(&a, 0)), Put::Present);
        s.clear();
        check(&s);
        let stats = s.stats();
        assert_eq!((stats.bytes, stats.blocks, stats.orphans), (0, 0, 0));
        assert_eq!(s.put_block(&mut open, 1, block_of(&a, 1)), Put::Lost);
        s.end(open);
        check(&s);
        assert_eq!(find(&mut s, &a), None);
        run(&mut s, &a, None);
        assert_eq!(find(&mut s, &a), Some(3 * BLOCK));
    }

    #[test]
    fn dropped_blocks_go_into_the_bin() {
        let [a, b] = [1, 2].map(|n| toks(n, 2 * BLOCK + 1));
        let mut s = store(one_prompt_bytes(&a) + 10);
        let (bin, dropped) = std::sync::mpsc::channel();
        s.drop_into(bin);
        run(&mut s, &a, None);
        assert!(dropped.try_recv().is_err());
        run(&mut s, &b, None);
        let mut blocks: Vec<_> = dropped.try_iter().collect();
        blocks.reverse();
        assert_eq!(blocks.len(), 2);
        for (k, block) in blocks.iter().enumerate() {
            assert_eq!(block.arrays(), block_of(&a, k).arrays());
            assert_eq!(Arc::strong_count(block), 1);
        }
        drop(dropped);
        run(&mut s, &a, None);
        assert_eq!(find(&mut s, &a), Some(2 * BLOCK));
    }

    /// A block of three arrays of `size` bytes of a pattern that `seed` picks.
    fn big_block(seed: u8, size: usize) -> Arc<Block> {
        let array = |k: u8| (0..size).map(|i| (i as u8) ^ seed ^ k).collect();
        Arc::new(Block::new(vec![array(1), array(2), array(3)]))
    }

    fn is_big_block(block: &Block, seed: u8, size: usize) -> bool {
        let want = big_block(seed, size);
        block.arrays() == want.arrays()
    }

    #[test]
    fn the_bin_leaves_alone_what_a_hit_still_holds() {
        // Arrays of many pages, so that on Linux the bin gives pages back.
        const SIZE: usize = 256 << 10;
        let (a, b) = (toks(1, 2 * BLOCK + 1), toks(2, 2 * BLOCK + 1));
        let one = 2 * (3 * SIZE + 4 * BLOCK) + 100;
        // Room for one prompt and a half.
        let mut s = store(one + one / 2);
        let (to_bin, dropped) = std::sync::mpsc::channel();
        s.drop_into(to_bin);
        let bin = std::thread::spawn(move || empty_bin(dropped));
        let write = |s: &mut PrefixStore, prompt: &[u32], seed: u8| {
            let mut p = s.begin(prompt);
            for k in 0..2 {
                let block = big_block(seed + 10 * k as u8, SIZE);
                assert_eq!(s.put_block(&mut p, k, block), Put::Added);
            }
            assert_eq!(
                s.put_snapshot(&mut p, 2 * BLOCK, vec![seed; 100]),
                Put::Added
            );
            s.end(p);
        };
        write(&mut s, &a, 1);
        let mut p = s.begin(&a);
        let hit = s.find(&mut p).expect("a is there");
        // `b` makes room by dropping `a`, whose blocks the hit holds.
        write(&mut s, &b, 2);
        assert_eq!(find(&mut s, &a), None);
        // The sender goes with the store, and the bin ends.
        drop(s);
        bin.join().expect("the bin ends with the store");
        for (k, block) in hit.blocks.iter().enumerate() {
            assert!(is_big_block(block, 1 + 10 * k as u8, SIZE), "block {k}");
            assert_eq!(Arc::strong_count(block), 1);
        }
    }

    #[test]
    fn the_bin_frees_what_nobody_else_holds_and_ends_with_its_senders() {
        // Arrays of many pages and of a few bytes, an empty one, and one that does not end on a
        // page: on Linux the bin gives the pages back first, and every size must be safe.
        const SIZE: usize = 256 << 10;
        let (to_bin, dropped) = std::sync::mpsc::channel();
        let bin = std::thread::spawn(move || empty_bin(dropped));
        let mut gone = Vec::new();
        for seed in 0..8u8 {
            let block = if seed % 2 == 0 {
                big_block(seed, SIZE + 123 * seed as usize)
            } else {
                Arc::new(Block::new(vec![
                    vec![seed; 100],
                    Vec::new(),
                    vec![seed; SIZE],
                ]))
            };
            gone.push(Arc::downgrade(&block));
            to_bin.send(block).expect("the bin is there");
        }
        // And what a store drops: `b` makes room by dropping `a`, which nobody else holds.
        let (a, b) = (toks(1, 2 * BLOCK + 1), toks(2, 2 * BLOCK + 1));
        let one = 2 * (3 * SIZE + 4 * BLOCK) + 100;
        let mut s = store(one + one / 2);
        s.drop_into(to_bin);
        let mut write = |prompt: &[u32], seed: u8| {
            let mut p = s.begin(prompt);
            for k in 0..2 {
                let block = big_block(seed + 10 * k as u8, SIZE);
                if seed == 1 {
                    gone.push(Arc::downgrade(&block));
                }
                assert_eq!(s.put_block(&mut p, k, block), Put::Added);
            }
            assert_eq!(
                s.put_snapshot(&mut p, 2 * BLOCK, vec![seed; 100]),
                Put::Added
            );
            s.end(p);
        };
        write(&a, 1);
        write(&b, 2);
        assert_eq!(find(&mut s, &a), None);
        assert_eq!(gone.len(), 10);
        // The last sender goes with the store; the bin frees all it was sent, then ends.
        drop(s);
        bin.join()
            .expect("the bin ends with its senders, without a panic");
        for (k, block) in gone.iter().enumerate() {
            assert!(block.upgrade().is_none(), "block {k} is still held");
        }
    }

    /// Whether each page from `first` on is in memory, by mincore.
    #[cfg(target_os = "linux")]
    fn resident(first: usize, pages: usize, page: usize) -> Vec<bool> {
        let mut out = vec![0u8; pages];
        // SAFETY: `first` is page-aligned and the range is mapped (memory of the caller).
        let r =
            unsafe { libc::mincore(first as *mut libc::c_void, pages * page, out.as_mut_ptr()) };
        assert_eq!(r, 0, "mincore failed");
        out.iter().map(|&v| v & 1 == 1).collect()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn released_pages_leave_the_process() {
        // SAFETY: only reads a constant of the system.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let mut bytes = vec![0x5au8; 64 * page + 123];
        let start = bytes.as_ptr() as usize;
        let first = start.next_multiple_of(page);
        let pages = (start + bytes.len()) / page - first / page;
        assert!(resident(first, pages, page).iter().all(|&r| r));
        release_pages(&mut bytes);
        assert!(resident(first, pages, page).iter().all(|&r| !r));
        // What lies before the first whole page is kept.
        assert!(bytes[..first - start].iter().all(|&b| b == 0x5a));
    }

    #[test]
    fn an_entry_over_the_cap_is_refused_and_nothing_goes() {
        let a = toks(1, 2 * BLOCK + 1);
        let cap = one_prompt_bytes(&a) + 12_000;
        let mut s = store(cap);
        run(&mut s, &a, None);
        let before = s.stats();
        let b = toks(2, 2 * BLOCK + 1);
        let mut p = s.begin(&b);
        let big = Arc::new(Block::new(vec![vec![0; cap]]));
        assert_eq!(s.put_block(&mut p, 0, big), Put::NoRoom);
        assert_eq!(s.stats(), before);
        assert!(stored(s.put_block(&mut p, 0, block_of(&b, 0))));
        // Over the cap in itself.
        assert_eq!(s.put_snapshot(&mut p, BLOCK, vec![0; cap + 1]), Put::NoRoom);
        // Fits in the cap only if the chain that it needs goes, which cannot be: `a` stays.
        let during = s.stats().bytes;
        let size = cap - weight(&block_of(&b, 0)) + 1;
        assert_eq!(s.put_snapshot(&mut p, BLOCK, vec![0; size]), Put::NoRoom);
        assert_eq!(s.stats().bytes, during);
        s.end(p);
        assert_eq!(s.stats(), before);
        assert_eq!(find(&mut s, &a), Some(2 * BLOCK));
        check(&s);
        let used = weight(&block_of(&a, 0)) - 4 * BLOCK;
        assert!(s.fits(1, used, cap - weight(&block_of(&a, 0))));
        assert!(!s.fits(1, used, cap - weight(&block_of(&a, 0)) + 1));
        // A prompt larger than the cap gets some blocks, not all, and nothing else goes wrong.
        let long = toks(4, 6 * BLOCK + 1);
        let mut s = store(3 * (4 * BLOCK + 64));
        let mut p = s.begin(&long);
        let puts: Vec<Put> = (0..6)
            .map(|k| s.put_block(&mut p, k, block_of(&long, k)))
            .collect();
        assert_eq!(puts[..3], [Put::Added; 3]);
        assert_eq!(puts[3], Put::NoRoom);
        assert_eq!(puts[4..], [Put::Lost; 2]);
        assert_eq!(s.put_snapshot(&mut p, 6 * BLOCK, vec![1]), Put::Lost);
        s.end(p);
        check(&s);
        assert_eq!(s.stats().bytes, 0);
    }

    /// For tests of random calls.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 11) as usize % n
        }
    }

    struct Open {
        prompt: Vec<u32>,
        p: Pending,
        marks: Vec<usize>,
    }

    /// A few kinds of blocks, some of which start alike, in a few places. Prompts are strings of them.
    fn random_prompt(rng: &mut Rng) -> Vec<u32> {
        let blocks = rng.below(5);
        let mut prompt = Vec::new();
        for depth in 0..blocks {
            let kind = rng.below(3) as u32;
            let mut b = toks(kind * 10 + depth as u32 + 1, BLOCK);
            b[0] = kind % 2 + 1;
            prompt.extend(b);
        }
        let tail = [0, 1, 2047, rng.below(BLOCK)][rng.below(4)];
        prompt.extend(toks(
            rng.below(3) as u32 + 50,
            tail + usize::from(blocks == 0 && tail == 0),
        ));
        prompt
    }

    fn random_test(seed: u64, steps: usize, cap: usize, chain: Chain) {
        let evicting = cap < usize::MAX;
        let mut rng = Rng(seed);
        let mut s = store(cap);
        s.chain = chain;
        // The prompts, with the snapshots that the store was given.
        let mut model: std::collections::HashMap<Vec<u32>, Vec<u8>> = Default::default();
        let mut open: Vec<Open> = Vec::new();
        let mut held: Vec<(Vec<u32>, Hit)> = Vec::new();
        let (mut hits, mut cancels) = (0, 0);
        for _ in 0..steps {
            match rng.below(10) {
                0..=3 if open.len() < 3 => {
                    let prompt = random_prompt(&mut rng);
                    let shared = [None, Some(rng.below(prompt.len() + 100))][rng.below(2)];
                    let mut p = s.begin(&prompt);
                    let known = s.known(&prompt, false, &[]);
                    let hit = s.find(&mut p);
                    assert_eq!(known, hit.as_ref().map_or(0, |h| h.tokens));
                    let expect = model
                        .keys()
                        .filter(|k| k.len() < prompt.len() && prompt.starts_with(k))
                        .map(|k| k.len())
                        .max();
                    let got = hit.as_ref().map(|h| h.tokens);
                    if evicting {
                        assert!(got <= expect, "{got:?} > {expect:?}");
                    } else {
                        assert_eq!(got, expect);
                    }
                    let from = got.unwrap_or(0);
                    if let Some(hit) = hit {
                        hits += 1;
                        check_hit(&prompt, &hit);
                        if held.len() < 4 {
                            held.push((prompt.clone(), hit));
                        }
                    }
                    let marks = snapshot_marks(prompt.len(), from, p.common(), shared);
                    open.push(Open { prompt, p, marks });
                }
                4..=7 if !open.is_empty() => {
                    let i = rng.below(open.len());
                    let o = &mut open[i];
                    if o.marks.is_empty() {
                        continue;
                    }
                    let mark = o.marks.remove(0);
                    if s.has_snapshot(&mut o.p, mark) {
                        continue;
                    }
                    // Sometimes stop in the middle of the blocks.
                    let stop = if rng.below(8) == 0 {
                        rng.below(mark / BLOCK)
                    } else {
                        mark / BLOCK
                    };
                    let ok = put_blocks(&mut s, &mut o.p, &o.prompt, stop);
                    if ok && stop == mark / BLOCK {
                        let put = s.put_snapshot(&mut o.p, mark, snapshot_of(&o.prompt, mark));
                        if stored(put) {
                            model.insert(o.prompt[..mark].to_vec(), snapshot_of(&o.prompt, mark));
                        }
                    } else {
                        o.marks.clear();
                    }
                }
                _ if !open.is_empty() => {
                    let o = open.swap_remove(rng.below(open.len()));
                    cancels += usize::from(!o.marks.is_empty());
                    s.end(o.p);
                }
                _ => {}
            }
            check(&s);
            // Every block is open as often as writers hold it, and only then can it be an orphan.
            check_owners(&s, &open.iter().map(|o| &o.p).collect::<Vec<_>>());
            let orphans = s.map.values().filter(|e| e.open > 0).count();
            assert!(orphans > 0 || s.stats().orphans == 0);
            if open.is_empty() {
                let stats = s.stats();
                assert_eq!(stats.orphans, 0);
                if !evicting {
                    let mut blocks = HashSet::new();
                    let mut bytes = 0;
                    for (prefix, snapshot) in &model {
                        bytes += snapshot.len();
                        for k in 1..=prefix.len() / BLOCK {
                            if blocks.insert(&prefix[..k * BLOCK]) {
                                bytes += weight(&block_of(prefix, k - 1));
                            }
                        }
                    }
                    assert_eq!((stats.blocks, stats.snapshots), (blocks.len(), model.len()));
                    assert_eq!(stats.bytes, bytes);
                }
            }
        }
        for o in open {
            s.end(o.p);
        }
        check(&s);
        assert_eq!(s.stats().orphans, 0);
        // What was held is still right, whatever the store did meanwhile.
        for (prompt, hit) in &held {
            check_hit(prompt, hit);
        }
        eprintln!(
            "seed {seed}: {hits} hits, {cancels} ended before the end, {} snapshots, {} blocks, {} bytes of {cap}",
            s.stats().snapshots,
            s.stats().blocks,
            s.stats().bytes
        );
        assert!(hits > 10);
    }

    /// Whatever a store holds, and however full it is: a prompt that `hold` lets go ahead takes
    /// nothing from those it passes, also when several go ahead one after the other.
    #[test]
    fn what_is_held_for_those_that_wait_stays_while_others_are_saved() {
        let (block, snap) = (block_of(&toks(1, BLOCK), 0).bytes(), 64);
        let mut rng = Rng(11);
        let (mut held, mut refused, mut lost) = (0, 0, 0);
        for round in 0..400 {
            let blocks = 3 + rng.below(12);
            let mut s = store(blocks * (block + 4 * BLOCK) + 4 * snap);
            // A write as `Reuse` makes it: the blocks up to each mark, and a snapshot there.
            let save = |s: &mut PrefixStore, prompt: &[u32], shared: Option<usize>| {
                let mut p = s.begin(prompt);
                let from = s.find(&mut p).map_or(0, |h| h.tokens);
                for mark in snapshot_marks(prompt.len(), from, p.common(), shared) {
                    if !put_blocks(s, &mut p, prompt, mark / BLOCK)
                        || !stored(s.put_snapshot(&mut p, mark, vec![1; snap]))
                    {
                        break;
                    }
                }
                s.end(p);
            };
            for _ in 0..8 {
                let prompt = random_prompt(&mut rng);
                save(&mut s, &prompt, None);
            }
            let waiting = [random_prompt(&mut rng), random_prompt(&mut rng)];
            for _ in 0..3 {
                let next = random_prompt(&mut rng);
                let shared = Some(rng.below(next.len() + 1));
                let known = |s: &PrefixStore| [0, 1].map(|i| s.known(&waiting[i], false, &[]));
                let before = known(&s);
                let passed = [0, 1].map(|i| (&waiting[i][..], false, &[][..]));
                if s.hold(&(&next[..], false, &[]), &passed, block, snap) {
                    save(&mut s, &next, shared);
                    let after = known(&s);
                    assert!((0..2).all(|i| after[i] >= before[i]), "round {round}");
                    held += usize::from(before != [0, 0]);
                } else {
                    refused += 1;
                    // Not for nothing: often they do lose it.
                    save(&mut s, &next, shared);
                    let after = known(&s);
                    lost += usize::from((0..2).any(|i| after[i] < before[i]));
                    break;
                }
            }
            check(&s);
        }
        println!("held {held}, refused {refused}, of which lost {lost}");
        assert!(held > 300 && refused > 20 && lost > 10);
    }

    /// `RUSTFLAGS= cargo test --release --lib time_known -- --ignored --nocapture`: what looking for a
    /// prompt of 200K costs that is kept to its last block, and one that starts like no other.
    #[test]
    #[ignore = "measures time"]
    fn time_known() {
        let mut s = store(usize::MAX);
        let prompt = toks(7, 200_000);
        let mut p = s.begin(&prompt);
        let mark = 97 * BLOCK;
        assert!(put_blocks(&mut s, &mut p, &prompt, 97));
        assert!(stored(s.put_snapshot(
            &mut p,
            mark,
            snapshot_of(&prompt, mark)
        )));
        s.end(p);
        for (what, prompt, want) in [("kept", prompt, mark), ("new", toks(8, 200_000), 0)] {
            let times = (0..50).map(|_| {
                let started = std::time::Instant::now();
                assert_eq!(s.known(&prompt, false, &[]), want);
                started.elapsed()
            });
            let mut times: Vec<_> = times.collect();
            times.sort();
            println!("{what}: median {:?}, most {:?}", times[25], times[49]);
        }
    }

    #[test]
    fn random_calls_agree_with_the_model_with_no_cap() {
        random_test(1, 3000, usize::MAX, sha_chain);
        random_test(2, 3000, usize::MAX, weak);
    }

    #[test]
    fn random_calls_keep_the_count_right_when_full() {
        let cap = 6 * weight(&block_of(&toks(1, BLOCK), 0));
        random_test(3, 3000, cap, sha_chain);
        random_test(4, 3000, cap, weak);
        random_test(5, 3000, 2 * cap, sha_chain);
    }

    /// Writes a prompt whose snapshots have `size` bytes, at the given marks.
    fn put_marks(s: &mut PrefixStore, prompt: &[u32], marks: &[usize], size: usize) {
        let mut p = s.begin(prompt);
        s.find(&mut p);
        for &mark in marks {
            assert!(put_blocks(s, &mut p, prompt, mark / BLOCK));
            assert!(stored(s.put_snapshot(&mut p, mark, vec![mark as u8; size])));
        }
        s.end(p);
        check(s);
    }

    /// The hit that a prompt gets, which counts as a use.
    fn hit_tokens(s: &mut PrefixStore, prompt: &[u32]) -> Option<usize> {
        let mut p = s.begin(prompt);
        s.find(&mut p).map(|h| h.tokens)
    }

    /// The weight of a block of a test prompt, at most.
    const BLOCK_MAX: usize = 4 * BLOCK + 64;

    /// Total bytes now, plus room for one block and a bit less than a snapshot of 10000 bytes.
    fn nearly_full(s: &PrefixStore) -> usize {
        s.stats().bytes + 9000
    }

    const SNAP: usize = 10_000;

    #[test]
    fn a_replaced_snapshot_goes_before_an_idle_one() {
        let mut s = store(usize::MAX);
        let q = toks(1, 2 * BLOCK + 1);
        let conv1 = toks(2, 2 * BLOCK + 1);
        let conv2 = cat(&[&conv1, &toks(3, 2 * BLOCK)]);
        put_marks(&mut s, &q, &[4096], SNAP);
        put_marks(&mut s, &conv1, &[4096], SNAP);
        put_marks(&mut s, &conv2, &[8192], SNAP);
        s.cap = nearly_full(&s);
        // Both snapshots in the conversation are newer than the idle one.
        let r = toks(4, BLOCK + 1);
        put_marks(&mut s, &r, &[2048], SNAP);
        assert_eq!(hit_tokens(&mut s, &q), Some(4096));
        assert_eq!(hit_tokens(&mut s, &conv2), Some(8192));
        assert_eq!(hit_tokens(&mut s, &conv1), None);
        assert_eq!(hit_tokens(&mut s, &r), Some(2048));
        // The blocks of the old turn stay, because the new one needs them.
        assert_eq!(s.stats().blocks, 2 + 4 + 1);
        check(&s);
    }

    #[test]
    fn a_branch_that_is_not_finished_does_not_replace_a_snapshot() {
        let mut s = store(usize::MAX);
        let q = toks(1, 2 * BLOCK + 1);
        let conv1 = toks(2, 2 * BLOCK + 1);
        let conv2 = cat(&[&conv1, &toks(3, 2 * BLOCK)]);
        put_marks(&mut s, &q, &[4096], SNAP);
        put_marks(&mut s, &conv1, &[4096], SNAP);
        // The next turn is being written: its blocks are there and its snapshot is not.
        let mut p = s.begin(&conv2);
        assert_eq!(s.find(&mut p).map(|h| h.tokens), Some(4096));
        assert!(put_blocks(&mut s, &mut p, &conv2, 4));
        s.cap = nearly_full(&s);
        let r = toks(4, BLOCK + 1);
        put_marks(&mut s, &r, &[2048], SNAP);
        // The idle one was used longest ago, and went; the old turn is the only snapshot left
        // of the conversation, and stays when the new turn is cancelled.
        assert_eq!(hit_tokens(&mut s, &q), None);
        s.end(p);
        check(&s);
        assert_eq!(hit_tokens(&mut s, &conv1), Some(4096));
        assert_eq!(hit_tokens(&mut s, &conv2), Some(4096));
        assert_eq!(s.stats().orphans, 0);
    }

    #[test]
    fn a_fork_is_not_replaced() {
        let mut s = store(usize::MAX);
        let start = toks(5, 2 * BLOCK);
        let a = cat(&[&start, &toks(6, BLOCK + 1)]);
        let b = cat(&[&start, &toks(7, BLOCK + 1)]);
        let c = cat(&[&start, &toks(8, 10)]);
        put_marks(&mut s, &a, &[4096, 6144], SNAP);
        put_marks(&mut s, &b, &[6144], SNAP);
        // The fork is the newest, and each branch has a snapshot after it.
        assert_eq!(hit_tokens(&mut s, &c), Some(4096));
        s.cap = nearly_full(&s);
        let r = toks(4, BLOCK + 1);
        put_marks(&mut s, &r, &[2048], SNAP);
        assert_eq!(hit_tokens(&mut s, &c), Some(4096));
        assert_eq!(hit_tokens(&mut s, &b), Some(6144));
        // The branch used longest ago went, and the fork serves the prompt.
        assert_eq!(hit_tokens(&mut s, &a), Some(4096));
        check(&s);
    }

    #[test]
    fn a_writer_that_found_blocks_present_keeps_them_when_the_other_ends() {
        let prompt = toks(1, 3 * BLOCK + 1);
        let mut s = store(usize::MAX);
        let mut a = s.begin(&prompt);
        let mut b = s.begin(&prompt);
        for k in 0..2 {
            assert_eq!(s.put_block(&mut a, k, block_of(&prompt, k)), Put::Added);
            assert_eq!(s.put_block(&mut b, k, block_of(&prompt, k)), Put::Present);
            assert_eq!(s.put_block(&mut b, k, block_of(&prompt, k)), Put::Present);
        }
        check_owners(&s, &[&a, &b]);
        s.end(a);
        check(&s);
        check_owners(&s, &[&b]);
        assert_eq!(s.stats().blocks, 2);
        assert!(write_to(&mut s, &mut b, &prompt, 3 * BLOCK));
        s.end(b);
        check_owners(&s, &[]);
        let stats = s.stats();
        assert_eq!((stats.blocks, stats.snapshots, stats.orphans), (3, 1, 0));
    }

    #[test]
    fn a_writer_that_only_looked_starts_again_from_missing() {
        let prompt = toks(1, 4 * BLOCK + 1);
        let mut s = store(usize::MAX);
        let mut a = s.begin(&prompt);
        let mut b = s.begin(&prompt);
        for k in 0..2 {
            assert_eq!(s.put_block(&mut a, k, block_of(&prompt, k)), Put::Added);
        }
        assert_eq!(s.missing(&mut b), 2);
        s.end(a);
        assert_eq!(s.stats().blocks, 0);
        assert_eq!(s.put_block(&mut b, 2, block_of(&prompt, 2)), Put::Lost);
        assert_eq!(s.missing(&mut b), 0);
        assert!(write_to(&mut s, &mut b, &prompt, 4 * BLOCK));
        s.end(b);
        check(&s);
        assert_eq!(hit_tokens(&mut s, &prompt), Some(4 * BLOCK));
    }

    #[test]
    fn a_writer_starts_again_with_the_blocks_of_its_hit() {
        let a = toks(1, 3 * BLOCK + 1);
        let b = cat(&[&a[..3 * BLOCK], &toks(2, BLOCK + 1)]);
        let c = toks(3, 4 * BLOCK + 1);
        let mut s = store(5 * BLOCK_MAX);
        put_marks(&mut s, &a, &[3 * BLOCK], 40);
        let mut p = s.begin(&b);
        let hit = s.find(&mut p).unwrap();
        assert_eq!(hit.tokens, 3 * BLOCK);
        // Another prompt takes the room, and with it the blocks of `a`.
        put_marks(&mut s, &c, &[4 * BLOCK], 40);
        assert_eq!(hit_tokens(&mut s, &a), None);
        assert_eq!(s.put_block(&mut p, 3, block_of(&b, 3)), Put::Lost);
        assert_eq!(s.missing(&mut p), 0);
        for (k, block) in hit.blocks.iter().enumerate() {
            assert_eq!(s.put_block(&mut p, k, block.clone()), Put::Added);
        }
        assert_eq!(s.put_block(&mut p, 3, block_of(&b, 3)), Put::Added);
        assert_eq!(
            s.put_snapshot(&mut p, 4 * BLOCK, snapshot_of(&b, 4 * BLOCK)),
            Put::Added
        );
        s.end(p);
        check(&s);
        assert_eq!(find(&mut s, &b), Some(4 * BLOCK));
    }

    #[test]
    fn a_forgotten_writer_does_not_keep_the_room() {
        let mut s = store(2 * BLOCK_MAX);
        let a = toks(1, 3 * BLOCK + 1);
        let mut lost = s.begin(&a);
        assert!(put_blocks(&mut s, &mut lost, &a, 2));
        drop(lost);
        let b = toks(2, 3 * BLOCK + 1);
        let mut p = s.begin(&b);
        assert_eq!(s.put_block(&mut p, 0, block_of(&b, 0)), Put::Added);
        assert_eq!(s.stats().blocks, 1);
        check(&s);
        check_owners(&s, &[&p]);
    }

    /// A read within the default context drops what it always did: for a snapshot at the shared part
    /// the old version of its prompt goes back to there, with the blocks that both have behind it,
    /// and its writer has lost them. Only a long read keeps those.
    #[test]
    fn a_short_read_into_a_full_store_drops_what_it_always_did() {
        let old = toks(1, 40 * BLOCK + 1);
        let mut edited = old.clone();
        edited[30 * BLOCK] ^= 1 << 30;
        let other = toks(2, 2 * BLOCK + 1);
        let mut s = store(usize::MAX);
        put_marks(&mut s, &old, &[40 * BLOCK], SNAP);
        put_marks(&mut s, &other, &[2 * BLOCK], SNAP);
        s.cap = nearly_full(&s);
        let mut p = s.begin(&edited);
        assert!(s.find(&mut p).is_none());
        assert_eq!((p.common(), p.long), (30 * BLOCK, false));
        let put = s.put_snapshot(&mut p, 4 * BLOCK, vec![4; SNAP]);
        assert_eq!((put, s.missing(&mut p)), (Put::Added, 4));
        assert_eq!((s.stats().blocks, s.stats().snapshots), (4 + 2, 2));
        let last = s.put_snapshot(&mut p, 40 * BLOCK, vec![5; SNAP]);
        assert_eq!(last, Put::Lost);
        s.end(p);
        check(&s);
        assert_eq!(known(&s, &old), 4 * BLOCK);
        assert_eq!(known(&s, &other), 2 * BLOCK);
    }

    #[test]
    fn a_block_that_took_the_key_is_not_touched_by_the_writer_that_lost_it() {
        let x = cat(&[&block_of_kind(7, 1), &block_of_kind(8, 1), &toks(5, 5)]);
        let w = cat(&[&block_of_kind(9, 1), &block_of_kind(10, 1), &toks(5, 5)]);
        let y = cat(&[&block_of_kind(7, 2), &block_of_kind(8, 2), &toks(5, 5)]);
        let mut s = store(2 * BLOCK_MAX);
        s.chain = clash;
        let mut b = s.begin(&x);
        assert_eq!(s.put_block(&mut b, 0, block_of(&x, 0)), Put::Added);
        // Two blocks of another prompt, and one of `y`, push the first block of `x` out, and
        // `y` takes the key.
        let mut c = s.begin(&w);
        assert!(put_blocks(&mut s, &mut c, &w, 2));
        let mut d = s.begin(&y);
        assert_eq!(s.put_block(&mut d, 0, block_of(&y, 0)), Put::Added);
        check(&s);
        // `b` does not take the block of `y` for its own.
        assert_eq!(s.put_block(&mut b, 1, block_of(&x, 1)), Put::Lost);
        s.end(b);
        check(&s);
        check_owners(&s, &[&d]);
        assert_eq!(s.stats().blocks, 1);
        assert_eq!(s.put_block(&mut d, 1, block_of(&y, 1)), Put::Added);
    }

    #[test]
    fn a_look_before_find_does_not_give_a_hit_as_long_as_the_prompt() {
        let mut s = store(usize::MAX);
        put_marks(&mut s, &toks(1, 2 * BLOCK + 1), &[4096], 40);
        let exact = toks(1, 2 * BLOCK);
        let mut p = s.begin(&exact);
        assert_eq!(s.missing(&mut p), 2);
        assert!(s.find(&mut p).is_none());
        assert_eq!(p.common(), BLOCK);
    }

    #[test]
    fn a_writer_that_ends_leaves_the_blocks_another_builds_on() {
        let prompt = toks(1, 4 * BLOCK + 1);
        let mut s = store(usize::MAX);
        let mut a = s.begin(&prompt);
        assert!(put_blocks(&mut s, &mut a, &prompt, 2));
        let mut b = s.begin(&prompt);
        assert!(put_blocks(&mut s, &mut b, &prompt, 3));
        s.end(b);
        check(&s);
        assert_eq!(s.stats().blocks, 2);
        assert!(write_to(&mut s, &mut a, &prompt, 3 * BLOCK));
        s.end(a);
        let stats = s.stats();
        assert_eq!((stats.blocks, stats.snapshots, stats.orphans), (3, 1, 0));
    }

    #[test]
    fn keys_follow_the_format_the_manifest_the_parent_and_every_token() {
        assert_eq!(DEFAULT_CAP, 16 * 1024 * 1024 * 1024);
        assert_eq!(PrefixStore::new(KV, MAN).stats().cap, DEFAULT_CAP);
        let prompt = toks(1, 2 * BLOCK);
        let keys = |kv: &str, man: &str| PrefixStore::with_cap(kv, man, 0).begin(&prompt).keys;
        let base = keys(KV, MAN);
        assert_ne!(base, keys("fp8-v2", MAN));
        assert_ne!(base, keys(KV, "manifest-b"));
        assert_ne!(keys("ab", "c"), keys("a", "bc"));
        assert_eq!(base, keys(KV, MAN));
        // Every token counts, in each part that is hashed in turn.
        let parent = [3; 32];
        let block = toks(2, BLOCK);
        let key = sha_chain(&parent, &block);
        assert_ne!(key, sha_chain(&[4; 32], &block));
        for at in [0, 1, 255, 256, 257, 1000, BLOCK - 1] {
            let mut other = block.clone();
            other[at] ^= 1;
            assert_ne!(key, sha_chain(&parent, &other), "token {at}");
        }
        // The key of a block follows from the blocks before it.
        let mut other = prompt.clone();
        other[0] ^= 1;
        let s = PrefixStore::with_cap(KV, MAN, 0);
        assert_ne!(s.begin(&other).keys[1], base[1]);
        assert_eq!(s.begin(&prompt[..BLOCK]).keys[..], base[..1]);
    }

    /// The bytes of the service in `fp4b` with the MTP layer, 4,096 times smaller: a block with its
    /// tokens, a state, and a store of 13 GiB.
    const SMALL: usize = 4096;
    const SMALL_BLOCK: usize = 14_417_920 / SMALL;
    const SMALL_STATE: usize = 65_048_600 / SMALL;
    const MILLION: usize = 1_048_576;
    const QUARTER: usize = 262_144;

    /// A store of `gib` for blocks and states of those bytes. The tokens that a block keeps are not
    /// made smaller, so the cap has room for them beside. It checks itself after no call: a million
    /// tokens are 511 blocks, and the check looks at every pair.
    fn small_store(gib: usize) -> PrefixStore {
        let whole = 14_417_920 + 4 * BLOCK;
        let blocks = (gib << 30) / whole;
        let mut s = store((gib << 30) / SMALL + blocks * 4 * BLOCK);
        s.audit = false;
        s
    }

    /// Reads `prompt` as the model does and keeps it as `Reuse` does, until `cut` tokens are read.
    /// Nothing of it may be refused, and what it wrote last has to be there when it ends. Gives the
    /// tokens that it had to read.
    fn read_until(s: &mut PrefixStore, prompt: &[u32], shared: Option<usize>, cut: usize) -> usize {
        let mut p = s.begin(prompt);
        let from = s.find(&mut p).map_or(0, |hit| hit.tokens);
        let mut marks = snapshot_marks(prompt.len(), from, p.common(), shared);
        // The first of them alone is looked at, as `Model::save` does: one that is not ahead would
        // keep all behind it from being put.
        assert!(marks.iter().all(|&at| at > from), "{marks:?} from {from}");
        let end = marks.last().map_or(0, |at| at / BLOCK);
        let missing = s.missing(&mut p);
        let cut = cut.min(prompt.len());
        let mut newest = None;
        for at in (from + BLOCK..=cut).step_by(BLOCK) {
            if (missing..end).contains(&(at / BLOCK - 1)) {
                let block = Arc::new(Block::new(vec![vec![1; SMALL_BLOCK]]));
                let put = s.put_block(&mut p, at / BLOCK - 1, block);
                assert_eq!(put, Put::Added, "the block that ends at {at}");
            }
            if marks.first() == Some(&at) {
                marks.remove(0);
                let put = s.put_snapshot(&mut p, at, vec![2; SMALL_STATE]);
                assert_eq!(put, Put::Added, "the state at {at}");
                newest = Some(at);
            }
            assert!(newest.is_none_or(|at| s.has_snapshot(&mut p, at)));
        }
        s.end(p);
        cut - from
    }

    fn known(s: &PrefixStore, prompt: &[u32]) -> usize {
        s.known(prompt, false, &[])
    }

    /// The client that gives up: it once began again from the first token.
    #[test]
    fn a_long_read_that_is_cut_off_goes_on_from_its_last_state() {
        let prompt = toks(1, MILLION - 5);
        let mut s = small_store(13);
        // The client gives up after 600,000 tokens.
        assert_eq!(read_until(&mut s, &prompt, Some(9_000), 600_000), 600_000);
        assert_eq!(known(&s, &prompt), 524_288);
        // The blocks up to there stay and none after it.
        assert_eq!((s.stats().blocks, s.stats().orphans), (256, 0));
        // It asks again, and gives up again. What is left is still long, and gets states too.
        assert_eq!(
            read_until(&mut s, &prompt, Some(9_000), 700_000),
            700_000 - 524_288
        );
        assert_eq!(known(&s, &prompt), 655_360);
        read_until(&mut s, &prompt, Some(9_000), usize::MAX);
        assert_eq!(known(&s, &prompt), 1_046_528);
        // One cut before the first state on the way keeps the shared part alone, as before.
        let other = toks(2, MILLION);
        read_until(&mut s, &other, Some(9_000), 100_000);
        assert_eq!(known(&s, &other), 8_192);
    }

    /// What does not have more than 262,144 tokens to read is kept as before there were states on the
    /// way: a server without `--context` never has.
    #[test]
    fn only_a_read_past_the_default_context_keeps_states_on_its_way() {
        let before = |len: usize, from: usize, common: usize, shared: Option<usize>| {
            let last = len.saturating_sub(1) / BLOCK * BLOCK;
            let mut marks: Vec<usize> = [Some(last), Some(common), shared]
                .into_iter()
                .flatten()
                .map(|m| m.min(last) / BLOCK * BLOCK)
                .filter(|&m| m > from)
                .collect();
            marks.sort_unstable();
            marks.dedup();
            marks
        };
        let mut rng = Rng(3);
        for _ in 0..20_000 {
            let len = 1 + rng.below(QUARTER);
            let from = rng.below(len) / BLOCK * BLOCK;
            let (common, shared) = (rng.below(QUARTER), Some(rng.below(QUARTER)));
            let got = snapshot_marks(len, from, common, shared);
            assert_eq!(got, before(len, from, common, shared), "{len} from {from}");
            // The next turn of a long conversation.
            let (len, from) = (
                len + 700_000 / BLOCK * BLOCK,
                from + 700_000 / BLOCK * BLOCK,
            );
            let got = snapshot_marks(len, from, common, shared);
            assert_eq!(got, before(len, from, common, shared), "{len} from {from}");
        }
        assert_eq!(snapshot_marks(QUARTER, 0, 0, None), [260_096]);
        assert_eq!(snapshot_marks(QUARTER + 1, 0, 0, None), [131_072, QUARTER]);
        let whole: Vec<usize> = (1..8).map(|i| i * 131_072).chain([1_046_528]).collect();
        assert_eq!(snapshot_marks(MILLION, 0, 0, None), whole);
        // From where a restore ends, on the same places.
        let more = snapshot_marks(MILLION, 526_336, 526_336, Some(9_000));
        assert_eq!(more, [655_360, 786_432, 917_504, 1_046_528]);
        // The shared part and a fork are kept beside them.
        let marks = snapshot_marks(300_000, 0, 140_000, Some(9_000));
        assert_eq!(marks, [8_192, 131_072, 139_264, 262_144, 299_008]);
    }

    /// Nor is what such a read keeps, or what goes for it, of another kind than before.
    #[test]
    fn no_read_within_the_default_context_counts_as_long() {
        let mut s = small_store(4);
        for seed in 1..6 {
            let prompt = toks(seed % 3, QUARTER);
            let mut p = s.begin(&prompt);
            s.find(&mut p);
            assert!(!p.long);
            read_until(&mut s, &prompt, Some(140_000), usize::MAX);
        }
        assert!(s.map.values().all(|e| !e.way && e.class() > 0));
        // The next turn of a long conversation is none either, and a new one is.
        let long = toks(9, MILLION);
        for (len, want) in [(MILLION - 9_000, true), (MILLION, false)] {
            let mut p = s.begin(&long[..len]);
            s.find(&mut p);
            assert_eq!(p.long, want);
            s.set_cap(usize::MAX);
            read_until(&mut s, &long[..len], None, usize::MAX);
        }
        assert_eq!(s.map.values().filter(|e| e.way).count(), 7);
    }

    /// The 13 GiB of the service with a prompt of a million tokens in it: `read_until` holds that
    /// nothing of a prompt that is read is refused or lost.
    #[test]
    fn a_million_tokens_and_three_of_262144_share_the_store_of_the_service() {
        let long = toks(1, MILLION);
        let short: Vec<_> = (2..6).map(|seed| toks(seed, QUARTER)).collect();
        // The long one first, last, and between them.
        for place in 0..=3 {
            let mut s = small_store(13);
            for (i, prompt) in short[..3].iter().enumerate() {
                if i == place {
                    read_until(&mut s, &long, None, usize::MAX);
                }
                read_until(&mut s, prompt, None, usize::MAX);
            }
            if place == 3 {
                read_until(&mut s, &long, None, usize::MAX);
            }
            // All of them are there, and asked in turn none is read again.
            for _ in 0..3 {
                assert!(read_until(&mut s, &long, None, usize::MAX) <= BLOCK);
                for prompt in &short[..3] {
                    assert!(read_until(&mut s, prompt, None, usize::MAX) <= BLOCK);
                }
            }
            // A fourth takes the states on the way, and then the prompt used longest ago.
            read_until(&mut s, &short[3], None, usize::MAX);
            assert_eq!(known(&s, &short[3]), 260_096);
            for prompt in &short[..3] {
                assert_eq!(known(&s, prompt), 260_096, "place {place}");
            }
            assert_eq!(known(&s, &long), 0, "place {place}");
        }
    }

    /// Two of a million tokens take 13.98 GiB: 13 hold one of them, 15 both. In 13 each pushes the
    /// other out whole, as before there were states on the way, and never itself.
    #[test]
    fn two_prompts_of_a_million_tokens_need_a_store_for_both() {
        let two = [toks(1, MILLION), toks(2, MILLION)];
        for (gib, again) in [(13, MILLION), (15, BLOCK)] {
            let mut s = small_store(gib);
            for (prompt, want) in two.iter().chain(&two).zip([MILLION, MILLION, again, again]) {
                assert_eq!(
                    read_until(&mut s, prompt, None, usize::MAX),
                    want,
                    "{gib} GiB"
                );
                assert_eq!(known(&s, prompt), 1_046_528);
                // The turn that follows at once reads its end only.
                assert_eq!(read_until(&mut s, prompt, None, usize::MAX), BLOCK);
            }
        }
        // One that is cut off before it needed all the room leaves the other whole.
        let mut s = small_store(13);
        read_until(&mut s, &two[0], None, usize::MAX);
        read_until(&mut s, &two[1], None, 800_000);
        assert_eq!(known(&s, &two[1]), 786_432);
        assert_eq!(known(&s, &two[0]), 1_046_528);
        assert_eq!(read_until(&mut s, &two[0], None, usize::MAX), BLOCK);
    }

    /// A long conversation is changed in its middle, and its old version is what goes next: the
    /// blocks that both have must stay, although no state of the new one is behind them yet.
    /// `read_until` holds that nothing of the new one is refused or lost, whatever is left of the
    /// states of the old one when it begins.
    #[test]
    fn a_long_prompt_changed_in_its_middle_keeps_the_blocks_it_has_in_common() {
        let long = toks(1, MILLION - 50_000);
        let mut edited = long.clone();
        edited[300_000] ^= 1 << 30;
        let next = cat(&[&edited, &toks(9, 3_000)]);
        let (small, whole) = (toks(3, BLOCK + 1), SMALL_BLOCK + 4 * BLOCK + SMALL_STATE);
        let mut found = Vec::new();
        for gone in 0..=8 {
            let mut s = small_store(13);
            read_until(&mut s, &long, Some(9_000), usize::MAX);
            read_until(&mut s, &toks(2, QUARTER), None, usize::MAX);
            // So many of the seven states on the way and the one of the shared part make room.
            s.set_cap(s.stats().bytes + whole - gone * SMALL_STATE);
            read_until(&mut s, &small, None, usize::MAX);
            assert_eq!(known(&s, &long), 997_376, "{gone} gone");
            s.set_cap(s.stats().bytes);
            found.push(known(&s, &edited));
            read_until(&mut s, &edited, Some(9_000), usize::MAX);
            assert_eq!(
                read_until(&mut s, &next, None, usize::MAX),
                4_200,
                "{gone} gone"
            );
        }
        // The last case is the one with nothing of the old version to begin from.
        assert_eq!((found[0], found[8]), (262_144, 0), "{found:?}");
    }

    /// What the states on the way take of a full store, they take from each other first, and not
    /// from the state of a system prompt, which another conversation begins from.
    #[test]
    fn states_on_the_way_go_before_that_of_the_shared_part() {
        let long = toks(1, MILLION);
        let other = cat(&[&long[..9_000], &toks(2, 3_000)]);
        // Room for the prompt, its two states of before, and the newest on the way.
        let mut s = store(PrefixStore::need(511, SMALL_BLOCK, 3 * SMALL_STATE));
        s.audit = false;
        read_until(&mut s, &long, Some(9_000), usize::MAX);
        assert_eq!(known(&s, &long), 1_046_528);
        assert_eq!(known(&s, &other), 8_192);
    }

    /// `hold` counts the states on the way of the prompt that wants to go ahead.
    #[test]
    fn a_long_read_goes_ahead_only_with_room_for_its_states_on_the_way() {
        let (waits, next) = (toks(1, QUARTER), toks(2, MILLION));
        let whole = |blocks: usize| blocks * (SMALL_BLOCK + 4 * BLOCK);
        // Seven on the way, and those at the three marks of every prompt.
        let need = whole(127) + SMALL_STATE + whole(511) + 10 * SMALL_STATE;
        for (cap, goes) in [(need, true), (need - 1, false)] {
            let mut s = store(need);
            s.audit = false;
            read_until(&mut s, &waits, None, usize::MAX);
            s.set_cap(cap);
            let (next, waits) = ((&next[..], false, &[][..]), [(&waits[..], false, &[][..])]);
            assert_eq!(s.hold(&next, &waits, SMALL_BLOCK, SMALL_STATE), goes);
            if goes {
                read_until(&mut s, next.0, Some(9_000), usize::MAX);
                assert_eq!(known(&s, waits[0].0), 260_096);
            }
        }
    }

    #[test]
    fn choosing_what_to_drop_costs_little_with_1000_blocks() {
        let mut s = store(usize::MAX);
        s.audit = false;
        for n in 0..200 {
            let prompt = toks(n + 1, 5 * BLOCK + 1);
            let mut p = s.begin(&prompt);
            assert!(put_blocks(&mut s, &mut p, &prompt, 5));
            assert_eq!(s.put_snapshot(&mut p, 5 * BLOCK, vec![0; 64]), Put::Added);
            s.end(p);
        }
        check(&s);
        assert_eq!((s.stats().blocks, s.stats().snapshots), (1000, 200));
        let t = Instant::now();
        for _ in 0..1000 {
            assert!(std::hint::black_box(&s).victim(None).is_some());
        }
        eprintln!(
            "1000 blocks, 200 snapshots: {:?} to choose a victim",
            t.elapsed() / 1000
        );
    }
}
