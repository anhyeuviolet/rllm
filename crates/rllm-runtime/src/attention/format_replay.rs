//! A KV format against BF16 on the same inputs, for the replays of saved blocks and for tests. It
//! works in a build with the feature `testing` only: the kernels of a service have no hook between
//! writing keys and values and reading them.
//!
//! Two things must be the same bit for bit, for prompts and steps of any length. What is stored is
//! what the host version of the format makes of the keys and values that BF16 stores. And the
//! output, the chosen groups and the index are those of the BF16 kernels when every new key and
//! value goes through the format before anything reads it, as the reference was measured.
use super::*;
use crate::exec::AuxBranch;
use std::cell::RefCell;

/// The stored bytes of blocks, and those beside them.
pub(super) type Stored = (Vec<u8>, Vec<u8>);
/// New tokens in a BF16 cache: addresses of keys and values, the first new token and how many.
pub(crate) type New = (u64, u64, usize, usize);

/// One attention layer outside of a model, in any KV format: the kernels, and pages for sessions.
pub(super) struct OneLayer {
    pub ops: AttentionOps,
    pub kv: Rc<PagedKv>,
    pub capacity: usize,
}
type Paged = (Rc<SessionPages>, QsaCache);
impl OneLayer {
    pub fn new(
        stream: &Arc<CudaStream>,
        t: &TextConfig,
        format: &'static KvFormat,
        sessions: usize,
        capacity: usize,
    ) -> Result<Self> {
        let mut one = t.clone();
        one.layer_types = vec![LayerType::FullAttention];
        let layout = kv::layout(&one, capacity as u64, format)?;
        let beside = kv::beside(&layout, format)?;
        let pages = sessions * layout.pages(capacity as u64);
        Ok(Self {
            ops: AttentionOps::with_kv(stream.clone(), t, format, beside)?,
            kv: PagedKv::new(stream, format, layout, sessions, pages)?,
            capacity,
        })
    }
    pub fn open(&self) -> Result<Paged> {
        let pages = self.kv.open(self.capacity)?;
        let cache = self.ops.qsa_cache_paged(self.capacity, 0, &pages)?;
        Ok((pages, cache))
    }
}

/// BF16 kernels whose new keys and values go through a format before anything reads them.
pub(super) struct Squeezed {
    pub layer: OneLayer,
    pub new: Rc<RefCell<Vec<New>>>,
    /// What the format stores for them, keys and values of each in turn, the bytes beside last.
    pub stored: Rc<RefCell<Vec<Stored>>>,
}
impl Squeezed {
    pub fn new(
        s: &Arc<CudaStream>,
        t: &TextConfig,
        format: &'static KvFormat,
        sessions: usize,
        capacity: usize,
    ) -> Result<Self> {
        let mut layer = OneLayer::new(s, t, &BF16, sessions, capacity)?;
        let new = Rc::new(RefCell::new(Vec::<New>::new()));
        let stored = Rc::new(RefCell::new(Vec::new()));
        let (todo, done, s) = (new.clone(), stored.clone(), s.clone());
        layer.ops.set_between(Box::new(move || {
            for (keys, values, past, n) in todo.take() {
                for at in [keys, values] {
                    // SAFETY: the caller wrote addresses of caches that live through the call.
                    let view =
                        unsafe { s.upgrade_device_ptr::<u16>(at + (past * 1024) as u64, n * 512) };
                    let mut view = std::mem::ManuallyDrop::new(view);
                    let (data, beside) = format.encode_all(&s.clone_dtoh(&*view)?);
                    s.memcpy_htod(&format.decode_all(&data, &beside), &mut *view)?;
                    done.borrow_mut().push((data, beside));
                }
            }
            s.synchronize()?;
            Ok(())
        }))?;
        Ok(Self { layer, new, stored })
    }
    /// The tokens that the next call writes.
    pub fn expect(&self, new: Vec<New>) {
        self.new.replace(new);
        self.stored.take();
    }
}

/// Where the `n` tokens after `past` go.
pub(crate) fn new_tokens(s: &Arc<CudaStream>, c: &QsaCache, past: usize, n: usize) -> New {
    let [keys, values, ..] = c.pointers(s);
    (keys, values, past, n)
}

fn same<T: PartialEq>(what: &str, got: &[T], want: &[T]) -> Result<()> {
    if got.len() != want.len() {
        return Err(RuntimeError::Verification(format!("{what}: length")));
    }
    match got.iter().zip(want).position(|(a, b)| a != b) {
        None => Ok(()),
        Some(at) => Err(RuntimeError::Verification(format!(
            "{what}: wrong bits from value {at} of {}",
            want.len()
        ))),
    }
}

/// The same session in both.
pub(crate) struct Session {
    pub(super) format: Paged,
    pub(super) squeezed: Paged,
}
impl Session {
    /// The state of a step, for the format and for the squeezed BF16.
    pub fn pointers(&self, s: &Arc<CudaStream>) -> [Vec<u64>; 2] {
        [&self.format, &self.squeezed].map(|(_, c)| c.pointers(s).into())
    }
    /// Where `n` tokens after `past` go in the squeezed BF16.
    pub fn new_tokens(&self, s: &Arc<CudaStream>, past: usize, n: usize) -> New {
        new_tokens(s, &self.squeezed.1, past, n)
    }
    /// Pages for `tokens` tokens.
    pub fn grow(&self, tokens: usize) -> Result<()> {
        self.format.0.grow(tokens)?;
        self.squeezed.0.grow(tokens)
    }
}

/// A KV format beside BF16 whose keys and values go through it.
pub(crate) struct Twins {
    pub(super) format: OneLayer,
    squeezed: Squeezed,
}
impl Twins {
    pub fn new(
        stream: &Arc<CudaStream>,
        t: &TextConfig,
        format: &'static KvFormat,
        sessions: usize,
        capacity: usize,
    ) -> Result<Self> {
        Ok(Self {
            format: OneLayer::new(stream, t, format, sessions, capacity)?,
            squeezed: Squeezed::new(stream, t, format, sessions, capacity)?,
        })
    }
    pub fn open(&self) -> Result<Session> {
        // The workspace of a replay has room for the session of BF16 and no other.
        let _outside = workspace::outside();
        Ok(Session {
            format: self.format.open()?,
            squeezed: self.squeezed.layer.open()?,
        })
    }
    pub fn name(&self) -> &'static str {
        self.format.ops.format.name
    }
    fn squeezed_all(&self, label: &str) -> Result<()> {
        if self.squeezed.new.borrow().is_empty() {
            return Ok(());
        }
        let what = format!("{label}: the new keys and values were not squeezed");
        Err(RuntimeError::Verification(what))
    }
    /// The next tokens of a session: the output and the chosen groups, which are the same in both.
    pub fn read(
        &mut self,
        label: &str,
        x: &CudaSlice<u16>,
        w: &QsaWeights,
        session: &mut Session,
    ) -> Result<(Vec<u16>, Vec<i32>)> {
        let s = self.format.ops.stream.clone();
        let (past, n) = (session.format.1.past, rows(x.len(), H)?);
        session.grow(past + n)?;
        let run = |ops: &mut AttentionOps, cache: &mut QsaCache| -> Result<_> {
            let (y, picks) = ops.qsa(x, w, cache)?;
            Ok((s.clone_dtoh(&*y)?, s.clone_dtoh(&*picks)?))
        };
        let got = run(&mut self.format.ops, &mut session.format.1)?;
        let new = new_tokens(&s, &session.squeezed.1, past, n);
        self.squeezed.expect(vec![new]);
        let want = run(&mut self.squeezed.layer.ops, &mut session.squeezed.1)?;
        self.squeezed_all(label)?;
        let label = format!(
            "{label} tokens {past}..{}: {} against squeezed BF16",
            past + n,
            self.format.ops.format
        );
        same(&format!("{label}, output"), &got.0, &want.0)?;
        same(&format!("{label}, groups"), &got.1, &want.1)?;
        Ok(got)
    }
    /// A decode step of several rows, described for the format and for the squeezed BF16. `new` is
    /// what it writes there.
    pub fn rows(
        &mut self,
        label: &str,
        x: &CudaSlice<u16>,
        w: &QsaWeights,
        steps: [&Step; 2],
        new: Vec<New>,
        (layer, aux): (usize, &mut AuxBranch),
    ) -> Result<CudaSlice<u16>> {
        let s = self.format.ops.stream.clone();
        let got = s.clone_dtoh(&*self.format.ops.qsa_rows(x, w, steps[0], layer, aux)?)?;
        self.squeezed.expect(new);
        let ops = &mut self.squeezed.layer.ops;
        let want = s.clone_dtoh(&*ops.qsa_rows(x, w, steps[1], layer, aux)?)?;
        self.squeezed_all(label)?;
        let format = self.format.ops.format;
        same(
            &format!("{label}: {format} against squeezed BF16"),
            &got,
            &want,
        )?;
        Ok(s.clone_htod(&got)?)
    }
    /// Holds all that is stored of `n` tokens to what `plain`, the BF16 cache after the same
    /// inputs, makes of it, and the index to that of BF16.
    pub fn check_stored(
        &self,
        label: &str,
        session: &Session,
        plain: &QsaCache,
        n: usize,
    ) -> Result<()> {
        let s = &self.format.ops.stream;
        let (cache, format) = (&session.format.1, self.format.ops.format);
        for (array, name) in [(kv::KEYS, "keys"), (kv::VALUES, "values")] {
            // All of them, so that nothing that was there before changes either.
            let (data, beside) = cache.stored(s, array, n)?;
            let (want, want_beside) = format.encode_all(&plain.read(s, array, n)?);
            same(&format!("{label}: {format}, {name}"), &data, &want)?;
            let what = format!("{label}: {format}, beside the {name}");
            same(&what, &beside, &want_beside)?;
        }
        let groups = n.div_ceil(4) * 128;
        let index = |c: &QsaCache| -> Result<Vec<u16>> {
            let mut all = s.clone_dtoh(&c.compressed.slice(..groups))?;
            all.extend(s.clone_dtoh(&*c.tail)?);
            Ok(all)
        };
        same(
            &format!("{label}: {format}, index"),
            &index(cache)?,
            &index(plain)?,
        )
    }
}

/// Holds a KV format to all that the module demands, in a replay of prompts, and its output to the
/// limit approved for the format. Wrong bits end the replay at once. An output over the limit
/// ends it after everything is measured.
///
/// The limit is for the error of a whole attention block, as it was measured on the reference: all
/// tokens of a prompt together, and the cached step after it, of prompts of 3,999 and 15,995
/// tokens. Single rows went up to twice as far, so the few rows of a short prompt say nothing about
/// it: below the budget of the indexer the output is printed and not judged. Its bits are. Without
/// an approved limit that goes for every length.
pub(super) struct FormatReplay {
    twins: Twins,
    pub session: Option<Session>,
    pub worst: DiffMetrics,
    pub cases: usize,
    judged: usize,
    limit: Option<BlockLimit>,
    pub over: Vec<String>,
}
impl FormatReplay {
    pub fn new(
        stream: &Arc<CudaStream>,
        t: &TextConfig,
        format: &'static KvFormat,
        capacity: usize,
    ) -> Result<Self> {
        let limit = format
            .out_limit
            .map(|[rel_l2, max_abs_over_max_ref]| BlockLimit {
                rel_l2,
                max_abs_over_max_ref,
            });
        if limit.is_none() {
            // The scripts tell by this line why nothing was judged.
            println!(
                "KV {format} has no approved limit: its bits are checked, its output is printed only"
            );
        }
        Ok(Self {
            twins: Twins::new(stream, t, format, 1, capacity)?,
            session: None,
            worst: DiffMetrics {
                max_abs: 0.0,
                max_ref: 0.0,
                rel_l2: 0.0,
                peak: 0.0,
            },
            cases: 0,
            judged: 0,
            limit,
            over: Vec::new(),
        })
    }
    /// The next calls are about another prompt or layer.
    pub fn start(&mut self) -> Result<()> {
        // Its pages first, so that they are there for the new one.
        self.session = None;
        self.session = Some(self.twins.open()?);
        Ok(())
    }
    /// The same pieces again. `plain` is the BF16 cache after them, with its selection.
    pub fn check<'a>(
        &mut self,
        label: &str,
        pieces: impl Iterator<Item = &'a [u16]>,
        w: &QsaWeights,
        plain: (&QsaCache, &[i32]),
        want: &[u16],
    ) -> Result<()> {
        let stream = self.twins.format.ops.stream.clone();
        let session = self.session.as_mut().ok_or_else(|| invalid("no session"))?;
        let (past, all) = (session.format.1.past, plain.0.past);
        let (mut y, mut picks) = (Vec::new(), Vec::new());
        for piece in pieces {
            let x = stream.clone_htod(piece)?;
            let (out, picked) = self.twins.read(label, &x, w, session)?;
            y.extend(out);
            picks.extend(picked);
        }
        let format = self.twins.format.ops.format;
        if session.format.1.past != all || picks != plain.1 {
            return Err(RuntimeError::Verification(format!(
                "{label}: {format} chooses other groups than BF16 in spite of the same index"
            )));
        }
        self.twins.check_stored(label, session, plain.0, all)?;
        let d = diff_bf16(&y, want)?;
        let limit = self.limit.as_ref();
        let limit = limit.filter(|_| all > self.twins.format.ops.budget);
        println!(
            "KV {format} {label} tokens {past}..{all} out rel_l2={:.6} peak={:.6} {}",
            d.rel_l2,
            d.peak,
            if limit.is_some() {
                "judged"
            } else {
                "printed only"
            }
        );
        if let Some(limit) = limit {
            // As an error over the limit, so is NaN.
            let within = d.rel_l2 <= limit.rel_l2 && d.peak <= limit.max_abs_over_max_ref;
            self.judged += 1;
            if !within {
                self.over.push(format!("{label}: {d:?}"));
            }
        }
        self.worst.rel_l2 = self.worst.rel_l2.max(d.rel_l2);
        self.worst.peak = self.worst.peak.max(d.peak);
        self.cases += 1;
        Ok(())
    }
    pub fn finish(self, summary: &mut crate::summary::Summary) -> Result<()> {
        let format = self.twins.format.ops.format;
        let name = format!("kv_format.{format}.out");
        let (worst, limit) = (self.worst, self.limit);
        summary.add(&name, self.cases, worst.rel_l2, worst.peak);
        println!(
            "{name} cases={} rel_l2={:.10} peak={:.10}",
            self.cases, worst.rel_l2, worst.peak
        );
        // The scripts tell a missed limit from wrong bits by these lines.
        if let Some(limit) = limit.filter(|_| !self.over.is_empty()) {
            for over in &self.over {
                println!("MISSED {limit:?} {over}");
            }
            return Err(RuntimeError::Verification(format!(
                "{} outputs of the KV format {format} exceed {limit:?}: {}",
                self.over.len(),
                self.over.join("; ")
            )));
        }
        println!(
            "KV_FORMAT_OK {format} cases={} judged={}",
            self.cases, self.judged
        );
        Ok(())
    }
}
