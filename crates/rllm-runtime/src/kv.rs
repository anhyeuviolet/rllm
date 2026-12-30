//! KV pages of the resident model: which arrays a session has, and when its pages may go back.
use crate::{Result, RuntimeError, kv_format::KvFormat};
use cudarc::driver::{CudaStream, sys};
use rllm_checkpoint::qwen4::{LayerType, TextConfig};
use rllm_cuda::VmmMapper;
use rllm_pool::{KvArray, KvLayout, KvPool, PageSize, PoolError, Refusal};
use sha2::{Digest, Sha256};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
};

/// The arrays of an attention layer, in order: keys, values, the compressed keys of the indexer,
/// and what the format keeps beside the blocks of keys and values, if anything.
pub(crate) const KEYS: usize = 0;
pub(crate) const VALUES: usize = 1;
pub(crate) const INDEX: usize = 2;
pub(crate) const BESIDE: usize = 3;
pub(crate) const PAGE: u64 = PageSize::Small2MiB.bytes();

/// Arrays per attention layer.
fn arrays(format: &KvFormat) -> usize {
    BESIDE + usize::from(format.beside_bytes > 0)
}

/// The arrays of one session, attention layers in order.
pub fn layout(t: &TextConfig, positions: u64, format: &KvFormat) -> Result<KvLayout> {
    let blocks = t.num_key_value_heads * t.head_dim / crate::kv_format::BLOCK as u64;
    let token = KvArray {
        unit_tokens: 1,
        unit_bytes: blocks * format.block_bytes as u64,
    };
    // Of the keys and the values together, so that they share a page.
    let beside = KvArray {
        unit_tokens: 1,
        unit_bytes: 2 * blocks * format.beside_bytes as u64,
    };
    let group = KvArray {
        unit_tokens: t.indexer_compress_ratio,
        unit_bytes: t.indexer_kv_heads * t.indexer_head_dim * 2,
    };
    let layers = t
        .layer_types
        .iter()
        .filter(|&&kind| kind == LayerType::FullAttention);
    let layer = [token, token, group, beside];
    let layers = layers.flat_map(|_| &layer[..arrays(format)]);
    let arrays = layers.copied().collect();
    Ok(KvLayout::new(arrays, positions, PAGE)?)
}

/// The bytes from the keys of a layer to what lies beside its blocks, 0 without such an array. The
/// kernels are compiled with this number, so it has to be the same in every layer. Every slot
/// has the same layout, so it is the same for every session too.
pub fn beside(layout: &KvLayout, format: &KvFormat) -> Result<u64> {
    if format.beside_bytes == 0 {
        return Ok(0);
    }
    let n = arrays(format);
    let mut far = (0..layout.arrays() / n)
        .map(|layer| layout.offset(layer * n + BESIDE) - layout.offset(layer * n + KEYS));
    let first = far.next();
    first
        .filter(|&first| layout.arrays().is_multiple_of(n) && far.all(|other| other == first))
        .ok_or_else(|| {
            RuntimeError::Invalid(format!("KV layers are not laid out alike: {layout:?}"))
        })
}

pub(crate) struct PagedKv {
    format: &'static KvFormat,
    pool: RefCell<KvPool<VmmMapper>>,
    stream: Arc<CudaStream>,
    poison: Cell<Option<u32>>,
}

impl PagedKv {
    /// Creates `pages` pages shared by up to `sessions` sessions, for a [`layout`] of `format`.
    pub fn new(
        stream: &Arc<CudaStream>,
        format: &'static KvFormat,
        layout: KvLayout,
        sessions: usize,
        pages: usize,
    ) -> Result<Rc<Self>> {
        let (mapper, pages) =
            VmmMapper::new(stream.context(), sessions, layout.span(), PAGE, pages)?;
        Ok(Rc::new(Self {
            format,
            pool: RefCell::new(KvPool::new(layout, sessions, pages, mapper)),
            stream: stream.clone(),
            poison: Cell::new(None),
        }))
    }

    pub fn format(&self) -> &'static KvFormat {
        self.format
    }
    pub fn beside(&self) -> Result<u64> {
        beside(self.pool.borrow().layout(), self.format)
    }
    pub fn check(&self, tokens: usize) -> std::result::Result<(), Refusal> {
        self.pool.borrow().check(tokens as u64)
    }
    /// As [`KvPool::fit`].
    pub fn fit(&self, tokens: &[usize]) -> usize {
        let tokens: Vec<u64> = tokens.iter().map(|&n| n as u64).collect();
        self.pool.borrow().fit(&tokens)
    }
    /// Pages mapped now, set aside now, mapped at most so far, and in total.
    pub fn pages(&self) -> [usize; 4] {
        let pool = self.pool.borrow();
        [
            pool.mapped_pages(),
            pool.reserved_pages(),
            pool.peak_mapped_pages(),
            pool.total_pages(),
        ]
    }
    /// As [`KvPool::shrink`]. The card has the memory again when this returns.
    pub fn shrink(&self, pages: usize) -> Result<()> {
        Ok(self.pool.borrow_mut().shrink(pages)?)
    }
    pub fn peak_bytes(&self) -> usize {
        self.pages()[2] * PAGE as usize
    }
    /// Fill every page with this pattern before a session gets it. For tests: a session that
    /// reads what it has not written yet gives another output under another pattern. NaN alone
    /// is not enough, because the indexer scores it like the zeros of a fresh cache.
    pub fn poison(&self, pattern: Option<u32>) {
        self.poison.set(pattern);
    }

    /// Bytes of `tokens` tokens in each array, if they fill whole units of all of them.
    pub fn block_bytes(&self, tokens: u64) -> Option<Vec<usize>> {
        let pool = self.pool.borrow();
        let layout = pool.layout();
        (0..layout.arrays())
            .map(|i| {
                let array = layout.array(i);
                let whole = tokens.is_multiple_of(array.unit_tokens);
                whole.then_some((tokens / array.unit_tokens * array.unit_bytes) as usize)
            })
            .collect()
    }

    /// Tokens and bytes of one unit of array `array`.
    pub fn unit(&self, array: usize) -> (usize, usize) {
        let unit = self.pool.borrow().layout().array(array);
        (unit.unit_tokens as usize, unit.unit_bytes as usize)
    }

    pub fn open(self: &Rc<Self>, tokens: usize) -> Result<Rc<SessionPages>> {
        let slot = self.pool.borrow_mut().open(tokens as u64)?;
        Ok(Rc::new(SessionPages {
            kv: self.clone(),
            slot,
        }))
    }
}

/// The pages of one session. They return to the pool once every array view is gone.
pub(crate) struct SessionPages {
    kv: Rc<PagedKv>,
    slot: usize,
}

impl SessionPages {
    /// Backs the first `tokens` tokens. Call it before launching a kernel that reaches them.
    pub fn grow(&self, tokens: usize) -> Result<()> {
        let (poison, stream) = (self.kv.poison.get(), &self.kv.stream);
        let fresh = |mapper: &mut VmmMapper, offset: u64| {
            let Some(pattern) = poison else {
                return Ok(());
            };
            let at = mapper.address(self.slot, offset);
            // SAFETY: the page was just mapped. Kernels of this session follow on this stream.
            unsafe { sys::cuMemsetD32Async(at, pattern, PAGE as usize / 4, stream.cu_stream()) }
                .result()
                .map_err(|e| PoolError::BackendFailure(e.to_string()))
        };
        Ok(self
            .kv
            .pool
            .borrow_mut()
            .grow(self.slot, tokens as u64, fresh)?)
    }

    pub fn format(&self) -> &'static KvFormat {
        self.kv.format
    }

    /// Its place among the sessions of the pool, which no other open session has.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Address of an array of the `layer`-th attention layer, such as [`KEYS`].
    pub fn address(&self, layer: usize, array: usize) -> u64 {
        let pool = self.kv.pool.borrow();
        let offset = pool.layout().offset(layer * arrays(self.kv.format) + array);
        pool.mapper().address(self.slot, offset)
    }

    /// Tokens and bytes of one unit of array `array`, such as a group of the index.
    pub fn unit(&self, array: usize) -> (usize, usize) {
        self.kv.unit(array)
    }

    /// Arrays of one attention layer: the `layer`-th attention layer has arrays
    /// `layer * n..(layer + 1) * n`, in the order of [`KEYS`] and the others.
    pub fn arrays_per_layer(&self) -> usize {
        arrays(self.kv.format)
    }

    /// Address and size of the units of `array` that hold tokens `from..from + tokens`, rounded
    /// outward to whole units of the array. Unlike [`Self::block`] it reaches no unit past the last
    /// of those tokens, so the pages of a partial chunk back all of it.
    pub fn rows(&self, array: usize, from: usize, tokens: usize) -> (u64, usize) {
        let pool = self.kv.pool.borrow();
        let unit = pool.layout().array(array);
        let first = from as u64 / unit.unit_tokens;
        let end = (from + tokens) as u64;
        let end = end.div_ceil(unit.unit_tokens);
        let offset = pool.layout().offset(array) + first * unit.unit_bytes;
        let bytes = (end - first) * unit.unit_bytes;
        (pool.mapper().address(self.slot, offset), bytes as usize)
    }

    /// Address and size of block `index` in every array, where `sizes` are the bytes of a block
    /// from [`PagedKv::block_bytes`].
    pub fn block(&self, index: usize, sizes: &[usize]) -> Vec<(u64, usize)> {
        let pool = self.kv.pool.borrow();
        let at = |(array, &bytes): (usize, &usize)| {
            let offset = pool.layout().offset(array) + (index * bytes) as u64;
            (pool.mapper().address(self.slot, offset), bytes)
        };
        sizes.iter().enumerate().map(at).collect()
    }
}

impl Drop for SessionPages {
    fn drop(&mut self) {
        let ctx = self.kv.stream.context();
        // An error recorded earlier would come back from the next call and look like a failure
        // to wait or to unmap. Set it aside, and leave it for whoever asks next.
        let earlier = ctx.check_err();
        // A kernel on any stream may still read the pages. If that cannot be ruled out they
        // stay mapped.
        let bound = rllm_cuda::context::bind(ctx);
        let closed = match bound.and_then(|()| ctx.synchronize()) {
            Ok(()) => self.kv.pool.borrow_mut().close(self.slot),
            Err(e) => {
                ctx.record_err::<()>(Err(e));
                Err(PoolError::BackendFailure(e.to_string()))
            }
        };
        if let Err(e) = closed {
            eprintln!("KV slot {} stays out of use: {e}", self.slot);
        }
        ctx.record_err(earlier);
    }
}

/// Adds a device array to a digest.
pub(crate) fn digest<T, S>(stream: &Arc<CudaStream>, data: &S, into: &mut Sha256) -> Result<()>
where
    T: cudarc::driver::DeviceRepr,
    S: cudarc::driver::DevicePtr<T>,
{
    into.update(&bytes(stream, data)?);
    Ok(())
}

/// The bytes of a device array, once the stream is idle.
pub(crate) fn bytes<T, S>(stream: &Arc<CudaStream>, data: &S) -> Result<Vec<u8>>
where
    T: cudarc::driver::DeviceRepr,
    S: cudarc::driver::DevicePtr<T>,
{
    let mut host = vec![0u8; data.len() * size_of::<T>()];
    let (at, _guard) = data.device_ptr(stream);
    stream.synchronize()?;
    // SAFETY: `host` is as long as the device array, and the stream is idle.
    let code = unsafe { sys::cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), at, host.len()) };
    code.result().map_err(RuntimeError::Driver)?;
    Ok(host)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_format::{BF16, FP4, FP4B, FP8};

    fn config() -> TextConfig {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
        );
        let config: rllm_checkpoint::qwen4::Config =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        config.text_config
    }

    #[test]
    fn qwen4_sessions_take_the_planned_pages() {
        let l = layout(&config(), 262_144, &BF16).unwrap();
        assert_eq!(l.arrays(), 30);
        assert_eq!(beside(&l, &BF16).unwrap(), 0);
        // Ten layers of 128 + 128 + 8 pages, as measured.
        assert_eq!(l.pages(262_144), 2640);
        assert_eq!([l.pages(1), l.pages(2048), l.pages(2049)], [30, 30, 50]);

        let l = layout(&config(), 262_144, &FP8).unwrap();
        // Ten layers of 64 + 64 + 8 pages, and one for all scales.
        assert_eq!((l.arrays(), l.pages(262_144)), (40, 1370));
        assert_eq!([l.pages(1), l.pages(4096), l.pages(4097)], [40, 40, 60]);
        // Keys, values, compressed keys, scales.
        assert_eq!(beside(&l, &FP8).unwrap(), (64 + 64 + 8) * PAGE);

        for format in [&FP4, &FP4B] {
            let l = layout(&config(), 262_144, format).unwrap();
            // Ten layers of 32 + 32 pages, and 8 + 8 for the compressed keys and the scales.
            assert_eq!((l.arrays(), l.pages(262_144)), (40, 800));
            assert_eq!([l.pages(1), l.pages(8192), l.pages(8193)], [40, 40, 60]);
            assert_eq!(beside(&l, format).unwrap(), (32 + 32 + 8) * PAGE);
        }
    }

    /// One session of 1,048,576 tokens, and what a layout for so many changes for shorter ones: how far
    /// the arrays lie apart, and no page.
    #[test]
    fn a_session_of_a_million_tokens_takes_the_planned_pages() {
        use crate::model::mtp::Mtp;
        const LONG: u64 = 1_048_576;
        for (format, pages, of_mtp) in [(&FP8, 5480, 548), (&FP4B, 3200, 320)] {
            let long = layout(&config(), LONG, format).unwrap();
            assert_eq!(long.pages(LONG), pages, "{format}");
            let mtp = Mtp::pages(&config(), &[LONG], format).unwrap();
            assert_eq!(mtp, of_mtp, "{format}");
            let short = layout(&config(), 262_144, format).unwrap();
            for tokens in [1, 2_048, 2_049, 100_000, 262_144] {
                assert_eq!(long.pages(tokens), short.pages(tokens), "{format} {tokens}");
            }
            let far = [&short, &long].map(|l| beside(l, format).unwrap());
            assert_eq!(far[1], 4 * far[0], "{format}");
        }
    }

    /// A layer keeps 640 bytes of a token in 4 bits, of which 64 are scales and 64 compressed keys,
    /// and 1,096 in FP8.
    #[test]
    fn a_token_takes_the_planned_bytes() {
        for (format, bytes) in [(&BF16, 2112), (&FP8, 1096), (&FP4, 640), (&FP4B, 640)] {
            let l = layout(&config(), 262_144, format).unwrap();
            let of = |i: usize| l.array(i).unit_bytes * 4 / l.array(i).unit_tokens;
            let four: u64 = (0..arrays(format)).map(of).sum();
            assert_eq!(four, 4 * bytes, "{format}");
        }
    }

    /// At most 46,592 MiB of the card may be in use, and all but the KV took 38,292 MiB with two
    /// sessions, so about 38,420 with four.
    #[test]
    fn fp8_holds_the_planned_loads() {
        let l = layout(&config(), 262_144, &FP8).unwrap();
        let pages = |load: &[u64]| load.iter().map(|&n| l.pages(n)).sum::<usize>();
        let loads = [&[255_000, 255_000, 220_000][..], &[180_000; 4]].map(pages);
        assert_eq!(loads, [3860, 3800]);
        assert!(loads.iter().all(|pages| 38_420 + pages * 2 < 46_592));
        let l = layout(&config(), 262_144, &BF16).unwrap();
        assert_eq!(
            [255_000, 255_000, 220_000].map(|n| l.pages(n)),
            [2580, 2580, 2230]
        );
    }

    #[test]
    fn layers_that_are_not_alike_are_refused() {
        let array = |unit_bytes| KvArray {
            unit_tokens: 1,
            unit_bytes,
        };
        let alike = [512, 512, 64, 8, 512, 512, 64, 8].map(array);
        let of = |arrays: &[KvArray]| KvLayout::new(arrays.to_vec(), 100_000, PAGE).unwrap();
        assert!(beside(&of(&alike), &FP8).is_ok());
        assert!(beside(&of(&alike[..7]), &FP8).is_err());
        let mut other = alike;
        other[5] = array(1024);
        assert!(beside(&of(&other), &FP8).is_err());
    }
}
