//! The vectors of recent images in RAM, keyed by the image id: an agent sends the same screenshot
//! again every turn, and the kept prefixes may not hold all of it.
use std::{collections::HashMap, sync::Arc};

/// At most `ceiling` bytes of vectors; the image used longest ago goes first. An image larger
/// than the ceiling is never kept.
pub struct VectorCache {
    ceiling: usize,
    bytes: usize,
    /// The vectors and when they were last used.
    kept: HashMap<[u8; 32], (Arc<[u16]>, u64)>,
    clock: u64,
}

impl VectorCache {
    pub fn new(ceiling: usize) -> Self {
        Self {
            ceiling,
            bytes: 0,
            kept: HashMap::new(),
            clock: 0,
        }
    }

    /// Bytes of vectors kept now.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.kept.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }

    pub fn get(&mut self, id: &[u8; 32]) -> Option<Arc<[u16]>> {
        self.clock += 1;
        let (vectors, used) = self.kept.get_mut(id)?;
        *used = self.clock;
        Some(vectors.clone())
    }

    pub fn insert(&mut self, id: [u8; 32], vectors: Arc<[u16]>) {
        let size = std::mem::size_of_val(&*vectors);
        if size > self.ceiling {
            return;
        }
        self.clock += 1;
        if let Some((old, _)) = self.kept.insert(id, (vectors, self.clock)) {
            self.bytes -= std::mem::size_of_val(&*old);
        }
        self.bytes += size;
        while self.bytes > self.ceiling {
            let oldest = self.kept.iter().min_by_key(|(_, (_, used))| *used);
            let Some((&oldest, _)) = oldest else {
                break;
            };
            if let Some((gone, _)) = self.kept.remove(&oldest) {
                self.bytes -= std::mem::size_of_val(&*gone);
            }
        }
    }
}

/// What decoding a file gave: the id of its image, and its grid in tokens after the EXIF turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Known {
    pub id: [u8; 32],
    pub rows: u32,
    pub cols: u32,
}

/// The images of recent files, keyed by [`rllm_image::file_id`]: an agent sends the same file again
/// every turn, and when the vectors of its image are still kept it need not be decoded for them.
/// About 100 bytes a file. The file used longest ago goes first.
pub struct FileIds {
    most: usize,
    known: HashMap<[u8; 32], (Known, u64)>,
    clock: u64,
}

impl FileIds {
    pub fn new(most: usize) -> Self {
        Self {
            most,
            known: HashMap::new(),
            clock: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.known.len()
    }

    pub fn is_empty(&self) -> bool {
        self.known.is_empty()
    }

    pub fn get(&mut self, file: &[u8; 32]) -> Option<Known> {
        self.clock += 1;
        let (known, used) = self.known.get_mut(file)?;
        *used = self.clock;
        Some(*known)
    }

    pub fn insert(&mut self, file: [u8; 32], known: Known) {
        self.clock += 1;
        self.known.insert(file, (known, self.clock));
        while self.known.len() > self.most {
            let oldest = self.known.iter().min_by_key(|(_, (_, used))| *used);
            let Some((&oldest, _)) = oldest else {
                break;
            };
            self.known.remove(&oldest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_used_longest_ago_is_forgotten_first() {
        let known = |n: u8| Known {
            id: [n; 32],
            rows: n.into(),
            cols: 1,
        };
        let mut files = FileIds::new(2);
        files.insert(id(1), known(11));
        files.insert(id(2), known(12));
        assert_eq!(files.get(&id(1)), Some(known(11)));
        files.insert(id(3), known(13));
        assert_eq!(files.len(), 2);
        assert_eq!(files.get(&id(2)), None);
        assert_eq!(files.get(&id(1)), Some(known(11)));
        assert_eq!(files.get(&id(3)), Some(known(13)));
        // The same file again takes no second place.
        files.insert(id(3), known(13));
        assert_eq!(files.len(), 2);
    }

    fn id(n: u8) -> [u8; 32] {
        [n; 32]
    }
    fn vectors(values: usize) -> Arc<[u16]> {
        vec![7u16; values].into()
    }

    #[test]
    fn the_ceiling_holds_and_the_oldest_goes_first() {
        // Room for three images of 100 values.
        let mut cache = VectorCache::new(600);
        for n in 0..3 {
            cache.insert(id(n), vectors(100));
        }
        assert_eq!((cache.len(), cache.bytes()), (3, 600));
        // Image 0 is used again, so image 1 is now the oldest.
        assert!(cache.get(&id(0)).is_some());
        cache.insert(id(3), vectors(100));
        assert_eq!((cache.len(), cache.bytes()), (3, 600));
        assert!(cache.get(&id(1)).is_none());
        for n in [0, 2, 3] {
            assert!(cache.get(&id(n)).is_some(), "{n}");
        }
        // One that takes two places pushes out the two oldest.
        cache.insert(id(4), vectors(200));
        assert_eq!((cache.len(), cache.bytes()), (2, 600));
        assert!(cache.get(&id(0)).is_none() && cache.get(&id(2)).is_none());
        // One larger than the ceiling is not kept, and pushes nothing out.
        cache.insert(id(5), vectors(301));
        assert!(cache.get(&id(5)).is_none());
        assert_eq!((cache.len(), cache.bytes()), (2, 600));
        // The same image again replaces itself.
        cache.insert(id(4), vectors(200));
        assert_eq!((cache.len(), cache.bytes()), (2, 600));
    }

    /// 256 MiB holds four of the largest images (16,384 tokens, 64 MiB each), not five.
    #[test]
    fn the_service_ceiling_holds_four_of_the_largest_images() {
        let largest = super::super::Picture::vector_bytes(16_384);
        assert_eq!(largest, 64 << 20);
        let mut cache = VectorCache::new(super::super::CACHE_BYTES);
        let one: Arc<[u16]> = vec![0u16; largest / 2].into();
        for n in 0..5 {
            cache.insert(id(n), one.clone());
        }
        assert_eq!((cache.len(), cache.bytes()), (4, 256 << 20));
        assert!(cache.get(&id(0)).is_none());
    }
}
