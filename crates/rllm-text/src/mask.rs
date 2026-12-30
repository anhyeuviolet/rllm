//! A set of token IDs: those that the next draw of a request may give.

#[derive(Clone, PartialEq, Eq)]
pub struct TokenMask {
    /// Bit `id % 64` of word `id / 64`. The bits after the last token are 0.
    words: Vec<u64>,
    tokens: usize,
}

impl std::fmt::Debug for TokenMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokenMask({} of {})", self.count(), self.tokens)
    }
}

impl TokenMask {
    /// No token of a vocabulary of `tokens`.
    pub fn none(tokens: usize) -> Self {
        Self {
            words: vec![0; tokens.div_ceil(64)],
            tokens,
        }
    }

    /// The tokens before `first`, and none of the others.
    pub fn before(first: usize, tokens: usize) -> Self {
        let mut mask = Self::none(tokens);
        let first = first.min(tokens);
        mask.words[..first / 64].fill(u64::MAX);
        if !first.is_multiple_of(64) {
            mask.words[first / 64] = (1 << (first % 64)) - 1;
        }
        mask
    }

    /// The size of the vocabulary.
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn words(&self) -> &[u64] {
        &self.words
    }
    /// An ID outside the vocabulary is left out.
    pub fn allow(&mut self, id: u32) {
        if (id as usize) < self.tokens {
            self.words[id as usize / 64] |= 1 << (id % 64);
        }
    }
    pub fn forbid(&mut self, id: u32) {
        if (id as usize) < self.tokens {
            self.words[id as usize / 64] &= !(1 << (id % 64));
        }
    }
    pub fn allows(&self, id: u32) -> bool {
        let word = self.words.get(id as usize / 64);
        word.is_some_and(|word| word >> (id % 64) & 1 == 1)
    }
    /// Adds the tokens of `other`, a mask of the same vocabulary.
    pub fn add(&mut self, other: &Self) {
        debug_assert_eq!(self.tokens, other.tokens);
        for (word, more) in self.words.iter_mut().zip(&other.words) {
            *word |= more;
        }
    }
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&word| word == 0)
    }
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(at, &word)| {
            let mut word = word;
            std::iter::from_fn(move || {
                let bit = (word != 0).then(|| word.trailing_zeros())?;
                word &= word - 1;
                Some(at as u32 * 64 + bit)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mask_holds_the_tokens_it_was_given() {
        let mut mask = TokenMask::none(130);
        assert!(mask.is_empty());
        for id in [0, 63, 64, 129, 130, 500] {
            mask.allow(id);
        }
        assert_eq!(mask.ids().collect::<Vec<_>>(), [0, 63, 64, 129]);
        assert!(mask.allows(129) && !mask.allows(130) && !mask.allows(500));
        mask.forbid(63);
        assert_eq!(mask.count(), 3);
        for (first, wanted) in [(0, 0), (64, 64), (70, 70), (130, 130), (200, 130)] {
            let mask = TokenMask::before(first, 130);
            assert_eq!(mask.count(), wanted);
            assert!((0..130).all(|id| mask.allows(id) == ((id as usize) < first)));
        }
        let mut both = TokenMask::before(2, 130);
        both.add(&mask);
        assert_eq!(both.ids().collect::<Vec<_>>(), [0, 1, 64, 129]);
    }
}
