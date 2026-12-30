//! The tokens of a tokenizer in the order that makes masks cheap: as a tree over their bytes, so
//! that a byte that cannot come ends all the tokens that begin so, and with the plain text set
//! aside, which a string always takes.
use super::dfa::ESCAPES;
use crate::{mask::TokenMask, tokenizer::Tokenizer};

pub(super) const NONE: u32 = u32::MAX;

/// A step of the walk through the tokens, parents before children.
#[derive(Debug, Clone, Copy)]
pub(super) struct Branch {
    pub byte: u8,
    /// Bytes from the start of the token to this one.
    pub depth: u16,
    /// The token that ends here, or [`NONE`].
    pub token: u32,
    /// Where the walk goes on without what is below.
    pub skip: u32,
}

#[derive(Debug, Default)]
pub(super) struct Tree {
    pub branches: Vec<Branch>,
    pub longest: usize,
}

impl Tree {
    /// Of tokens sorted by their bytes, none twice.
    fn new(tokens: &[(&[u8], u32)]) -> Self {
        let mut out = Self::default();
        // The branches on the way to the last token.
        let mut path: Vec<usize> = Vec::new();
        let mut last: &[u8] = &[];
        let end = |out: &mut Self, path: &mut Vec<usize>, keep: usize| {
            for at in path.drain(keep..) {
                out.branches[at].skip = out.branches.len() as u32;
            }
        };
        for &(bytes, id) in tokens {
            let same = last.iter().zip(bytes).take_while(|(a, b)| a == b).count();
            end(&mut out, &mut path, same);
            for (at, &byte) in bytes.iter().enumerate().skip(same) {
                path.push(out.branches.len());
                out.branches.push(Branch {
                    byte,
                    depth: at as u16 + 1,
                    token: if at + 1 == bytes.len() { id } else { NONE },
                    skip: 0,
                });
            }
            out.longest = out.longest.max(bytes.len());
            last = bytes;
        }
        end(&mut out, &mut path, 0);
        out
    }
}

/// Made once for a tokenizer ([`Tokenizer::vocabulary`]).
#[derive(Debug)]
pub struct Vocabulary {
    /// All tokens, the control tokens included.
    pub(super) size: usize,
    /// How many are no control tokens. Those come first.
    pub(super) ordinary: usize,
    /// Every token but the control tokens.
    pub(super) all: Tree,
    /// Where the tokens that begin with a byte are in `all`.
    pub(super) first: Vec<std::ops::Range<u32>>,
    /// The tokens that are not plain: a string may end or change its meaning in them.
    pub(super) rest: Tree,
    /// `plain[n]`: the plain tokens of at most `n` characters. They are whole characters, none of
    /// them a control character, a quote, a backslash or `<`.
    pub(super) plain: Vec<TokenMask>,
    /// The plain tokens that begin with a byte.
    pub(super) plain_first: Vec<Vec<u32>>,
}

impl Vocabulary {
    pub(crate) fn new(tokenizer: &Tokenizer) -> Self {
        let mut tokens: Vec<(&[u8], u32)> = tokenizer.ordinary().zip(0..).collect();
        tokens.sort_unstable();
        let size = tokenizer.vocab_size();
        let plain = |bytes: &[u8]| {
            let text = std::str::from_utf8(bytes).ok()?;
            let special =
                |b: &u8| *b < 0x20 || *b == b'<' || ESCAPES[..2].iter().any(|e| e.1 == *b);
            (!bytes.iter().any(special)).then(|| text.chars().count())
        };
        let mut by_length: Vec<Vec<u32>> = Vec::new();
        let mut plain_first = vec![Vec::new(); 256];
        let mut rest = Vec::new();
        for &(bytes, id) in &tokens {
            match plain(bytes) {
                Some(chars) => {
                    if by_length.len() <= chars {
                        by_length.resize(chars + 1, Vec::new());
                    }
                    by_length[chars].push(id);
                    plain_first[bytes[0] as usize].push(id);
                }
                None => rest.push((bytes, id)),
            }
        }
        let mut upto = TokenMask::none(size);
        let mut plain: Vec<TokenMask> = Vec::with_capacity(by_length.len().max(1));
        for ids in &by_length {
            ids.iter().for_each(|&id| upto.allow(id));
            plain.push(upto.clone());
        }
        if plain.is_empty() {
            plain.push(upto);
        }
        let all = Tree::new(&tokens);
        let mut first = vec![0..0; 256];
        let mut at = 0;
        while at < all.branches.len() {
            let branch = all.branches[at];
            first[branch.byte as usize] = at as u32..branch.skip;
            at = branch.skip as usize;
        }
        Self {
            size,
            ordinary: tokens.len(),
            all,
            first,
            rest: Tree::new(&rest),
            plain,
            plain_first,
        }
    }

    /// All tokens, the control tokens included.
    pub fn size(&self) -> usize {
        self.size
    }
    /// The tokens that are no control tokens: the IDs below this.
    pub fn ordinary(&self) -> usize {
        self.ordinary
    }

    /// The most characters of a plain token: with room for more, a string takes all of them.
    pub(super) fn longest_plain(&self) -> u32 {
        self.plain.len() as u32 - 1
    }

    /// Bytes of host memory, about.
    pub fn bytes(&self) -> usize {
        let trees = self.all.branches.len() + self.rest.branches.len();
        let plain: usize = self.plain_first.iter().map(Vec::len).sum();
        trees * size_of::<Branch>() + self.plain.len() * self.size / 8 + plain * 4
    }
}
