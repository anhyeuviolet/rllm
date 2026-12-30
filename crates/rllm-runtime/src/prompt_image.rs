//! An image inside a prompt, as the engine takes it. The server makes these from `rllm-image` and
//! the image encoder; the engine only reads them.

use std::{ops::Range, sync::Arc};

/// The width of one image vector: the hidden size of the text model, which the encoder writes.
pub const IMAGE_VECTOR_WIDTH: usize = 2048;

/// One image of a prompt: where its tokens are, their grid and their vectors. Its tokens are the
/// `rows * cols` tokens `<|image_pad|>` from `start` on, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptImage {
    /// The index in the prompt of the first token of the image.
    pub start: usize,
    /// Rows of tokens (the height of the grid in tokens).
    pub rows: u32,
    /// Columns of tokens (the width of the grid in tokens).
    pub cols: u32,
    /// What `rllm_image::image_id` gives: SHA-256 of the pixels after the resize and of the grid.
    /// Never what the client says of the image.
    pub id: [u8; 32],
    /// `rows * cols` rows of [`IMAGE_VECTOR_WIDTH`] values, BF16, as the encoder gives them.
    pub vectors: Arc<[u16]>,
}

impl PromptImage {
    pub fn tokens(&self) -> usize {
        self.rows as usize * self.cols as usize
    }

    /// The index after its last token.
    pub fn end(&self) -> usize {
        self.start + self.tokens()
    }

    /// The vector of the token at `index` of the prompt, if the token is of this image.
    pub fn row(&self, index: usize) -> Option<&[u16]> {
        let at = index
            .checked_sub(self.start)
            .filter(|&at| at < self.tokens())?;
        Some(&self.vectors[at * IMAGE_VECTOR_WIDTH..(at + 1) * IMAGE_VECTOR_WIDTH])
    }
}

/// The position (T, H, W) of the token at `index` of a session whose prompt has `images`, which
/// [`check_images`] took. The one place that says it: the RoPE tables of the prompt, of the decode
/// steps and of the verify pass all come from here.
///
/// As `get_rope_index` of the reference: text goes on one by one on all three axes. An image
/// starts at the position `p` that the text before it reached, and its token in row `r` and
/// column `c` is at `(p, p + r, p + c)`. The text after it goes on from `p + max(rows, cols)`.
/// So without images the three numbers are the index, and they never exceed it. Indices past the
/// prompt are those of the answer, after the last image.
pub fn position(images: &[PromptImage], index: usize) -> [usize; 3] {
    // How far the positions of the text lag behind the index, after the images so far.
    let mut lag = 0;
    for image in images {
        if index < image.start {
            break;
        }
        let (first, at) = (image.start - lag, index - image.start);
        if at < image.tokens() {
            let cols = image.cols as usize;
            return [first, first + at / cols, first + at % cols];
        }
        lag += image.tokens() - (image.rows.max(image.cols) as usize);
    }
    let at = index - lag;
    [at; 3]
}

/// [`position`] of the `n` tokens from `from` on.
pub fn positions(images: &[PromptImage], from: usize, n: usize) -> Vec<[usize; 3]> {
    (from..from + n).map(|i| position(images, i)).collect()
}

/// The images that the tokens `[from, from + n)` of a prompt touch: each with the token of its
/// first row there, counted from `from`, and the rows of it (in tokens of the image) inside. In
/// order; an image that lies across `from` or `from + n` gives only the part inside.
fn spans(
    images: &[PromptImage],
    from: usize,
    n: usize,
) -> impl Iterator<Item = (&PromptImage, usize, Range<usize>)> {
    let end = from + n;
    images
        .iter()
        .filter(move |image| image.start < end && image.end() > from)
        .map(move |image| {
            let (lo, hi) = (image.start.max(from), image.end().min(end));
            (image, lo - from, lo - image.start..hi - image.start)
        })
}

/// The pieces of image vectors that the tokens `[from, from + n)` of a prompt take: the token
/// of the piece's first row, counted from `from`, and its rows. In order; an image that lies
/// across `from` or `from + n` gives only the part inside.
pub fn image_rows(images: &[PromptImage], from: usize, n: usize) -> Vec<(usize, &[u16])> {
    const W: usize = IMAGE_VECTOR_WIDTH;
    spans(images, from, n)
        .map(|(image, at, rows)| (at, &image.vectors[rows.start * W..rows.end * W]))
        .collect()
}

/// Rows `rows` (in tokens) of the vectors of one image, which the token `at` of a chunk and those
/// after it take. It holds the vectors where the prompt keeps them, in host RAM, not a copy.
#[derive(Debug, Clone)]
pub struct ImagePiece {
    pub at: usize,
    vectors: Arc<[u16]>,
    rows: Range<usize>,
}

impl ImagePiece {
    pub fn rows(&self) -> &[u16] {
        const W: usize = IMAGE_VECTOR_WIDTH;
        &self.vectors[self.rows.start * W..self.rows.end * W]
    }

    /// The same rows of the same vectors, by address: comparing the values would read megabytes.
    fn same(&self, other: &Self) -> bool {
        self.at == other.at && self.rows == other.rows && Arc::ptr_eq(&self.vectors, &other.vectors)
    }
}

/// What the order of a chunk of a prompt with images carries to the band on the second card: the
/// positions (T, H, W) of its tokens and its part of the vectors. The vectors stay in host RAM, so
/// a band that dies midway leaves the main card all it needs to read on.
#[derive(Debug, Clone)]
pub struct ChunkImages {
    /// The index of the first token of the chunk.
    pub from: usize,
    /// [`position`] of each of its tokens.
    pub positions: Vec<[usize; 3]>,
    pub pieces: Vec<ImagePiece>,
}

impl ChunkImages {
    /// What the chunk `[from, from + n)` of a prompt with `images` carries. None without images:
    /// the chunks of a prompt of text take nothing more than before, not even their positions,
    /// which are the indices. Every chunk of a prompt with images has it, also one of text before
    /// the first image, whose positions are the indices too: one rule, and the guard at the main
    /// card ([`front_read_them`]) sees any image that came after its order.
    pub fn of(images: &[PromptImage], from: usize, n: usize) -> Option<Self> {
        if images.is_empty() {
            return None;
        }
        let piece = |(image, at, rows): (&PromptImage, usize, Range<usize>)| ImagePiece {
            at,
            vectors: image.vectors.clone(),
            rows,
        };
        Some(Self {
            from,
            positions: positions(images, from, n),
            pieces: spans(images, from, n).map(piece).collect(),
        })
    }

    /// Its pieces as [`image_rows`] gives them.
    pub fn rows(&self) -> Vec<(usize, &[u16])> {
        self.pieces.iter().map(|p| (p.at, p.rows())).collect()
    }

    /// The same chunk, positions and pieces.
    pub fn same(&self, other: &Self) -> bool {
        self.from == other.from
            && self.positions == other.positions
            && self.pieces.len() == other.pieces.len()
            && self
                .pieces
                .iter()
                .zip(&other.pieces)
                .all(|(a, b)| a.same(b))
    }
}

/// Whether the chunk `[from, from + n)` of a session with `images` may take the rows that a front
/// read with what its order `carried`: only if that is what the chunk carries now,
/// [`ChunkImages::of`] the same images. A band that read the chunk without them has no image
/// vectors and positions of one axis, so even a chunk of text after an image would have rows of the
/// wrong positions.
pub fn front_read_them(
    images: &[PromptImage],
    carried: Option<&ChunkImages>,
    from: usize,
    n: usize,
) -> Result<(), String> {
    let now = ChunkImages::of(images, from, n);
    match (carried, &now) {
        (None, None) => Ok(()),
        (Some(carried), Some(now)) if carried.same(now) => Ok(()),
        (carried, _) => Err(format!(
            "a chunk of a prompt with {} image(s) came from a front that read it with {}",
            images.len(),
            match carried {
                None => "none",
                Some(_) => "others",
            }
        )),
    }
}

/// Says what is wrong with the images of a prompt of `prompt` tokens: an empty grid, vectors of
/// another size, an image past the end, images out of order or over each other.
pub fn check_images(images: &[PromptImage], prompt: usize) -> Result<(), String> {
    let mut after = 0;
    for (nth, image) in images.iter().enumerate() {
        if image.tokens() == 0 {
            return Err(format!("image {nth} has an empty grid"));
        }
        if image.vectors.len() != image.tokens() * IMAGE_VECTOR_WIDTH {
            return Err(format!(
                "image {nth} has {} values for {} tokens",
                image.vectors.len(),
                image.tokens()
            ));
        }
        if image.start < after {
            return Err(format!(
                "image {nth} starts at {} before {after}",
                image.start
            ));
        }
        if image.end() > prompt {
            return Err(format!(
                "image {nth} ends at {} past the prompt of {prompt}",
                image.end()
            ));
        }
        after = image.end();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(start: usize, rows: u32, cols: u32) -> PromptImage {
        let tokens = rows as usize * cols as usize;
        let vectors: Vec<u16> = (0..tokens * IMAGE_VECTOR_WIDTH)
            .map(|i| (i / IMAGE_VECTOR_WIDTH) as u16)
            .collect();
        PromptImage {
            start,
            rows,
            cols,
            id: [0; 32],
            vectors: vectors.into(),
        }
    }

    #[test]
    fn a_row_is_of_the_token_of_the_image_only() {
        let image = image(5, 2, 3);
        assert_eq!((image.tokens(), image.end()), (6, 11));
        assert!(image.row(4).is_none() && image.row(11).is_none());
        assert!(image.row(5).unwrap().iter().all(|&v| v == 0));
        assert!(image.row(10).unwrap().iter().all(|&v| v == 5));
    }

    /// Not only a chunk that holds image tokens, but any chunk of a session with images is refused
    /// from a front that read it without them, also one of text before or after the image. A front
    /// whose order carried them may give it.
    #[test]
    fn no_chunk_of_a_session_with_images_comes_from_a_front() {
        assert!(front_read_them(&[], None, 0, 2048).is_ok());
        let images = [image(3000, 4, 4)];
        // Chunks of 2,048 tokens: the first holds no image token, the second does, the third
        // comes after the image.
        for from in [0, 2048, 4096] {
            let touched = !image_rows(&images, from, 2048).is_empty();
            assert_eq!(touched, from == 2048, "{from}");
            let refused = front_read_them(&images, None, from, 2048).unwrap_err();
            assert!(
                refused.contains("1 image(s) came from a front"),
                "{refused}"
            );
            // What the order carried, of these images and of this chunk.
            let carried = ChunkImages::of(&images, from, 2048).unwrap();
            assert!(front_read_them(&images, Some(&carried), from, 2048).is_ok());
            // Rows of other vectors, in the chunk that holds the image; and another chunk. Of a
            // chunk without image tokens, another image of the same place and grid gives the same
            // positions and no rows: the same rows, which may go.
            let other = ChunkImages::of(&[image(3000, 4, 4)], from, 2048).unwrap();
            let elsewhere = ChunkImages::of(&images, from + 1, 2048).unwrap();
            assert_eq!(carried.same(&other), !touched, "{from}");
            assert!(!carried.same(&elsewhere));
            let wrong = [Some(&elsewhere), touched.then_some(&other)];
            for wrong in wrong.into_iter().flatten() {
                let refused = front_read_them(&images, Some(wrong), from, 2048).unwrap_err();
                assert!(
                    refused.contains("1 image(s) came from a front"),
                    "{refused}"
                );
            }
            // And a prompt of text never takes rows read with images.
            assert!(front_read_them(&[], Some(&carried), from, 2048).is_err());
        }
    }

    #[test]
    fn images_are_in_order_apart_and_inside_the_prompt() {
        assert!(check_images(&[], 0).is_ok());
        assert!(check_images(&[image(0, 2, 2), image(4, 1, 1)], 5).is_ok());
        assert!(check_images(&[image(0, 2, 2), image(3, 1, 1)], 9).is_err());
        assert!(check_images(&[image(4, 1, 1), image(0, 2, 2)], 9).is_err());
        assert!(check_images(&[image(2, 2, 2)], 5).is_err());
        assert!(check_images(&[image(0, 0, 2)], 5).is_err());
        let mut short = image(0, 1, 1);
        short.vectors = vec![0u16; 7].into();
        assert!(check_images(&[short], 5).is_err());
    }

    #[test]
    fn without_images_the_position_is_the_index() {
        for i in (0..300_000)
            .step_by(7)
            .chain([262_143, 1 << 20, (1 << 20) + 5])
        {
            assert_eq!(position(&[], i), [i; 3]);
        }
        assert_eq!(
            positions(&[], 2046, 4),
            [[2046; 3], [2047; 3], [2048; 3], [2049; 3]]
        );
    }

    #[test]
    fn an_image_stands_still_in_time_and_the_text_after_it_lags() {
        // 2 rows of 3 at 5: positions 5.. of the grid, then the text goes on from 5 + 3.
        let one = [image(5, 2, 3)];
        let at = |i| position(&one, i);
        assert_eq!(at(4), [4; 3]);
        assert_eq!(
            (5..11).map(at).collect::<Vec<_>>(),
            [
                [5, 5, 5],
                [5, 5, 6],
                [5, 5, 7],
                [5, 6, 5],
                [5, 6, 6],
                [5, 6, 7]
            ]
        );
        assert_eq!((at(11), at(12), at(100)), ([8; 3], [9; 3], [97; 3]));
        // A tall one lags by its tokens less its rows.
        let tall = [image(0, 4, 1)];
        assert_eq!(position(&tall, 3), [0, 3, 0]);
        assert_eq!(position(&tall, 4), [4; 3]);
        // A second image starts where the text before it reached; the lags add up.
        let two = [image(2, 2, 2), image(7, 3, 2)];
        assert_eq!(position(&two, 5), [2, 3, 3]);
        assert_eq!(position(&two, 6), [4; 3]);
        assert_eq!(position(&two, 7), [5, 5, 5]);
        assert_eq!(position(&two, 12), [5, 7, 6]);
        assert_eq!(position(&two, 13), [8; 3]);
        assert_eq!(position(&two, 13 + 1000), [1008; 3]);
        // Never beyond the index.
        for i in 0..40 {
            assert!(position(&two, i).iter().all(|&p| p <= i));
        }
    }

    /// The rows that `image_rows` gives, laid out as the tokens `[from, from + n)` take them, and
    /// `None` for those of text.
    fn laid_out(images: &[PromptImage], from: usize, n: usize) -> Vec<Option<Vec<u16>>> {
        let mut out = vec![None; n];
        for (at, rows) in image_rows(images, from, n) {
            for (k, row) in rows.chunks(IMAGE_VECTOR_WIDTH).enumerate() {
                assert!(out[at + k].is_none(), "token {} twice", from + at + k);
                out[at + k] = Some(row.to_vec());
            }
        }
        out
    }

    #[test]
    fn the_rows_of_a_chunk_are_those_of_its_image_tokens() {
        // Two images, the second across the end of a chunk of 2,048, as `over_a_chunk` and `two`.
        let mut first = image(10, 8, 8);
        first.vectors = (0..64 * IMAGE_VECTOR_WIDTH)
            .map(|i| 1000 + (i / IMAGE_VECTOR_WIDTH) as u16)
            .collect::<Vec<_>>()
            .into();
        let images = [first, image(1900, 16, 22)];
        assert!(check_images(&images, 2300).is_ok());
        let want = |i: usize| -> Option<Vec<u16>> {
            let image = images.iter().find(|image| image.row(i).is_some())?;
            image.row(i).map(<[u16]>::to_vec)
        };
        for (from, n) in [
            (0, 2048),
            (2048, 252),
            (0, 5),
            (12, 1),
            (1899, 2),
            (2047, 2),
            (2251, 49),
        ] {
            let got = laid_out(&images, from, n);
            for (k, row) in got.iter().enumerate() {
                assert_eq!(*row, want(from + k), "token {}", from + k);
            }
        }
        // Read in two chunks, every image token has its row once, and in order.
        let whole: Vec<_> = [laid_out(&images, 0, 2048), laid_out(&images, 2048, 252)].concat();
        assert_eq!(whole.iter().flatten().count(), 64 + 352);
        assert_eq!(whole[1900 + 351].as_deref(), images[1].row(2251));
        assert_eq!(whole[2048].as_deref().map(|r| r[0]), Some(148));
        assert!(image_rows(&images, 74, 1826).is_empty());
    }

    /// What the order of a chunk carries to a band is what the main card reads of it: the positions
    /// of the session and the rows of `image_rows`, the vectors themselves and not a copy. A prompt
    /// of text carries nothing.
    #[test]
    fn the_order_of_a_chunk_carries_its_positions_and_its_rows() {
        for (from, n) in [(0, 2048), (2048, 2048)] {
            assert!(ChunkImages::of(&[], from, n).is_none());
        }
        // As `over_a_chunk` and `two`: the second image lies across 2,048.
        let images = [image(10, 8, 8), image(1900, 16, 22)];
        let cases = [
            (0, 2048),
            (2048, 252),
            (0, 5),
            (12, 1),
            (1899, 2),
            (2047, 2),
            (2251, 49),
            (74, 1826),
            (1900, 352),
        ];
        for (from, n) in cases {
            let carried = ChunkImages::of(&images, from, n).expect("images");
            assert_eq!(carried.from, from);
            assert_eq!(carried.positions, positions(&images, from, n), "{from}");
            assert_eq!(carried.rows(), image_rows(&images, from, n), "{from}");
            for piece in &carried.pieces {
                let of = images
                    .iter()
                    .find(|i| Arc::ptr_eq(&i.vectors, &piece.vectors));
                assert!(of.is_some(), "a copy of the vectors");
            }
            assert!(carried.same(&ChunkImages::of(&images, from, n).unwrap()));
        }
        // A chunk that only an image fills, and the text after an image, whose positions lag.
        let only = ChunkImages::of(&images, 1900, 352).unwrap();
        assert_eq!((only.pieces.len(), only.pieces[0].at), (1, 0));
        assert_eq!(only.pieces[0].rows().len(), 352 * IMAGE_VECTOR_WIDTH);
        let after = ChunkImages::of(&images, 2252, 10).unwrap();
        assert!(after.pieces.is_empty());
        assert_eq!(after.positions[0], [2252 - (64 - 8) - (352 - 22); 3]);
        // Other images of the same grid, the same rows elsewhere, other positions: not the same.
        let other = [image(10, 8, 8), image(1900, 16, 22)];
        let (a, b) = (
            &ChunkImages::of(&images, 0, 2048).unwrap(),
            &ChunkImages::of(&other, 0, 2048).unwrap(),
        );
        assert!(!a.same(b));
        assert!(!a.same(&ChunkImages::of(&images, 1, 2048).unwrap()));
        assert!(!a.same(&ChunkImages::of(&images[..1], 0, 2048).unwrap()));
    }

    /// `name` from the environment, or `default` below the vision kit, as the tests of the encoder.
    fn kit(name: &str, default: &str) -> std::path::PathBuf {
        std::env::var_os(name).map_or_else(
            || {
                let kit = std::env::var_os("RLLM_VISION_KIT").expect("set RLLM_VISION_KIT");
                std::path::PathBuf::from(kit).join(default)
            },
            Into::into,
        )
    }

    /// The positions and the BF16 cos and sin of the six cases that `vision.py` saved from
    /// `get_rope_index` and the rotary embedding of the reference, with three tokens of an answer
    /// after each prompt. The file is not in git.
    #[test]
    #[ignore = "needs positions.safetensors of the vision kit (RLLM_VISION_POSITIONS)"]
    fn positions_and_tables_are_those_of_the_reference() {
        use rllm_checkpoint::safetensors::SavedTensors;
        let path = kit("RLLM_VISION_POSITIONS", "ref/cpu/positions.safetensors");
        let mut saved = SavedTensors::open(&path).unwrap();
        let cases = ["no_image", "middle", "first", "wide", "over_a_chunk", "two"];
        let (mut values, mut off) = (0, 0);
        for case in cases {
            let (_, ids) = saved.read_i64(&format!("{case}.ids")).unwrap();
            let images: Vec<PromptImage> = match case {
                "no_image" => Vec::new(),
                _ => {
                    let (_, grids) = saved.read_i64(&format!("{case}.grids")).unwrap();
                    let (_, starts) = saved.read_i64(&format!("{case}.starts")).unwrap();
                    // Grids of patches, of which 2 x 2 make a token.
                    let grid = grids.chunks(3).zip(&starts);
                    let image = |(g, &start): (&[i64], &i64)| {
                        assert_eq!(g[0], 1);
                        let (rows, cols) = (g[1] as u32 / 2, g[2] as u32 / 2);
                        let mut image = image(start as usize, rows, cols);
                        image.id[0] = start as u8;
                        image
                    };
                    grid.map(image).collect()
                }
            };
            let total = ids.len();
            check_images(&images, total).unwrap();
            for image in &images {
                assert!(
                    ids[image.start..image.end()]
                        .iter()
                        .all(|&id| id == 248_056)
                );
            }
            let (shape, want) = saved.read_i64(&format!("{case}.positions")).unwrap();
            assert_eq!(shape, [3, total as u64 + 3], "{case}");
            let n = total + 3;
            let got = positions(&images, 0, n);
            for (i, at) in got.iter().enumerate() {
                let reference = [want[i], want[n + i], want[2 * n + i]].map(|p| p as usize);
                assert_eq!(*at, reference, "{case}, token {i}");
            }
            let (_, delta) = saved.read_i64(&format!("{case}.delta")).unwrap();
            assert_eq!(got[total][0] as i64 - total as i64, delta[0], "{case}");
            let (cos, sin) = crate::attention::rotary_at(&got, 1e7);
            for (part, mine) in [("cos", cos), ("sin", sin)] {
                let (shape, theirs) = saved.read_bf16(&format!("{case}.{part}")).unwrap();
                assert_eq!(shape, [n as u64, 64]);
                let wrong = mine.iter().zip(&theirs).filter(|(a, b)| a != b).count();
                println!("{case} {part}: {wrong} of {} values differ", mine.len());
                values += mine.len();
                off += wrong;
            }
        }
        println!("POSITIONS_REFERENCE {off} of {values} BF16 values differ");
        assert_eq!(off, 0);
    }
}
