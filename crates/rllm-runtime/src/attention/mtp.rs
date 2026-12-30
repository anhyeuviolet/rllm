//! Sparse attention for the rows of the MTP layer.
use super::*;

/// What the rows of an MTP step attend to.
pub(crate) enum Sees<'a> {
    /// Each row sees itself and what is before it, as in a decode step. Its picks go here, and
    /// its key goes into the index.
    Own(&'a mut CudaSlice<i32>),
    /// The row sees what an earlier row saw, whose place in a step and whose picks these are: not
    /// itself, nor what came after the earlier row. The index stays as it is.
    Earlier(&'a Step<'a>, CudaView<'a, i32>),
}

/// The rows of a step that a draft goes on from: the last one of every session that drafts.
pub(crate) struct Last<'a> {
    pub x: &'a Buf,
    /// At the positions of these rows.
    pub step: &'a Step<'a>,
    /// Their places among all rows of the step. Without, they are all there are.
    pub places: Option<CudaView<'a, u32>>,
}

/// Queries of a few rows, normalized and rotated, and their gates among the projections.
struct Queries {
    qg: Scratch<u16>,
    rq: Scratch<u16>,
}

impl AttentionOps {
    /// `qsa_rows` for the MTP layer, whose state is that of layer 0 in the step.
    pub(crate) fn mtp_rows(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        step: &Step<'_>,
        sees: Sees<'_>,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<Scratch<u16>> {
        let n = step.rows;
        let picks = match &sees {
            Sees::Own(picks) => picks.len(),
            Sees::Earlier(seen, picks) if seen.rows == n => picks.len(),
            Sees::Earlier(..) => 0,
        };
        if x.len() != n * H || picks < n * (self.budget + 3) {
            return Err(invalid("MTP step shape mismatch"));
        }
        let (input, state) = (step.input(), step.state(0));
        let mut qg = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        let mut key = workspace::uninit::<u16>(&self.stream, n * 512)?;
        let mut value = workspace::uninit::<u16>(&self.stream, n * 512)?;
        // Without a selection the prepared index queries are never read, so zeros do.
        let mut index = workspace::zeros::<u16>(&self.stream, n * 640)?;
        aux.fork(&self.stream)?;
        aux.bf.matmul_rows(x, &w.k, key.write(), n, 512, H)?;
        aux.bf.matmul_rows(x, &w.v, value.write(), n, 512, H)?;
        if let Sees::Own(_) = &sees {
            aux.bf.matmul_rows(x, &w.index, index.write(), n, 640, H)?;
            launch!(
                aux.stream,
                &self.qsa_index_rows,
                n,
                1,
                128,
                &index,
                &*w.ikn,
                &input,
                &state,
                &self.eps
            );
        }
        self.gemm.matmul_rows(x, &w.q, qg.write(), n, 8192, H)?;
        aux.join(&self.stream)?;
        let mut rq = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        let mut riq = workspace::uninit::<u16>(&self.stream, n * 512)?;
        // Queries are rotated, and keys and values written, at the rows' own positions.
        launch!(
            self.stream,
            &self.qsa_prep_rows,
            n,
            22,
            64,
            &qg,
            &key,
            &value,
            &index,
            &*w.qn,
            &*w.kn,
            &*w.iqn,
            &input,
            &state,
            &mut rq,
            &mut riq,
            &self.eps
        );
        let queries = Queries { qg, rq };
        // From here on a position only says how many tokens a row sees.
        match sees {
            Sees::Own(picks) => {
                self.pick_rows(&riq, step, picks)?;
                self.attend_rows(&queries, w, step, &picks.slice(..))
            }
            Sees::Earlier(seen, picks) => self.attend_rows(&queries, w, seen, &picks),
        }
    }

    /// The picks of rows with the index queries `riq`, each by its own position.
    fn pick_rows(
        &self,
        riq: &CudaSlice<u16>,
        step: &Step<'_>,
        picks: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let (n, stride) = (step.rows, step.regime.stride);
        if stride == 0 {
            let (input, budget) = (step.input(), self.budget as i32);
            launch!(
                self.stream,
                &self.select_short_rows,
                n,
                1,
                256,
                picks,
                &input,
                &budget
            );
            return Ok(());
        }
        let mut scores = workspace::uninit::<f32>(&self.stream, n * stride)?;
        self.score_rows(riq, scores.write(), step, &step.state(0))?;
        let mut best = workspace::uninit::<i32>(&self.stream, n * best_len(stride))?;
        self.select_rows(&scores, best.write(), picks, step)
    }

    /// What rows with these queries and picks take from the keys and values. The positions in
    /// `seen` are those that the picks were made at.
    fn attend_rows(
        &mut self,
        queries: &Queries,
        w: &QsaWeights,
        seen: &Step<'_>,
        picks: &CudaView<'_, i32>,
    ) -> Result<Scratch<u16>> {
        let (n, budget, Queries { qg, rq }) = (seen.rows, self.budget as i32, queries);
        let (input, state, regime) = (seen.input(), seen.state(0), seen.regime);
        let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        if regime.small {
            launch!(
                self.stream,
                &self.sparse_attention_rows,
                n,
                16,
                256,
                rq,
                &input,
                &state,
                qg,
                picks,
                &mut core,
                &budget
            );
        }
        if regime.split {
            let mut part_m = workspace::uninit::<f32>(&self.stream, n * 2 * 16 * 8)?;
            let mut part_l = workspace::uninit::<f32>(&self.stream, n * 2 * 16 * 8)?;
            let mut part_acc = workspace::uninit::<f32>(&self.stream, n * 2 * 16 * 8 * 256)?;
            launch!(
                self.stream,
                &self.sparse_attention_split_rows,
                16,
                2 * n,
                256,
                rq,
                &input,
                &state,
                picks,
                &mut part_m,
                &mut part_l,
                &mut part_acc,
                &budget
            );
            launch!(
                self.stream,
                &self.sparse_attention_reduce_rows,
                16,
                n,
                256,
                qg,
                &input,
                &part_m,
                &part_l,
                &part_acc,
                &mut core
            );
        }
        let mut out = workspace::uninit::<u16>(&self.stream, n * H)?;
        self.gemm
            .matmul_rows(&core, &w.o, out.write(), n, H, 4096)?;
        Ok(out)
    }

    /// The first step of a draft. The layer has no other after it, so a row that nothing goes on
    /// from is read when its key, its value and its share of the index are written: only the rows
    /// `last` attend, each to what `mtp_rows` gives it. Their picks go to `picks`.
    pub(crate) fn mtp_first(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        step: &Step<'_>,
        last: Option<(Last<'_>, &mut CudaSlice<i32>)>,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<Option<Scratch<u16>>> {
        let n = step.rows;
        let fits = last.as_ref().is_none_or(|(last, picks)| {
            let of = last.step.rows;
            last.x.len() == of * H && of <= n && picks.len() >= of * (self.budget + 3)
        });
        if x.len() != n * H || !fits {
            return Err(invalid("MTP step shape mismatch"));
        }
        let (input, state) = (step.input(), step.state(0));
        let mut key = workspace::uninit::<u16>(&self.stream, n * 512)?;
        let mut value = workspace::uninit::<u16>(&self.stream, n * 512)?;
        let mut index = workspace::uninit::<u16>(&self.stream, n * 640)?;
        let mut riq = workspace::uninit::<u16>(&self.stream, n * 512)?;
        // The kernel also makes queries, here of nothing and for nobody.
        let none = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        let mut nobody = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        aux.fork(&self.stream)?;
        aux.bf.matmul_rows(x, &w.k, key.write(), n, 512, H)?;
        aux.bf.matmul_rows(x, &w.v, value.write(), n, 512, H)?;
        aux.bf.matmul_rows(x, &w.index, index.write(), n, 640, H)?;
        launch!(
            aux.stream,
            &self.qsa_index_rows,
            n,
            1,
            128,
            &index,
            &*w.ikn,
            &input,
            &state,
            &self.eps
        );
        launch!(
            aux.stream,
            &self.qsa_prep_rows,
            n,
            22,
            64,
            &none,
            &key,
            &value,
            &index,
            &*w.qn,
            &*w.kn,
            &*w.iqn,
            &input,
            &state,
            &mut nobody,
            &mut riq,
            &self.eps
        );
        let Some((last, picks)) = last else {
            aux.join(&self.stream)?;
            return Ok(None);
        };
        let queries = self.query_rows(last.x, w, last.step)?;
        aux.join(&self.stream)?;
        if let Some(places) = last.places {
            let of = last.step.rows;
            riq = self.text.embedding_device_ids(&riq, places, of, 512)?;
        }
        self.pick_rows(&riq, last.step, picks)?;
        self.attend_rows(&queries, w, last.step, &picks.slice(..))
            .map(Some)
    }

    /// A later step of a draft, whose rows see what the rows of the first one with these picks saw.
    /// `step` has the rotations of the drafted positions and the positions of those rows. No row
    /// ever sees a drafted position, so there is no key, value or index to write.
    pub(crate) fn mtp_later(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        step: &Step<'_>,
        picks: &CudaSlice<i32>,
    ) -> Result<Scratch<u16>> {
        if x.len() != step.rows * H || picks.len() < step.rows * (self.budget + 3) {
            return Err(invalid("MTP step shape mismatch"));
        }
        let queries = self.query_rows(x, w, step)?;
        self.attend_rows(&queries, w, step, &picks.slice(..))
    }

    /// The queries of rows, rotated as `step` says, and nothing else of them.
    fn query_rows(&mut self, x: &Buf, w: &QsaWeights, step: &Step<'_>) -> Result<Queries> {
        let n = step.rows;
        let (input, state) = (step.input(), step.state(0));
        let mut qg = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        let mut rq = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        self.gemm.matmul_rows(x, &w.q, qg.write(), n, 8192, H)?;
        // Blocks 0 to 15 make a query each. Those of keys, values and the index come after them,
        // and with them all that would read or write the last buffer.
        let mut none = workspace::uninit::<u16>(&self.stream, 1)?;
        launch!(
            self.stream,
            &self.qsa_prep_rows,
            n,
            16,
            64,
            &qg,
            &qg,
            &qg,
            &qg,
            &*w.qn,
            &*w.kn,
            &*w.iqn,
            &input,
            &state,
            &mut rq,
            &mut none,
            &self.eps
        );
        Ok(Queries { qg, rq })
    }

    /// The keys, values and index of a piece of a prompt, bit for bit those of
    /// `qsa_with_rope_views`, without attending.
    pub(crate) fn mtp_chunk(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        cache: &mut QsaCache,
        rope: &RopeViews<'_>,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<()> {
        self.qsa_chunk(x, w, cache, rope, Some(aux), false)
            .map(|_| ())
    }
}
