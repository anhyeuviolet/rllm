//! Long rows of the draft benchmark. Keep qsa_rows and its graphs unchanged.
use super::*;

impl AttentionOps {
    /// Each row is one session. The caller keeps the picks for the entire round
    /// and extends the open group before the second and third steps.
    pub(crate) fn draft_rows(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        step: &Step<'_>,
        picks: &mut CudaSlice<i32>,
        first: bool,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<Scratch<u16>> {
        let n = step.rows;
        let (input, state, regime) = (step.input(), step.state(0), step.regime);
        if x.len() != n * H
            || !regime.split
            || regime.small
            || regime.stride == 0
            || picks.len() != n * (self.budget + 3)
        {
            return Err(invalid("expected long draft rows"));
        }
        let budget = self.budget as i32;
        let mut qg = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        let mut key = workspace::uninit::<u16>(&self.stream, n * 512)?;
        let mut value = workspace::uninit::<u16>(&self.stream, n * 512)?;
        let mut index = workspace::uninit::<u16>(&self.stream, n * 640)?;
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
        self.gemm.matmul_rows(x, &w.q, qg.write(), n, 8192, H)?;
        aux.join(&self.stream)?;
        let mut rq = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        let mut riq = workspace::uninit::<u16>(&self.stream, n * 512)?;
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
        if first {
            let mut scores = workspace::uninit::<f32>(&self.stream, n * regime.stride)?;
            self.score_rows(&riq, scores.write(), step, &state)?;
            let mut best = workspace::uninit::<i32>(&self.stream, n * best_len(regime.stride))?;
            self.select_rows(&scores, best.write(), picks, step)?;
        }
        let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        let mut part_m = workspace::uninit::<f32>(&self.stream, n * 256)?;
        let mut part_l = workspace::uninit::<f32>(&self.stream, n * 256)?;
        let mut part_acc = workspace::uninit::<f32>(&self.stream, n * 65536)?;
        launch!(
            self.stream,
            &self.sparse_attention_split_rows,
            16,
            2 * n,
            256,
            &rq,
            &input,
            &state,
            &*picks,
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
            &qg,
            &input,
            &part_m,
            &part_l,
            &part_acc,
            &mut core
        );
        let mut out = workspace::uninit::<u16>(&self.stream, n * H)?;
        self.gemm
            .matmul_rows(&core, &w.o, out.write(), n, H, 4096)?;
        Ok(out)
    }
}
