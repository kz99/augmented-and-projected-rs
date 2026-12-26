//! Replay the prover's switches, defer the inherited linear claims, then
//! check them on the revealed terminal together with the last OOD and query rows.
use super::claims::{BatchedClaim, FoldState};
use super::commitment::{accept_commitment, verify_rows};
use super::sumcheck::sumcheck_accept;
use super::{
    Commitment, E, Execution, Pcs, Proof, Root, Terminal, Transcript, Workers, native, row_mle,
};
use p3_field::PrimeCharacteristicRing;

impl<const P: bool> Pcs<P> {
    /// Check the supplied commitment and evaluation claim against a decoded proof.
    pub fn verify(&self, commitment: &Commitment, point: &[E], value: E, proof: &Proof) -> bool {
        self.verify_with_workers(
            commitment,
            point,
            value,
            proof,
            self.options.verifier_workers,
        )
    }

    /// Run [`Self::verify`] with a worker limit for this call only.
    pub fn verify_with_workers(
        &self,
        commitment: &Commitment,
        point: &[E],
        value: E,
        proof: &Proof,
        workers: Workers,
    ) -> bool {
        let _execution = Execution::enter(&self.options, workers);
        self.verify_inner(commitment, point, value, proof).is_some()
    }

    fn verify_inner(
        &self,
        commitment: &Commitment,
        point: &[E],
        value: E,
        proof: &Proof,
    ) -> Option<()> {
        self.check_statement(point, value, proof)?;
        let first = &self.codes[0];
        let mut transcript = Transcript::new(self.label.as_bytes());
        let ood = accept_commitment(&mut transcript, &first.round, commitment)?;
        let mut state = FoldState::parent(
            &mut transcript,
            &first.round,
            ood,
            point,
            value,
            &proof.parent_values,
        );
        let mut root = &commitment.root;
        let mut deferred = Vec::with_capacity(proof.switches.len());

        for ((current, next), switch) in self.switches().zip(&proof.switches) {
            let next_commitment = &switch.next_commitment;
            let next_ood = accept_commitment(&mut transcript, &next.round, next_commitment)?;
            let indices = transcript.sample_queries(&current.round);
            verify_rows(
                &self.mmcs,
                current.geometry(),
                root,
                &indices,
                &switch.opening,
            )?;
            let batch = state.batch_claims(&mut transcript, current, indices, &switch.opening);
            let (challenge, residual) =
                sumcheck_accept(&mut transcript, &switch.sumcheck.round, batch.sum);
            state = FoldState::after_sumcheck(next_ood, &challenge, residual);
            root = &next_commitment.root;
            deferred.push((batch, challenge));
        }
        let mut terminal = Terminal::new(&proof.terminal);
        self.check_inherited(&mut terminal, &deferred, state.residual()?)?;
        self.check_terminal(
            &mut transcript,
            root,
            &state,
            &mut terminal,
            &proof.terminal_opening,
        )
    }

    fn check_statement(&self, point: &[E], value: E, proof: &Proof) -> Option<()> {
        let first = self.codes[0].geometry();
        let (_, interleave_point) = first.split_point(point)?;
        if proof.parent_values.len() != first.fold_arity
            || proof.switches.len() != self.codes.len() - 1
            || proof.terminal.len() != self.terminal_round().geometry().k
            || self
                .switches()
                .zip(&proof.switches)
                .any(|((_, next), switch)| {
                    switch.sumcheck.round.len() != next.geometry().fold_bits()
                })
        {
            return None;
        }
        let weights = row_mle(interleave_point);
        (native::dot_product(&proof.parent_values, weights.as_slice()) == value).then_some(())
    }

    fn check_inherited(
        &self,
        terminal: &mut Terminal,
        deferred: &[(BatchedClaim, Vec<E>)],
        residual: E,
    ) -> Option<()> {
        // Each switch fixes the lowest remaining variables. The next switch
        // needs a shorter prefix of this same point in MLE coordinate order.
        let folded_point: Vec<_> = deferred
            .iter()
            .rev()
            .flat_map(|(_, p)| p.iter().copied())
            .collect();
        let mut expected = E::ZERO;
        for (stage, (batch, _)) in self.codes.iter().zip(deferred) {
            let fixed = stage.geometry().log_k() - terminal.variables();
            expected = batch.evaluate(stage, terminal, &folded_point[..fixed], expected);
        }
        (expected == residual).then_some(())
    }

    fn check_terminal(
        &self,
        tr: &mut Transcript,
        root: &Root,
        state: &FoldState<'_>,
        terminal: &mut Terminal,
        opening: &crate::RowOpening,
    ) -> Option<()> {
        for (point, row) in state.ood.rows() {
            if terminal.evaluate(point) != native::dot_product(row, &state.fold_coefficients) {
                return None;
            }
        }
        let last = self.terminal_round();
        let indices = tr.terminal_queries(terminal.values, &last.round);
        verify_rows(&self.mmcs, last.geometry(), root, &indices, opening)?;
        let expected = last.code.evaluate_terminal(terminal.values, &indices);
        let decoded = last.code.decode_rows(&opening.values);
        expected
            .into_iter()
            .zip(decoded.chunks_exact(last.geometry().fold_arity))
            .all(|(value, row)| value == native::dot_product(row, &state.fold_coefficients))
            .then_some(())
    }
}
