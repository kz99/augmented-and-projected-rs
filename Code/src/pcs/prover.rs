//! Commit to each new message before sampling queries against the previous tree.
use super::claims::FoldState;
use super::commitment::{OodBatch, commit_round};
use super::interleaved::InterleavedMessage;
use super::sumcheck::sumcheck_prove;
use super::{
    Commitment, E, Execution, FoldProof, PrimaryTree, Proof, Prover, SwitchProof, Transcript,
};

/// One opening consumes the state and borrows the prover that made the commitment.
pub struct Committed<'a> {
    prover: &'a Prover,
    transcript: Transcript,
    tree: PrimaryTree,
    parent: InterleavedMessage<'a>,
    ood: OodBatch,
}

impl Prover {
    /// Commit to the multilinear table and return its public commitment and private state.
    /// The state borrows both `self` and the message until [`Committed::open`] consumes it.
    /// Panics if the message length differs from `2^num_variables`.
    pub fn commit<'a>(&'a self, message: &'a [E]) -> (Commitment, Committed<'a>) {
        self.commit_with(message, || {})
    }

    /// The callback runs after encoding and leaf hashing, before tree construction.
    pub fn commit_with<'a>(
        &'a self,
        message: &'a [E],
        encoded: impl FnOnce(),
    ) -> (Commitment, Committed<'a>) {
        let _execution = Execution::enter(&self.options, self.options.workers);
        let first = &self.codes[0];
        let parent = InterleavedMessage::new(message, first.geometry());
        let mut transcript = Transcript::new(self.label.as_bytes());
        let (commitment, tree, ood) = commit_round(&mut transcript, first, &parent, encoded);
        (
            commitment,
            Committed {
                prover: self,
                transcript,
                tree,
                parent,
                ood,
            },
        )
    }

    /// Compatibility entry point. New callers can use state.open(point, value).
    pub fn open(&self, state: Committed<'_>, point: &[E], value: E) -> Proof {
        assert!(
            std::ptr::eq(self, state.prover),
            "commitment belongs to a different prover"
        );
        state.open(point, value)
    }
}

impl Committed<'_> {
    /// Consume this state to prove that the multilinear extension equals `value` at `point`.
    /// Pass the value computed by [`crate::evaluate`]. The verifier checks the claim.
    /// Panics if the point has the wrong number of coordinates.
    pub fn open(self, point: &[E], value: E) -> Proof {
        let Self {
            prover,
            mut transcript,
            mut tree,
            parent,
            ood,
        } = self;
        let _execution = Execution::enter(&prover.options, prover.options.workers);
        let first = &prover.codes[0];
        let (column_point, _) = first
            .geometry()
            .split_point(point)
            .expect("incorrect MLE dimension");
        let parent_values = parent.evaluate(column_point);
        let mut state = FoldState::parent(
            &mut transcript,
            &first.round,
            ood,
            point,
            value,
            &parent_values,
        );
        let mut message = parent.fold(&state.fold_coefficients);

        let mut switches = Vec::with_capacity(prover.codes.len() - 1);
        let mut residual_weights = None;
        for (current, next) in prover.switches() {
            let interleaved = InterleavedMessage::new(&message, next.geometry());
            let (next_commitment, next_tree, next_ood) =
                commit_round(&mut transcript, next, &interleaved, || {});
            let indices = transcript.sample_queries(&current.round);
            let opening = current.open_rows(&prover.mmcs, &tree, &indices);
            tree = next_tree;

            let batch = state.batch_claims(&mut transcript, current, indices, &opening);
            let mut claim_weights = batch.prover_weights(current, residual_weights.as_deref());
            let (round, challenge, residual) = sumcheck_prove(
                &mut transcript,
                next.geometry().fold_bits(),
                &mut message,
                &mut claim_weights,
                batch.sum,
            );
            state = FoldState::after_sumcheck(next_ood, &challenge, residual);
            residual_weights = Some(claim_weights);
            switches.push(SwitchProof {
                next_commitment,
                opening,
                sumcheck: FoldProof { round },
            });
        }

        let last = prover.terminal_round();
        let indices = transcript.terminal_queries(&message, &last.round);
        let terminal_opening = last.open_rows(&prover.mmcs, &tree, &indices);
        Proof {
            parent_values,
            switches,
            terminal: message,
            terminal_opening,
        }
    }
}
