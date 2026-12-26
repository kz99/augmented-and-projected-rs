//! Reusable scalar and 16-way encoders. No folding schedule is required.
//!
//! For an `n × k` generator matrix `G`, [`Code::encode`] maps `m` to `G m`.
//! [`Code::encode_interleaved`] applies the same map to each column of
//! a `k × 16` matrix. Entry `(i, j)` is at flat index `16 * i + j`.
//! The encoded matrix has `n` rows, each containing one symbol from every column.
//!
//! Use [`Code::new`] for a single plan or [`CodeSetup::prepare`] to compare
//! different worker settings on the same public map.
mod kernel;
mod spec;
mod weights;

use crate::Execution;
pub use crate::{E, OptimizationConfig, TowerLevel, Workers};
pub use kernel::FAMILY;
pub(crate) use kernel::Kernel;
pub use spec::{CodeConfig, CodeSpec};
pub use weights::{CodeSetup, SetupPhase, WeightSource};

/// Width of the native row-major batch.
pub const LANES: usize = 16;

/// A prepared code. Its plan owns or retains every table it needs.
///
/// # Shape requirements
///
/// Methods panic on a wrong message length. Scalar messages have `k` entries
/// and interleaved messages have `16 * k`. For selected positions, supply
/// strictly increasing indices in `0..n` and one weight per index when required.
pub struct Code {
    pub(crate) kernel: Kernel<true>,
    pub(crate) options: OptimizationConfig,
}

impl CodeSetup {
    /// Reuse a fixed public map across independent plans and worker settings.
    pub fn prepare(&self, options: OptimizationConfig) -> Code {
        self.prepare_with(options, &mut |_, _| {})
    }
    pub(crate) fn prepare_with(
        &self,
        options: OptimizationConfig,
        done: &mut impl FnMut(SetupPhase, usize),
    ) -> Code {
        options.validate();
        let _scope = Execution::enter(&options, options.workers);
        Code {
            kernel: self.kernel(&options, done),
            options,
        }
    }
    pub(crate) fn kernel<const P: bool>(
        &self,
        options: &OptimizationConfig,
        done: &mut impl FnMut(SetupPhase, usize),
    ) -> Kernel<P> {
        Kernel::new(self.spec, self.weights.clone(), options, done)
    }
}

impl Code {
    /// Combine [`CodeSetup::new`] and [`CodeSetup::prepare`] in one call.
    /// Keep the returned encoder to reuse its weights and FFT plan across messages.
    pub fn new(
        spec: CodeSpec,
        source: WeightSource<'_>,
        options: OptimizationConfig,
    ) -> std::io::Result<Self> {
        Ok(CodeSetup::new(spec, source)?.prepare(options))
    }
    /// Dimensions and family of the prepared encoder.
    pub fn spec(&self) -> CodeSpec {
        self.kernel.spec
    }
    pub(crate) fn enter(&self) -> Execution {
        Execution::enter(&self.options, self.options.workers)
    }
    /// Encode k symbols into n canonical field elements, in logical order.
    pub fn encode(&self, message: &[E]) -> Vec<E> {
        let _scope = self.enter();
        self.kernel.encode_one(message)
    }
    /// Read selected positions in strictly increasing order.
    pub fn evaluate(&self, message: &[E], indices: &[usize]) -> Vec<E> {
        let _scope = self.enter();
        self.kernel.evaluate(message, indices)
    }
    /// Return the weighted sum of the selected generator rows as a length-`k` vector.
    /// Its dot product with `message` equals the dot product of `weights` with
    /// [`Self::evaluate`] at the same indices.
    pub fn transpose(&self, indices: &[usize], weights: &[E]) -> Vec<E> {
        let _scope = self.enter();
        self.kernel.transpose(indices, weights)
    }
    /// Evaluate the encoding of `terminal ⊗ eq(point)` at the selected positions.
    /// Each terminal entry scales a block of multilinear equality weights.
    /// For a one-coordinate point `[r]`, each entry `a` expands to `[a*(1-r), a*r]`.
    /// The last coordinate selects the low bit. The expanded length must be `k`.
    pub fn evaluate_lifted(&self, terminal: &[E], point: &[E], indices: &[usize]) -> Vec<E> {
        let _scope = self.enter();
        self.kernel.check_indices(indices);
        self.kernel.check_lift(terminal, point);
        self.kernel.lifted(terminal, point, indices)
    }
    /// Take the dot product of [`Self::evaluate_lifted`] with `weights`.
    /// This lets the verifier request one field element for the entire batch.
    pub fn evaluate_lifted_sum(
        &self,
        terminal: &[E],
        point: &[E],
        indices: &[usize],
        weights: &[E],
    ) -> E {
        let _scope = self.enter();
        self.kernel
            .evaluate_lifted(terminal, point, indices, weights)
    }
    /// Overwrite `buffer` with the native encoding of `k` rows of 16 symbols.
    /// Use [`EncodedRows::row`] for logical positions. The view borrows the code
    /// and buffer, so finish reading it before reusing the buffer. Skips hashing.
    pub fn encode_interleaved_into<'a>(
        &'a self,
        message: &[E],
        buffer: &'a mut Vec<E>,
    ) -> EncodedRows<'a> {
        let _scope = self.enter();
        self.kernel.encode_rows(message, buffer, None);
        EncodedRows {
            code: self,
            values: buffer,
        }
    }
    /// Return a flat n by 16 matrix in canonical, logical row order.
    pub fn encode_interleaved(&self, message: &[E]) -> Vec<E> {
        let mut buffer = Vec::new();
        let rows = self.encode_interleaved_into(message, &mut buffer);
        #[cfg(backend = "projected")]
        {
            (0..self.spec().n).flat_map(|i| rows.row(i)).collect()
        }
        #[cfg(not(backend = "projected"))]
        {
            let _ = rows;
            buffer
        }
    }
}

/// A borrowed view over the optimized layout of an interleaved codeword.
pub struct EncodedRows<'a> {
    code: &'a Code,
    values: &'a [E],
}
impl EncodedRows<'_> {
    /// Physical order and basis are implementation details, useful for direct comparisons.
    pub fn native_values(&self) -> &[E] {
        self.values
    }
    /// Read all 16 symbols at logical position `index`, decoding PRS storage as needed.
    /// Panics if `index` is outside `0..n`.
    pub fn row(&self, index: usize) -> [E; LANES] {
        assert!(index < self.code.spec().n);
        let start = self.code.kernel.position(index) * LANES;
        let values = &self.values[start..start + LANES];
        #[cfg(backend = "projected")]
        {
            use p3_field::PrimeCharacteristicRing;
            let mut decoded = [E::ZERO; LANES];
            self.code.kernel.decode_into(values, &mut decoded);
            decoded
        }
        #[cfg(not(backend = "projected"))]
        {
            values.try_into().unwrap()
        }
    }
}
