use p3_field::Field;
use p3_multilinear_util::poly::Poly;
pub(crate) fn row_mle<F: Field>(point: &[F]) -> Poly<F> {
    Poly::new_from_point(point, F::ONE)
}
