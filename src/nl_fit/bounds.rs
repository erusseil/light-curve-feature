pub(super) fn within_bounds<T, const MAX_NPARAMS: usize>(
    x: &[T; MAX_NPARAMS],
    lower: &[T; MAX_NPARAMS],
    upper: &[T; MAX_NPARAMS],
) -> bool
where
    T: PartialOrd,
{
    for i in 0..MAX_NPARAMS {
        if x[i] < lower[i] || x[i] > upper[i] {
            return false;
        }
    }
    true
}
