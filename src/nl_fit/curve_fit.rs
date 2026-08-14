#[cfg(any(feature = "ceres-source", feature = "ceres-system"))]
use crate::nl_fit::ceres::CeresCurveFit;
use crate::nl_fit::data::Data;
#[cfg(feature = "gsl")]
use crate::nl_fit::lmsder::LmsderCurveFit;
use crate::nl_fit::mcmc::McmcCurveFit;
use crate::nl_fit::nuts::NutsCurveFit;
use crate::nl_fit::prior::ln_prior::LnPriorEvaluator;

use enum_dispatch::enum_dispatch;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;
use std::rc::Rc;
use tinyvec::ArrayVec;

#[derive(Clone, Debug)]
pub struct CurveFitResult<T, const MAX_NPARAMS: usize> {
    pub x: [T; MAX_NPARAMS],
    pub reduced_chi2: T,
    pub success: bool,
}

#[enum_dispatch]
pub trait CurveFitTrait: Clone + Debug + Serialize + DeserializeOwned {
    /// `x0` and `bounds` have `MAX_NPARAMS` capacity, but their `.len()` gives the actual
    /// (possibly smaller) number of meaningful parameters, used e.g. for degrees-of-freedom
    /// counting. Implementations should still do the underlying math on the full
    /// `[f64; MAX_NPARAMS]` array (via `.as_inner()`), not just the meaningful prefix.
    fn curve_fit<F, DF, LP, const MAX_NPARAMS: usize>(
        &self,
        ts: Rc<Data<f64>>,
        x0: &ArrayVec<[f64; MAX_NPARAMS]>,
        bounds: (&ArrayVec<[f64; MAX_NPARAMS]>, &ArrayVec<[f64; MAX_NPARAMS]>),
        model: F,
        derivatives: DF,
        ln_prior: LP,
    ) -> CurveFitResult<f64, MAX_NPARAMS>
    where
        F: 'static + Clone + Fn(f64, &[f64; MAX_NPARAMS]) -> f64,
        DF: 'static + Clone + Fn(f64, &[f64; MAX_NPARAMS], &mut [f64; MAX_NPARAMS]),
        LP: LnPriorEvaluator<MAX_NPARAMS>;
}

/// Optimization algorithm for non-linear least squares
#[enum_dispatch(CurveFitTrait)]
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CurveFitAlgorithm {
    #[cfg(any(feature = "ceres-source", feature = "ceres-system"))]
    Ceres(CeresCurveFit),
    #[cfg(feature = "gsl")]
    Lmsder(LmsderCurveFit),
    Mcmc(McmcCurveFit),
    Nuts(NutsCurveFit),
}
