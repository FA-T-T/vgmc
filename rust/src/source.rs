//! Covariance access shared by preparation, growth and scoring kernels.

use rayon::prelude::*;

use crate::dense::tri;
use crate::state::StateCov;

pub const UNAVAILABLE: &str = "Requested covariance entries are unavailable";

pub trait CovSource: Sync {
    fn n_terms(&self) -> usize;
    /// Physical covariance entry; may be NaN for unavailable pairs.
    fn entry(&self, i: usize, j: usize) -> f64;
    /// Packed lower triangle of a physical principal block.
    fn block(&self, group: &[usize]) -> Result<Vec<f64>, String>;
    /// Whether single entries are cheap enough for incremental growth.
    fn cheap_entries(&self) -> bool {
        true
    }
}

pub struct DenseSource<'a> {
    pub m: &'a [f64],
    pub n: usize,
}

impl CovSource for DenseSource<'_> {
    fn n_terms(&self) -> usize {
        self.n
    }

    #[inline(always)]
    fn entry(&self, i: usize, j: usize) -> f64 {
        self.m[i * self.n + j]
    }

    fn block(&self, group: &[usize]) -> Result<Vec<f64>, String> {
        let k = group.len();
        let mut out = vec![0.0; tri(k)];
        for (a, &i) in group.iter().enumerate() {
            let row = &self.m[i * self.n..(i + 1) * self.n];
            let base = tri(a);
            for (b, &j) in group[..=a].iter().enumerate() {
                let v = row[j];
                if !v.is_finite() {
                    return Err(UNAVAILABLE.into());
                }
                out[base + b] = v;
            }
        }
        Ok(out)
    }
}

pub struct StateSource<'a> {
    pub state: &'a StateCov,
    pub parallel: bool,
}

impl CovSource for StateSource<'_> {
    fn n_terms(&self) -> usize {
        self.state.n_terms()
    }

    fn entry(&self, i: usize, j: usize) -> f64 {
        self.state.entry(i, j)
    }

    fn block(&self, group: &[usize]) -> Result<Vec<f64>, String> {
        Ok(self.state.block_packed(group, self.parallel))
    }

    fn cheap_entries(&self) -> bool {
        false
    }
}

/// Gather packed physical blocks for a library, in parallel when requested.
pub fn gather_blocks(
    source: &dyn CovSource,
    groups: &[&[usize]],
    parallel: bool,
) -> Result<Vec<Vec<f64>>, String> {
    if parallel {
        groups.par_iter().map(|g| source.block(g)).collect()
    } else {
        groups.iter().map(|g| source.block(g)).collect()
    }
}
