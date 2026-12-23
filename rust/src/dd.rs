//! Double-double arithmetic built from error-free transformations.
//!
//! A [`DD`] value represents `hi + lo` with `|lo| <= ulp(hi) / 2`, giving
//! roughly 106 significant bits. Residuals of iterative refinement are
//! accumulated in this format so that refinement is platform independent
//! (NumPy `longdouble` is plain binary64 on Apple Silicon and Windows).

use std::ops::{Add, AddAssign, Mul, Neg, Sub};

/// Unevaluated sum of two binary64 values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DD {
    pub hi: f64,
    pub lo: f64,
}

#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[inline(always)]
pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Compensated accumulation `(h, l) += a * b` (Ogita-Rump-Oishi Dot2 step).
///
/// The low word collects the exact product error and the summation error
/// without renormalizing at every step, which keeps the inner loops at about
/// a dozen flops per term while giving twice-working-precision results.
#[inline(always)]
pub fn acc_prod(h: &mut f64, l: &mut f64, a: f64, b: f64) {
    let (p, e) = two_prod(a, b);
    let (s, f) = two_sum(*h, p);
    *h = s;
    *l += f + e;
}

/// Compensated accumulation `(h, l) += (ah + al) * (bh + bl)`.
#[inline(always)]
pub fn acc_prod_dd(h: &mut f64, l: &mut f64, ah: f64, al: f64, bh: f64, bl: f64) {
    let (p, e) = two_prod(ah, bh);
    let e = e + ah.mul_add(bl, al * bh);
    let (s, f) = two_sum(*h, p);
    *h = s;
    *l += f + e;
}

/// Normalize a compensated accumulator into a double-double value.
#[inline(always)]
pub fn finish(h: f64, l: f64) -> DD {
    let (hi, lo) = two_sum(h, l);
    DD { hi, lo }
}

impl DD {
    pub const ZERO: DD = DD { hi: 0.0, lo: 0.0 };

    #[inline(always)]
    pub fn new(hi: f64) -> Self {
        DD { hi, lo: 0.0 }
    }

    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }

    /// Exact product of two binary64 values.
    #[inline(always)]
    pub fn from_prod(a: f64, b: f64) -> Self {
        let (p, e) = two_prod(a, b);
        DD { hi: p, lo: e }
    }

    #[inline(always)]
    pub fn add_f64(self, b: f64) -> Self {
        let (s, e) = two_sum(self.hi, b);
        let (hi, lo) = quick_two_sum(s, e + self.lo);
        DD { hi, lo }
    }

    #[inline(always)]
    pub fn mul_f64(self, b: f64) -> Self {
        let (p, e) = two_prod(self.hi, b);
        let (hi, lo) = quick_two_sum(p, self.lo.mul_add(b, e));
        DD { hi, lo }
    }

    /// Fused accumulation `self + a * b` with binary64 factors.
    #[inline(always)]
    pub fn fma_f64(self, a: f64, b: f64) -> Self {
        let (p, e) = two_prod(a, b);
        let (s, f) = two_sum(self.hi, p);
        let (hi, lo) = quick_two_sum(s, f + (e + self.lo));
        DD { hi, lo }
    }

    #[inline(always)]
    pub fn div_dd(self, b: DD) -> Self {
        let q1 = self.hi / b.hi;
        let r = self - b * q1;
        let q2 = r.hi / b.hi;
        let (hi, lo) = quick_two_sum(q1, q2);
        DD { hi, lo }
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        if self.hi < 0.0 {
            -self
        } else {
            self
        }
    }
}

impl Add for DD {
    type Output = DD;
    #[inline(always)]
    fn add(self, b: DD) -> DD {
        let (s, e) = two_sum(self.hi, b.hi);
        let (t, f) = two_sum(self.lo, b.lo);
        let (s, e) = quick_two_sum(s, e + t);
        let (hi, lo) = quick_two_sum(s, e + f);
        DD { hi, lo }
    }
}

impl AddAssign for DD {
    #[inline(always)]
    fn add_assign(&mut self, b: DD) {
        *self = *self + b;
    }
}

impl Neg for DD {
    type Output = DD;
    #[inline(always)]
    fn neg(self) -> DD {
        DD {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for DD {
    type Output = DD;
    #[inline(always)]
    fn sub(self, b: DD) -> DD {
        self + (-b)
    }
}

impl Mul<f64> for DD {
    type Output = DD;
    #[inline(always)]
    fn mul(self, b: f64) -> DD {
        self.mul_f64(b)
    }
}

impl Mul for DD {
    type Output = DD;
    #[inline(always)]
    fn mul(self, b: DD) -> DD {
        let (p, e) = two_prod(self.hi, b.hi);
        let e = e + (self.hi * b.lo + self.lo * b.hi);
        let (hi, lo) = quick_two_sum(p, e);
        DD { hi, lo }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_cancellation() {
        let a = DD::new(1.0).add_f64(1e-20);
        let b = a.add_f64(-1.0);
        assert!((b.to_f64() - 1e-20).abs() < 1e-35);
        let p = DD::from_prod(1.0 + 2f64.powi(-30), 1.0 - 2f64.powi(-30));
        assert_eq!(p.hi, 1.0);
        assert_eq!(p.lo, -(2f64.powi(-60)));
    }
}
