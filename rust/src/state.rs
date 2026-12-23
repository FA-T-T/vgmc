//! Pauli covariance from a frozen pure state without cached Pauli vectors.
//!
//! For a QWC block the state is rotated once into the group's product basis
//! and the outcome distribution `p(b)` is Walsh-Hadamard transformed:
//! `F[s] = sum_b p(b) (-1)^{|b & s|}` is the expectation of the Z-string with
//! support `s`. Every block entry then costs `O(1)`:
//! `Sigma_ij = F[s_i ^ s_j] - F[s_i] F[s_j]`. A block costs
//! `O(q 2^q + k^2)` instead of `O(k^2 2^q)` for Gram products of `k` Pauli
//! actions, and no `O(k 2^q)` vector cache is needed.
//!
//! Non-QWC pairs use the direct product expectation
//! `<psi|P_i P_j|psi>`, evaluated in one pass over the amplitudes.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::dense::tri;

pub struct StateCov {
    pub nq: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    /// X/Y positions (bit flips), MSB convention: qubit q -> bit nq-1-q.
    flip: Vec<u64>,
    /// Y/Z positions (phase parities).
    phase: Vec<u64>,
    ny: Vec<u32>,
    means: Vec<AtomicU64>,
    cache: Mutex<Lru>,
}

struct Lru {
    capacity: usize,
    order: VecDeque<(u64, u64)>,
    map: HashMap<(u64, u64), Arc<Vec<f64>>>,
}

impl Lru {
    fn get(&mut self, key: &(u64, u64)) -> Option<Arc<Vec<f64>>> {
        let value = self.map.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
        Some(value)
    }

    fn put(&mut self, key: (u64, u64), value: Arc<Vec<f64>>) {
        if self.capacity == 0 || self.map.contains_key(&key) {
            return;
        }
        self.map.insert(key, value);
        self.order.push_back(key);
        while self.map.len() > self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }
}

#[inline(always)]
fn parity(v: u64) -> u32 {
    v.count_ones() & 1
}

impl StateCov {
    pub fn new(
        words: &[String],
        re: Vec<f64>,
        im: Vec<f64>,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        let nq = words.first().map(|w| w.len()).unwrap_or(0);
        if nq > 40 || re.len() != (1usize << nq) || im.len() != re.len() {
            return Err("State shape must match the declared wire order".into());
        }
        let mut flip = Vec::with_capacity(words.len());
        let mut phase = Vec::with_capacity(words.len());
        let mut ny = Vec::with_capacity(words.len());
        for word in words {
            let (mut f, mut p, mut y) = (0u64, 0u64, 0u32);
            for (q, ch) in word.bytes().enumerate() {
                let bit = 1u64 << (nq - q - 1);
                match ch {
                    b'X' => f |= bit,
                    b'Y' => {
                        f |= bit;
                        p |= bit;
                        y += 1;
                    }
                    b'Z' => p |= bit,
                    b'I' => {}
                    _ => return Err("Pauli words use only I, X, Y and Z".into()),
                }
            }
            flip.push(f);
            phase.push(p);
            ny.push(y);
        }
        let entry_bytes = (re.len() * 8).max(1);
        let means = (0..words.len())
            .map(|_| AtomicU64::new(f64::NAN.to_bits()))
            .collect();
        Ok(StateCov {
            nq,
            re,
            im,
            flip,
            phase,
            ny,
            means,
            cache: Mutex::new(Lru {
                capacity: cache_bytes / entry_bytes,
                order: VecDeque::new(),
                map: HashMap::new(),
            }),
        })
    }

    pub fn n_terms(&self) -> usize {
        self.flip.len()
    }

    /// Real part of `i^k (R + iI)`.
    #[inline(always)]
    fn rotate_real(k: u32, r: f64, i: f64) -> f64 {
        match k % 4 {
            0 => r,
            1 => -i,
            2 => -r,
            _ => i,
        }
    }

    /// `Re <psi| P_a P_b |psi>` for arbitrary Pauli masks.
    fn product_expectation(&self, fa: u64, pa: u64, ya: u32, fb: u64, pb: u64, yb: u32) -> f64 {
        let f = fa ^ fb;
        let (re, im) = (&self.re, &self.im);
        let (mut sr, mut si) = (0.0f64, 0.0f64);
        for b in 0..re.len() {
            let bp = b ^ f as usize;
            let s = parity(b as u64 & pb) ^ parity((b as u64 ^ fb) & pa);
            // conj(psi[bp]) * psi[b]
            let r = re[bp] * re[b] + im[bp] * im[b];
            let i = re[bp] * im[b] - im[bp] * re[b];
            if s == 0 {
                sr += r;
                si += i;
            } else {
                sr -= r;
                si -= i;
            }
        }
        Self::rotate_real(ya + yb, sr, si)
    }

    pub fn mean(&self, t: usize) -> f64 {
        let cached = f64::from_bits(self.means[t].load(Ordering::Relaxed));
        if !cached.is_nan() {
            return cached;
        }
        let value = self.product_expectation(0, 0, 0, self.flip[t], self.phase[t], self.ny[t]);
        self.means[t].store(value.to_bits(), Ordering::Relaxed);
        value
    }

    /// Physical covariance entry `Re<P_i P_j> - <P_i><P_j>`.
    pub fn entry(&self, i: usize, j: usize) -> f64 {
        let (mi, mj) = (self.mean(i), self.mean(j));
        let e = if i == j {
            1.0
        } else {
            self.product_expectation(
                self.flip[i],
                self.phase[i],
                self.ny[i],
                self.flip[j],
                self.phase[j],
                self.ny[j],
            )
        };
        (e - mi * mj) + 0.0
    }

    fn qwc_basis(&self, group: &[usize]) -> Option<(u64, u64)> {
        // Accumulated basis as (flip, phase) masks with support tracking.
        let (mut bf, mut bp) = (0u64, 0u64);
        for &t in group {
            let (f, p) = (self.flip[t], self.phase[t]);
            let st = f | p;
            let sb = bf | bp;
            if ((f ^ bf) | (p ^ bp)) & st & sb != 0 {
                return None;
            }
            bf |= f;
            bp |= p;
        }
        // Complete unused qubits with Z (no rotation).
        let all = if self.nq == 64 {
            u64::MAX
        } else {
            (1u64 << self.nq) - 1
        };
        bp |= !(bf | bp) & all;
        Some((bf, bp))
    }

    /// Walsh-Hadamard transform of the outcome distribution in a basis.
    fn transform(&self, key: (u64, u64)) -> Arc<Vec<f64>> {
        if let Some(found) = self.cache.lock().unwrap().get(&key) {
            return found;
        }
        let (bf, bp) = key;
        let dim = self.re.len();
        let mut re = self.re.clone();
        let mut im = self.im.clone();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        for q in 0..self.nq {
            let bit = 1usize << (self.nq - q - 1);
            let is_x = (bf as usize) & bit != 0;
            if !is_x {
                continue;
            }
            let is_y = (bp as usize) & bit != 0;
            for b in 0..dim {
                if b & bit != 0 {
                    continue;
                }
                let c = b | bit;
                let (mut r1, mut i1) = (re[c], im[c]);
                if is_y {
                    // diag(1, -i) on the |1> amplitude
                    let t = r1;
                    r1 = i1;
                    i1 = -t;
                }
                let (r0, i0) = (re[b], im[b]);
                re[b] = (r0 + r1) * h;
                im[b] = (i0 + i1) * h;
                re[c] = (r0 - r1) * h;
                im[c] = (i0 - i1) * h;
            }
        }
        let mut p: Vec<f64> = re.iter().zip(&im).map(|(r, i)| r * r + i * i).collect();
        let mut len = 1;
        while len < dim {
            for start in (0..dim).step_by(2 * len) {
                for b in start..start + len {
                    let (u, v) = (p[b], p[b + len]);
                    p[b] = u + v;
                    p[b + len] = u - v;
                }
            }
            len *= 2;
        }
        let value = Arc::new(p);
        self.cache.lock().unwrap().put(key, value.clone());
        value
    }

    /// Packed lower-triangular physical covariance block.
    pub fn block_packed(&self, group: &[usize], parallel: bool) -> Vec<f64> {
        let k = group.len();
        let mut out = vec![0.0; tri(k)];
        if k == 0 {
            return out;
        }
        if let Some(key) = self.qwc_basis(group) {
            let f = self.transform(key);
            let s: Vec<usize> = group
                .iter()
                .map(|&t| (self.flip[t] | self.phase[t]) as usize)
                .collect();
            for a in 0..k {
                for b in 0..=a {
                    out[tri(a) + b] = (f[s[a] ^ s[b]] - f[s[a]] * f[s[b]]) + 0.0;
                }
            }
            return out;
        }
        let pairs: Vec<(usize, usize)> =
            (0..k).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
        let compute = |&(a, b): &(usize, usize)| self.entry(group[a], group[b]);
        let values: Vec<f64> = if parallel && pairs.len() > 4 {
            pairs.par_iter().map(compute).collect()
        } else {
            pairs.iter().map(compute).collect()
        };
        for (value, (a, b)) in values.into_iter().zip(pairs) {
            out[tri(a) + b] = value;
        }
        out
    }
}
