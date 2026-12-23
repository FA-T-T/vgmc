//! Bit-packed Pauli words and qubit-wise commuting (QWC) grouping kernels.
//!
//! Each word is stored as two bit masks per 64-qubit chunk: `x` marks X/Y
//! factors and `z` marks Y/Z factors. Two words are QWC iff on every qubit
//! where both act nontrivially they act identically, i.e.
//! `((x_a ^ x_b) | (z_a ^ z_b)) & supp_a & supp_b == 0`.
//!
//! A QWC group is fully described by its accumulated product basis, so a
//! term is compatible with every member iff it is compatible with that basis.
//! This turns first-fit grouping from `O(n * sum |G|)` word comparisons into
//! `O(n * #groups)` mask operations, and replaces the dense `n x n`
//! compatibility matrix by `O(n)` memory.

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct PauliTable {
    pub n_terms: usize,
    pub n_qubits: usize,
    /// Number of 64-bit chunks per mask.
    pub w: usize,
    pub x: Vec<u64>,
    pub z: Vec<u64>,
}

/// Accumulated (possibly partial) product basis of a QWC group.
#[derive(Clone, Debug)]
pub struct Basis {
    pub x: Vec<u64>,
    pub z: Vec<u64>,
}

impl Basis {
    pub fn empty(w: usize) -> Self {
        Basis {
            x: vec![0; w],
            z: vec![0; w],
        }
    }
}

impl PauliTable {
    pub fn new(words: &[String]) -> Result<Self, String> {
        let n_terms = words.len();
        let n_qubits = words.first().map(|w| w.len()).unwrap_or(0);
        let w = n_qubits.div_ceil(64).max(1);
        let mut x = vec![0u64; n_terms * w];
        let mut z = vec![0u64; n_terms * w];
        for (t, word) in words.iter().enumerate() {
            if word.len() != n_qubits {
                return Err("Pauli words must have equal width".into());
            }
            for (q, ch) in word.bytes().enumerate() {
                let (bx, bz) = match ch {
                    b'I' => (false, false),
                    b'X' => (true, false),
                    b'Y' => (true, true),
                    b'Z' => (false, true),
                    _ => return Err("Pauli words use only I, X, Y and Z".into()),
                };
                let (chunk, bit) = (q / 64, q % 64);
                if bx {
                    x[t * w + chunk] |= 1u64 << bit;
                }
                if bz {
                    z[t * w + chunk] |= 1u64 << bit;
                }
            }
        }
        Ok(PauliTable {
            n_terms,
            n_qubits,
            w,
            x,
            z,
        })
    }

    #[inline(always)]
    pub fn xs(&self, t: usize) -> &[u64] {
        &self.x[t * self.w..(t + 1) * self.w]
    }

    #[inline(always)]
    pub fn zs(&self, t: usize) -> &[u64] {
        &self.z[t * self.w..(t + 1) * self.w]
    }

    /// Pairwise qubit-wise commutation.
    #[inline(always)]
    pub fn compatible(&self, a: usize, b: usize) -> bool {
        let w = self.w;
        let (xa, za) = (&self.x[a * w..a * w + w], &self.z[a * w..a * w + w]);
        let (xb, zb) = (&self.x[b * w..b * w + w], &self.z[b * w..b * w + w]);
        for c in 0..w {
            let conflict = ((xa[c] ^ xb[c]) | (za[c] ^ zb[c])) & (xa[c] | za[c]) & (xb[c] | zb[c]);
            if conflict != 0 {
                return false;
            }
        }
        true
    }

    /// Compatibility of a term with an accumulated (partial) basis.
    #[inline(always)]
    pub fn compatible_basis(&self, t: usize, basis: &Basis) -> bool {
        let (xt, zt) = (self.xs(t), self.zs(t));
        for c in 0..self.w {
            let conflict = ((xt[c] ^ basis.x[c]) | (zt[c] ^ basis.z[c]))
                & (xt[c] | zt[c])
                & (basis.x[c] | basis.z[c]);
            if conflict != 0 {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    pub fn absorb(&self, t: usize, basis: &mut Basis) {
        let (xt, zt) = (self.xs(t), self.zs(t));
        for c in 0..self.w {
            basis.x[c] |= xt[c];
            basis.z[c] |= zt[c];
        }
    }

    /// Accumulated basis of a group, or `None` when the group is not QWC.
    pub fn group_basis(&self, group: &[usize]) -> Option<Basis> {
        let mut basis = Basis::empty(self.w);
        for &t in group {
            if !self.compatible_basis(t, &basis) {
                return None;
            }
            self.absorb(t, &mut basis);
        }
        Some(basis)
    }

    fn qubit_mask(&self, chunk: usize) -> u64 {
        let remaining = self.n_qubits.saturating_sub(64 * chunk);
        if remaining >= 64 {
            u64::MAX
        } else {
            (1u64 << remaining) - 1
        }
    }

    /// Fill unused qubits of a partial basis with a fixed axis.
    pub fn complete(&self, basis: &Basis, axis: u8) -> Basis {
        let mut out = basis.clone();
        for c in 0..self.w {
            let unused = !(basis.x[c] | basis.z[c]) & self.qubit_mask(c);
            match axis {
                b'X' => out.x[c] |= unused,
                b'Y' => {
                    out.x[c] |= unused;
                    out.z[c] |= unused;
                }
                _ => out.z[c] |= unused,
            }
        }
        out
    }

    pub fn basis_string(&self, basis: &Basis) -> String {
        (0..self.n_qubits)
            .map(|q| {
                let (c, b) = (q / 64, q % 64);
                match ((basis.x[c] >> b) & 1, (basis.z[c] >> b) & 1) {
                    (0, 0) => 'I',
                    (1, 0) => 'X',
                    (1, 1) => 'Y',
                    _ => 'Z',
                }
            })
            .collect()
    }

    pub fn parse_basis(&self, basis: &str) -> Result<Basis, String> {
        if basis.len() != self.n_qubits {
            return Err("Visibility requires a complete product basis".into());
        }
        let mut out = Basis::empty(self.w);
        for (q, ch) in basis.bytes().enumerate() {
            let (c, b) = (q / 64, q % 64);
            match ch {
                b'X' => out.x[c] |= 1 << b,
                b'Y' => {
                    out.x[c] |= 1 << b;
                    out.z[c] |= 1 << b;
                }
                b'Z' => out.z[c] |= 1 << b,
                _ => return Err("Visibility requires a complete product basis".into()),
            }
        }
        Ok(out)
    }

    /// Terms measurable in a complete product basis, ascending.
    pub fn visible(&self, basis: &Basis) -> Vec<usize> {
        (0..self.n_terms)
            .filter(|&t| self.compatible_basis(t, basis))
            .collect()
    }

    /// Visible support of the completed basis of a QWC group.
    pub fn completed_support(&self, group: &[usize]) -> Option<(Vec<usize>, String)> {
        let basis = self.group_basis(group)?;
        let full = self.complete(&basis, b'Z');
        Some((self.visible(&full), self.basis_string(&full)))
    }

    /// First-fit insertion in decreasing absolute coefficient order.
    pub fn sorted_insertion(&self, coefficients: &[f64]) -> Vec<Vec<usize>> {
        let mut order: Vec<usize> = (0..self.n_terms).collect();
        order.sort_by(|&a, &b| {
            coefficients[b]
                .abs()
                .partial_cmp(&coefficients[a].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        self.first_fit(&order)
    }

    fn first_fit(&self, order: &[usize]) -> Vec<Vec<usize>> {
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut bases: Vec<Basis> = Vec::new();
        for &t in order {
            match bases.iter().position(|b| self.compatible_basis(t, b)) {
                Some(g) => {
                    groups[g].push(t);
                    self.absorb(t, &mut bases[g]);
                }
                None => {
                    let mut basis = Basis::empty(self.w);
                    self.absorb(t, &mut basis);
                    bases.push(basis);
                    groups.push(vec![t]);
                }
            }
        }
        groups
    }

    /// Conflict-graph degrees, computed without materializing the graph.
    pub fn conflict_degrees(&self) -> Vec<usize> {
        (0..self.n_terms)
            .into_par_iter()
            .map(|a| {
                (0..self.n_terms)
                    .filter(|&b| !self.compatible(a, b))
                    .count()
            })
            .collect()
    }

    /// Largest-first coloring of the QWC conflict graph.
    pub fn largest_first(&self) -> Vec<Vec<usize>> {
        let degrees = self.conflict_degrees();
        let mut order: Vec<usize> = (0..self.n_terms).collect();
        order.sort_by(|&a, &b| degrees[b].cmp(&degrees[a]).then(a.cmp(&b)));
        self.first_fit(&order)
    }

    /// Dense boolean compatibility matrix, row-major.
    pub fn compatibility_matrix(&self) -> Vec<bool> {
        let n = self.n_terms;
        let mut out = vec![false; n * n];
        out.par_chunks_mut(n.max(1))
            .enumerate()
            .for_each(|(a, row)| {
                for (b, value) in row.iter_mut().enumerate() {
                    *value = self.compatible(a, b);
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(words: &[&str]) -> PauliTable {
        PauliTable::new(&words.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn compatibility_rules() {
        let t = table(&["XI", "IZ", "XX", "ZZ", "YI"]);
        assert!(t.compatible(0, 1));
        assert!(t.compatible(0, 2));
        assert!(!t.compatible(2, 3));
        assert!(!t.compatible(0, 4));
        assert!(t.compatible(1, 3));
    }

    #[test]
    fn grouping_matches_reference_examples() {
        let t = table(&["XI", "IZ", "ZZ"]);
        assert_eq!(
            t.sorted_insertion(&[1.0, 2.0, 3.0]),
            vec![vec![2, 1], vec![0]]
        );
        let t = table(&["X", "Y", "Z"]);
        assert_eq!(t.largest_first(), vec![vec![0], vec![1], vec![2]]);
        let t = table(&["XI", "IZ", "YY"]);
        let basis = t.parse_basis("XZ").unwrap();
        assert_eq!(t.visible(&basis), vec![0, 1]);
        let b = t.group_basis(&[0, 1]).unwrap();
        assert_eq!(t.basis_string(&t.complete(&b, b'Z')), "XZ");
    }

    #[test]
    fn wide_words_span_chunks() {
        let mut a = "I".repeat(70);
        a.replace_range(65..66, "X");
        let mut b = "I".repeat(70);
        b.replace_range(65..66, "Z");
        let t = PauliTable::new(&[a, b]).unwrap();
        assert_eq!(t.w, 2);
        assert!(!t.compatible(0, 1));
    }
}
