//! Rectangular Jonker-Volgenant (Crouse 2016) linear sum assignment solver with reusable scratch.

#[derive(Default, Clone, Debug)]
pub struct LsapScratch {
    mat: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    path: Vec<isize>,
    row4col: Vec<isize>,
    col4row: Vec<isize>,
    remaining: Vec<usize>,
    sr: Vec<bool>,
    sc: Vec<bool>,
    shortest_path_costs: Vec<f64>,
    pairs: Vec<(usize, usize)>,
}

impl LsapScratch {
    pub fn solve_flat(
        &mut self,
        cost_flat: &[f64],
        nr: usize,
        nc: usize,
        max_cost: Option<f64>,
    ) -> &[(usize, usize)] {
        self.pairs.clear();
        if nr == 0 || nc == 0 {
            return &self.pairs;
        }
        debug_assert_eq!(cost_flat.len(), nr * nc);

        // Transpose if nr > nc so rows <= cols, matching SciPy's rectangular JV formulation.
        let transposed = nr > nc;
        let (rows, cols) = if transposed { (nc, nr) } else { (nr, nc) };

        self.mat.clear();
        self.mat.resize(rows * cols, 0.0);
        if transposed {
            for r in 0..rows {
                let row_dst = r * cols;
                for c in 0..cols {
                    self.mat[row_dst + c] = cost_flat[c * nc + r];
                }
            }
        } else {
            self.mat.copy_from_slice(cost_flat);
        }

        self.u.clear();
        self.u.resize(rows, 0.0);
        self.v.clear();
        self.v.resize(cols, 0.0);
        self.path.clear();
        self.path.resize(cols, 0);
        self.row4col.clear();
        self.row4col.resize(cols, -1);
        self.col4row.clear();
        self.col4row.resize(rows, -1);

        self.sr.resize(rows, false);
        self.sc.resize(cols, false);
        self.shortest_path_costs.resize(cols, f64::INFINITY);

        for cur_row in 0..rows {
            let mut min_val = 0.0_f64;
            self.remaining.clear();
            self.remaining.extend((0..cols).rev());
            self.sr.fill(false);
            self.sc.fill(false);
            self.shortest_path_costs.fill(f64::INFINITY);

            let mut i_row = cur_row as isize;
            let mut sink: isize = -1;

            while sink == -1 {
                let r = i_row as usize;
                self.sr[r] = true;

                let mut index_of_lowest: Option<usize> = None;
                let mut lowest = f64::INFINITY;
                let mat_row = &self.mat[r * cols..(r + 1) * cols];
                let u_r = self.u[r];

                for (idx, &j) in self.remaining.iter().enumerate() {
                    let reduced = min_val + mat_row[j] - u_r - self.v[j];
                    if reduced < self.shortest_path_costs[j] {
                        self.shortest_path_costs[j] = reduced;
                        self.path[j] = i_row;
                    }
                    let spc = self.shortest_path_costs[j];
                    if spc < lowest || (spc == lowest && self.row4col[j] == -1) {
                        lowest = spc;
                        index_of_lowest = Some(idx);
                    }
                }

                min_val = lowest;
                let rem_idx = match index_of_lowest {
                    Some(idx) if min_val.is_finite() => idx,
                    _ => break,
                };
                let j = self.remaining.swap_remove(rem_idx);
                self.sc[j] = true;

                if self.row4col[j] == -1 {
                    sink = j as isize;
                } else {
                    i_row = self.row4col[j];
                }
            }

            if sink == -1 {
                continue;
            }

            // Update dual potentials
            self.u[cur_row] += min_val;
            for i in 0..rows {
                if self.sr[i] && i != cur_row {
                    let c = self.col4row[i] as usize;
                    self.u[i] += min_val - self.shortest_path_costs[c];
                }
            }
            for j in 0..cols {
                if self.sc[j] {
                    self.v[j] -= min_val - self.shortest_path_costs[j];
                }
            }

            // Augment along shortest path
            let mut j = sink as usize;
            loop {
                let i = self.path[j] as usize;
                self.row4col[j] = i as isize;
                let prev_col = self.col4row[i];
                self.col4row[i] = j as isize;
                if i == cur_row {
                    break;
                }
                j = prev_col as usize;
            }
        }

        for (r, &c) in self.col4row.iter().enumerate() {
            if c >= 0 {
                let pair = if transposed {
                    (c as usize, r)
                } else {
                    (r, c as usize)
                };
                if let Some(lim) = max_cost {
                    let val = cost_flat[pair.0 * nc + pair.1];
                    if !val.is_finite() || val > lim {
                        continue;
                    }
                }
                self.pairs.push(pair);
            }
        }
        self.pairs.sort_by_key(|&(r, _)| r);
        &self.pairs
    }
}

pub fn linear_sum_assignment(cost: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let nr = cost.len();
    if nr == 0 {
        return Vec::new();
    }
    let nc = cost[0].len();
    if nc == 0 {
        return Vec::new();
    }
    let mut flat = Vec::with_capacity(nr * nc);
    for row in cost {
        flat.extend_from_slice(row);
    }
    let mut scratch = LsapScratch::default();
    scratch.solve_flat(&flat, nr, nc, None).to_vec()
}

pub fn linear_match(cost: &[Vec<f64>], max_cost: f64) -> Vec<(usize, usize)> {
    let nr = cost.len();
    if nr == 0 {
        return Vec::new();
    }
    let nc = cost[0].len();
    if nc == 0 {
        return Vec::new();
    }
    let mut flat = Vec::with_capacity(nr * nc);
    for row in cost {
        flat.extend_from_slice(row);
    }
    let mut scratch = LsapScratch::default();
    scratch.solve_flat(&flat, nr, nc, Some(max_cost)).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rectangular_lsap() {
        let cost = vec![
            vec![4.0, 1.0, 3.0],
            vec![2.0, 0.0, 5.0],
            vec![3.0, 2.0, 2.0],
            vec![8.0, 9.0, 1.0],
        ];
        let pairs = linear_sum_assignment(&cost);
        assert_eq!(pairs.len(), 3);
        let total: f64 = pairs.iter().map(|&(r, c)| cost[r][c]).sum();
        assert!((total - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_lsap_scratch_reuse_parity() {
        let mut scratch = LsapScratch::default();
        let a = vec![4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0, 8.0, 9.0, 1.0];
        let p1 = scratch.solve_flat(&a, 4, 3, Some(3.0)).to_vec();
        assert_eq!(p1, vec![(0, 1), (1, 0), (3, 2)]);
        let b = vec![0.1, 0.9, 0.8, 0.2];
        let p2 = scratch.solve_flat(&b, 2, 2, None).to_vec();
        assert_eq!(p2, vec![(0, 0), (1, 1)]);
    }
}
