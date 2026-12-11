//! Rectangular Jonker-Volgenant (Crouse 2016) linear sum assignment solver.

pub fn linear_sum_assignment(cost: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let nr = cost.len();
    if nr == 0 {
        return Vec::new();
    }
    let nc = cost[0].len();
    if nc == 0 {
        return Vec::new();
    }

    // Transpose if nr > nc so rows <= cols, matching SciPy's rectangular JV formulation.
    let transposed = nr > nc;
    let (rows, cols) = if transposed { (nc, nr) } else { (nr, nc) };

    let mut mat = vec![vec![0.0_f64; cols]; rows];
    for r in 0..rows {
        for c in 0..cols {
            mat[r][c] = if transposed { cost[c][r] } else { cost[r][c] };
        }
    }

    let mut u = vec![0.0_f64; rows];
    let mut v = vec![0.0_f64; cols];
    let mut path = vec![0_isize; cols];
    let mut row4col = vec![-1_isize; cols];
    let mut col4row = vec![-1_isize; rows];

    for cur_row in 0..rows {
        let mut min_val = 0.0_f64;
        let mut remaining: Vec<usize> = (0..cols).rev().collect();
        let mut sr = vec![false; rows];
        let mut sc = vec![false; cols];
        let mut shortest_path_costs = vec![f64::INFINITY; cols];

        let mut i_row = cur_row as isize;
        let mut sink: isize = -1;

        while sink == -1 {
            let r = i_row as usize;
            sr[r] = true;

            let mut index_of_lowest: Option<usize> = None;
            let mut lowest = f64::INFINITY;

            for idx in 0..remaining.len() {
                let j = remaining[idx];
                let reduced = min_val + mat[r][j] - u[r] - v[j];
                if reduced < shortest_path_costs[j] {
                    shortest_path_costs[j] = reduced;
                    path[j] = i_row;
                }
                if shortest_path_costs[j] < lowest
                    || (shortest_path_costs[j] == lowest && row4col[j] == -1)
                {
                    lowest = shortest_path_costs[j];
                    index_of_lowest = Some(idx);
                }
            }

            min_val = lowest;
            let rem_idx = match index_of_lowest {
                Some(idx) => idx,
                None => break,
            };
            let j = remaining.swap_remove(rem_idx);
            sc[j] = true;

            if row4col[j] == -1 {
                sink = j as isize;
            } else {
                i_row = row4col[j];
            }
        }

        if sink == -1 {
            continue;
        }

        // Update dual potentials
        u[cur_row] += min_val;
        for (i, &visited) in sr.iter().enumerate() {
            if visited && i != cur_row {
                let c = col4row[i] as usize;
                u[i] += min_val - shortest_path_costs[c];
            }
        }
        for (j, &visited) in sc.iter().enumerate() {
            if visited {
                v[j] -= min_val - shortest_path_costs[j];
            }
        }

        // Augment along shortest path
        let mut j = sink as usize;
        loop {
            let i = path[j] as usize;
            row4col[j] = i as isize;
            let prev_col = col4row[i];
            col4row[i] = j as isize;
            if i == cur_row {
                break;
            }
            j = prev_col as usize;
        }
    }

    let mut pairs = Vec::with_capacity(rows);
    for (r, &c) in col4row.iter().enumerate() {
        if c >= 0 {
            if transposed {
                pairs.push((c as usize, r));
            } else {
                pairs.push((r, c as usize));
            }
        }
    }
    pairs.sort_by_key(|&(r, _)| r);
    pairs
}

pub fn linear_match(cost: &[Vec<f64>], max_cost: f64) -> Vec<(usize, usize)> {
    linear_sum_assignment(cost)
        .into_iter()
        .filter(|&(r, c)| cost[r][c] <= max_cost)
        .collect()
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
}
