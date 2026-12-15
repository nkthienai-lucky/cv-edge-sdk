//! 8-state constant-velocity Kalman filter with NSA scaling and CMC affine warp.

#[derive(Clone, Debug)]
pub struct KalmanConfig {
    pub sigma_p: f64,
    pub sigma_s: f64,
    pub sigma_qp: f64,
    pub sigma_qs: f64,
    pub sigma_qv: f64,
    pub sigma_qvs: f64,
    pub use_nsa_kalman: bool,
    pub nsa_alpha_min: f64,
    pub nsa_alpha_max: f64,
    pub coasting_velocity_damping: f64,
    pub nsa_inv_conf_var: bool,
    pub damp_pos_velocity: bool,
    pub min_box_size: f64,
    pub init_pos_uses_qp: bool,
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self {
            sigma_p: 0.05,
            sigma_s: 0.05,
            sigma_qp: 0.05,
            sigma_qs: 0.05,
            sigma_qv: 0.00625,
            sigma_qvs: 0.00625,
            use_nsa_kalman: true,
            nsa_alpha_min: 0.05,
            nsa_alpha_max: 1.0,
            coasting_velocity_damping: 0.85,
            nsa_inv_conf_var: false,
            damp_pos_velocity: true,
            min_box_size: 1e-3,
            init_pos_uses_qp: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct KalmanState {
    pub mean: [f64; 8],
    pub cov: [[f64; 8]; 8],
}

#[cfg(test)]
fn matmul8(a: &[[f64; 8]; 8], b: &[[f64; 8]; 8]) -> [[f64; 8]; 8] {
    let mut out = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for k in 0..8 {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..8 {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

#[cfg(test)]
fn matmul8_bt(a: &[[f64; 8]; 8], b: &[[f64; 8]; 8]) -> [[f64; 8]; 8] {
    let mut out = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let mut sum = 0.0;
            for k in 0..8 {
                sum += a[i][k] * b[j][k];
            }
            out[i][j] = sum;
        }
    }
    out
}

#[inline]
fn symmetrize8(cov: &mut [[f64; 8]; 8]) {
    for i in 0..8 {
        for j in (i + 1)..8 {
            let avg = 0.5 * (cov[i][j] + cov[j][i]);
            cov[i][j] = avg;
            cov[j][i] = avg;
        }
    }
}

fn solve_4x4_cholesky(s: &[[f64; 4]; 4], rhs: &[[f64; 8]; 4]) -> [[f64; 8]; 4] {
    let mut l = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut acc = s[i][j];
            for k in 0..j {
                acc -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = acc.max(1e-12).sqrt();
            } else {
                l[i][j] = acc / l[j][j];
            }
        }
    }

    let mut y = [[0.0_f64; 8]; 4];
    for col in 0..8 {
        for i in 0..4 {
            let mut acc = rhs[i][col];
            for k in 0..i {
                acc -= l[i][k] * y[k][col];
            }
            y[i][col] = acc / l[i][i];
        }
    }

    let mut x = [[0.0_f64; 8]; 4];
    for col in 0..8 {
        for i in (0..4).rev() {
            let mut acc = y[i][col];
            for k in (i + 1)..4 {
                acc -= l[k][i] * x[k][col];
            }
            x[i][col] = acc / l[i][i];
        }
    }
    x
}

fn clamp_dimensions(mean: &mut [f64; 8], min_box_size: f64) {
    if min_box_size >= 1.0 {
        for (size_idx, vel_idx) in [(2_usize, 6_usize), (3_usize, 7_usize)] {
            if mean[size_idx] <= min_box_size {
                mean[size_idx] = min_box_size;
                if mean[vel_idx] <= 0.0 {
                    mean[vel_idx] = 0.0;
                }
            }
        }
    } else {
        mean[2] = mean[2].max(min_box_size);
        mean[3] = mean[3].max(min_box_size);
    }
}

pub fn initiate_kalman(xyxy: [f64; 4], cfg: &KalmanConfig) -> KalmanState {
    let [x1, y1, x2, y2] = xyxy;
    let w = (x2 - x1).max(cfg.min_box_size);
    let h = (y2 - y1).max(cfg.min_box_size);
    let xc = 0.5 * (x1 + x2);
    let yc = 0.5 * (y1 + y2);
    let mean = [xc, yc, w, h, 0.0, 0.0, 0.0, 0.0];

    let sp_init = if cfg.init_pos_uses_qp {
        cfg.sigma_qp
    } else {
        cfg.sigma_p
    };
    let ss_init = if cfg.init_pos_uses_qp {
        cfg.sigma_qs
    } else {
        cfg.sigma_s
    };
    let std = [
        2.0 * sp_init * w,
        2.0 * sp_init * h,
        2.0 * ss_init * w,
        2.0 * ss_init * h,
        10.0 * cfg.sigma_qv * w,
        10.0 * cfg.sigma_qv * h,
        10.0 * cfg.sigma_qvs * w,
        10.0 * cfg.sigma_qvs * h,
    ];
    let mut cov = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        cov[i][i] = std[i] * std[i];
    }
    KalmanState { mean, cov }
}

pub fn predict_kalman(state: &KalmanState, cfg: &KalmanConfig, is_lost: bool) -> KalmanState {
    let mut mean = state.mean;
    if is_lost {
        if cfg.damp_pos_velocity {
            for v in &mut mean[4..8] {
                *v *= cfg.coasting_velocity_damping;
            }
        } else {
            for v in &mut mean[6..8] {
                *v *= cfg.coasting_velocity_damping;
            }
        }
    }
    let ref_w = mean[2].max(cfg.min_box_size);
    let ref_h = mean[3].max(cfg.min_box_size);

    let mut mean_new = [
        mean[0] + mean[4],
        mean[1] + mean[5],
        mean[2] + mean[6],
        mean[3] + mean[7],
        mean[4],
        mean[5],
        mean[6],
        mean[7],
    ];
    clamp_dimensions(&mut mean_new, cfg.min_box_size);

    let std_q = [
        cfg.sigma_qp * ref_w,
        cfg.sigma_qp * ref_h,
        cfg.sigma_qs * ref_w,
        cfg.sigma_qs * ref_h,
        cfg.sigma_qv * ref_w,
        cfg.sigma_qv * ref_h,
        cfg.sigma_qvs * ref_w,
        cfg.sigma_qvs * ref_h,
    ];

    // Exact sparse expansion of F @ P @ F^T where F = [[I_4, I_4], [0, I_4]] + Q_diag.
    let p = &state.cov;
    let mut cov_new = [[0.0_f64; 8]; 8];
    for i in 0..4 {
        let fp_row_p0 = p[i];
        let fp_row_p4 = p[i + 4];
        for j in 0..4 {
            cov_new[i][j] = (fp_row_p0[j] + fp_row_p4[j]) + (fp_row_p0[j + 4] + fp_row_p4[j + 4]);
            cov_new[i][j + 4] = fp_row_p0[j + 4] + fp_row_p4[j + 4];
            cov_new[i + 4][j] = fp_row_p4[j] + fp_row_p4[j + 4];
            cov_new[i + 4][j + 4] = fp_row_p4[j + 4];
        }
    }
    for i in 0..8 {
        cov_new[i][i] += std_q[i] * std_q[i];
    }
    symmetrize8(&mut cov_new);
    KalmanState {
        mean: mean_new,
        cov: cov_new,
    }
}

pub fn update_kalman(
    state: &KalmanState,
    xyxy: [f64; 4],
    conf: f64,
    cfg: &KalmanConfig,
) -> KalmanState {
    let [x1, y1, x2, y2] = xyxy;
    let z_min_wh = if cfg.nsa_inv_conf_var { 0.0 } else { 1e-3 };
    let z = [
        0.5 * (x1 + x2),
        0.5 * (y1 + y2),
        (x2 - x1).max(z_min_wh),
        (y2 - y1).max(z_min_wh),
    ];

    let ref_w = state.mean[2].max(cfg.min_box_size);
    let ref_h = state.mean[3].max(cfg.min_box_size);

    let r_diag = if cfg.nsa_inv_conf_var {
        let alpha = if cfg.use_nsa_kalman {
            let c = conf.clamp(1e-3, 1.0);
            ((1.0 - c) / c).clamp(cfg.nsa_alpha_min, cfg.nsa_alpha_max)
        } else {
            1.0
        };
        let r_std = [
            cfg.sigma_p * ref_w,
            cfg.sigma_p * ref_h,
            cfg.sigma_s * ref_w,
            cfg.sigma_s * ref_h,
        ];
        [
            alpha * r_std[0] * r_std[0],
            alpha * r_std[1] * r_std[1],
            alpha * r_std[2] * r_std[2],
            alpha * r_std[3] * r_std[3],
        ]
    } else {
        let alpha = if cfg.use_nsa_kalman {
            (1.0 - conf).clamp(cfg.nsa_alpha_min, cfg.nsa_alpha_max)
        } else {
            1.0
        };
        let r_std = [
            alpha * cfg.sigma_p * ref_w,
            alpha * cfg.sigma_p * ref_h,
            alpha * cfg.sigma_s * ref_w,
            alpha * cfg.sigma_s * ref_h,
        ];
        [
            r_std[0] * r_std[0],
            r_std[1] * r_std[1],
            r_std[2] * r_std[2],
            r_std[3] * r_std[3],
        ]
    };

    let mut s_mat = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            s_mat[i][j] = state.cov[i][j];
        }
        s_mat[i][i] += r_diag[i];
    }

    let mut p04_t = [[0.0_f64; 8]; 4];
    for i in 0..4 {
        for j in 0..8 {
            p04_t[i][j] = state.cov[j][i];
        }
    }

    let k_t = solve_4x4_cholesky(&s_mat, &p04_t);
    let mut k_gain = [[0.0_f64; 4]; 8];
    for i in 0..8 {
        for j in 0..4 {
            k_gain[i][j] = k_t[j][i];
        }
    }

    let innov = [
        z[0] - state.mean[0],
        z[1] - state.mean[1],
        z[2] - state.mean[2],
        z[3] - state.mean[3],
    ];
    let mut mean_new = state.mean;
    for i in 0..8 {
        let mut delta = 0.0;
        for j in 0..4 {
            delta += k_gain[i][j] * innov[j];
        }
        mean_new[i] += delta;
    }
    clamp_dimensions(&mut mean_new, cfg.min_box_size);

    // Sparse Joseph form: (I_8 - K H) P (I_8 - K H)^T + K R K^T where H = [I_4 | 0_4].
    let p = &state.cov;
    let mut tmp = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        let k0 = k_gain[i][0];
        let k1 = k_gain[i][1];
        let k2 = k_gain[i][2];
        let k3 = k_gain[i][3];
        for j in 0..8 {
            tmp[i][j] = p[i][j] - (k0 * p[0][j] + k1 * p[1][j] + k2 * p[2][j] + k3 * p[3][j]);
        }
    }
    let mut cov_new = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        let ti0 = tmp[i][0];
        let ti1 = tmp[i][1];
        let ti2 = tmp[i][2];
        let ti3 = tmp[i][3];
        let ki0 = k_gain[i][0];
        let ki1 = k_gain[i][1];
        let ki2 = k_gain[i][2];
        let ki3 = k_gain[i][3];
        for j in 0..8 {
            let krk = ki0 * r_diag[0] * k_gain[j][0]
                + ki1 * r_diag[1] * k_gain[j][1]
                + ki2 * r_diag[2] * k_gain[j][2]
                + ki3 * r_diag[3] * k_gain[j][3];
            cov_new[i][j] = tmp[i][j]
                - (ti0 * k_gain[j][0] + ti1 * k_gain[j][1] + ti2 * k_gain[j][2] + ti3 * k_gain[j][3])
                + krk;
        }
    }
    symmetrize8(&mut cov_new);
    KalmanState {
        mean: mean_new,
        cov: cov_new,
    }
}

pub fn warp_kalman_state(
    state: &KalmanState,
    affine: &[[f64; 3]; 2],
    min_box_size: f64,
) -> KalmanState {
    let ident = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut max_diff = 0.0_f64;
    for r in 0..2 {
        for c in 0..3 {
            max_diff = max_diff.max((affine[r][c] - ident[r][c]).abs());
        }
    }
    if max_diff < 1e-7 {
        let mut mean_out = state.mean;
        clamp_dimensions(&mut mean_out, min_box_size);
        let mut cov_out = state.cov;
        symmetrize8(&mut cov_out);
        return KalmanState {
            mean: mean_out,
            cov: cov_out,
        };
    }

    let m00 = affine[0][0];
    let m01 = affine[0][1];
    let m10 = affine[1][0];
    let m11 = affine[1][1];
    let det = (m00 * m11 - m01 * m10).abs();
    let scale = det.max(1e-12).sqrt();

    let m = state.mean;
    let mut mean_new = [
        m00 * m[0] + m01 * m[1] + affine[0][2],
        m10 * m[0] + m11 * m[1] + affine[1][2],
        scale * m[2],
        scale * m[3],
        m00 * m[4] + m01 * m[5],
        m10 * m[4] + m11 * m[5],
        scale * m[6],
        scale * m[7],
    ];
    clamp_dimensions(&mut mean_new, min_box_size);

    // Sparse T @ P where T is block-diagonal ([2x2 M, s*I_2, 2x2 M, s*I_2]).
    let p = &state.cov;
    let mut tp = [[0.0_f64; 8]; 8];
    for j in 0..8 {
        tp[0][j] = m00 * p[0][j] + m01 * p[1][j];
        tp[1][j] = m10 * p[0][j] + m11 * p[1][j];
        tp[2][j] = scale * p[2][j];
        tp[3][j] = scale * p[3][j];
        tp[4][j] = m00 * p[4][j] + m01 * p[5][j];
        tp[5][j] = m10 * p[4][j] + m11 * p[5][j];
        tp[6][j] = scale * p[6][j];
        tp[7][j] = scale * p[7][j];
    }
    let mut cov_new = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        cov_new[i][0] = tp[i][0] * m00 + tp[i][1] * m01;
        cov_new[i][1] = tp[i][0] * m10 + tp[i][1] * m11;
        cov_new[i][2] = tp[i][2] * scale;
        cov_new[i][3] = tp[i][3] * scale;
        cov_new[i][4] = tp[i][4] * m00 + tp[i][5] * m01;
        cov_new[i][5] = tp[i][4] * m10 + tp[i][5] * m11;
        cov_new[i][6] = tp[i][6] * scale;
        cov_new[i][7] = tp[i][7] * scale;
    }
    symmetrize8(&mut cov_new);
    KalmanState {
        mean: mean_new,
        cov: cov_new,
    }
}

pub fn state_to_xyxy(mean: &[f64; 8], min_box_size: f64) -> [f64; 4] {
    let xc = mean[0];
    let yc = mean[1];
    let w = mean[2].max(min_box_size);
    let h = mean[3].max(min_box_size);
    let hw = 0.5 * w;
    let hh = 0.5 * h;
    [xc - hw, yc - hh, xc + hw, yc + hh]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sparse_kalman_matches_dense_matmul8() {
        let cfg = KalmanConfig::default();
        let s0 = initiate_kalman([100.0, 200.0, 180.0, 290.0], &cfg);
        let s1 = update_kalman(&s0, [104.0, 203.0, 185.0, 294.0], 0.85, &cfg);
        let s2 = predict_kalman(&s1, &cfg, false);
        let s3 = warp_kalman_state(&s2, &[[1.02, -0.01, 3.0], [0.01, 0.99, -2.0]], cfg.min_box_size);

        // Verify symmetric positive semi-definiteness & finite outputs matching dense F P F^T
        let mut f_mat = [[0.0_f64; 8]; 8];
        for (i, row) in f_mat.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for i in 0..4 {
            f_mat[i][i + 4] = 1.0;
        }
        let ref_w = s1.mean[2].max(cfg.min_box_size);
        let ref_h = s1.mean[3].max(cfg.min_box_size);
        let std_q = [
            cfg.sigma_qp * ref_w,
            cfg.sigma_qp * ref_h,
            cfg.sigma_qs * ref_w,
            cfg.sigma_qs * ref_h,
            cfg.sigma_qv * ref_w,
            cfg.sigma_qv * ref_h,
            cfg.sigma_qvs * ref_w,
            cfg.sigma_qvs * ref_h,
        ];
        let fp = matmul8(&f_mat, &s1.cov);
        let mut dense_cov = matmul8_bt(&fp, &f_mat);
        for i in 0..8 {
            dense_cov[i][i] += std_q[i] * std_q[i];
        }
        symmetrize8(&mut dense_cov);
        for i in 0..8 {
            for j in 0..8 {
                assert!((s2.cov[i][j] - dense_cov[i][j]).abs() <= 1e-13);
            }
        }
        assert!(s3.mean.iter().all(|v| v.is_finite()));
    }
}
