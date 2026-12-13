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

    let mut f_mat = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        f_mat[i][i] = 1.0;
    }
    for i in 0..4 {
        f_mat[i][i + 4] = 1.0;
    }

    let mut mean_new = [0.0_f64; 8];
    for i in 0..8 {
        let mut s = 0.0;
        for j in 0..8 {
            s += f_mat[i][j] * mean[j];
        }
        mean_new[i] = s;
    }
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

    let fp = matmul8(&f_mat, &state.cov);
    let mut cov_new = matmul8_bt(&fp, &f_mat);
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

    // Joseph form: I_KH = I_8 - K @ H (H = [I_4 | 0_4])
    let mut i_kh = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        i_kh[i][i] = 1.0;
        for j in 0..4 {
            i_kh[i][j] -= k_gain[i][j];
        }
    }
    let tmp = matmul8(&i_kh, &state.cov);
    let mut cov_new = matmul8_bt(&tmp, &i_kh);
    for i in 0..8 {
        for j in 0..8 {
            let mut krk = 0.0;
            for c in 0..4 {
                krk += k_gain[i][c] * r_diag[c] * k_gain[j][c];
            }
            cov_new[i][j] += krk;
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

    let mut t_mat = [[0.0_f64; 8]; 8];
    t_mat[0][0] = m00;
    t_mat[0][1] = m01;
    t_mat[1][0] = m10;
    t_mat[1][1] = m11;
    t_mat[2][2] = scale;
    t_mat[3][3] = scale;
    t_mat[4][4] = m00;
    t_mat[4][5] = m01;
    t_mat[5][4] = m10;
    t_mat[5][5] = m11;
    t_mat[6][6] = scale;
    t_mat[7][7] = scale;

    let mut mean_new = [0.0_f64; 8];
    for i in 0..8 {
        let mut s = 0.0;
        for j in 0..8 {
            s += t_mat[i][j] * state.mean[j];
        }
        mean_new[i] = s;
    }
    mean_new[0] += affine[0][2];
    mean_new[1] += affine[1][2];
    clamp_dimensions(&mut mean_new, min_box_size);

    let tp = matmul8(&t_mat, &state.cov);
    let mut cov_new = matmul8_bt(&tp, &t_mat);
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
