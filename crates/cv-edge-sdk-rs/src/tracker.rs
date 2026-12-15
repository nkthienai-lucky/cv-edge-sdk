//! Taxonomy-agnostic UnifiedTracker matching PythonUnifiedTracker to <= 1e-9.

use std::collections::{BTreeSet, HashMap};

use crate::cbiou::{box_iomin_raw, box_iou_raw, compute_biou_flat_into};
use crate::kalman::{
    initiate_kalman, predict_kalman, state_to_xyxy, update_kalman, warp_kalman_state, KalmanConfig,
    KalmanState,
};
use crate::lsap::LsapScratch;

#[derive(Clone, Debug)]
pub struct TrackerConfig {
    pub high_conf: f64,
    pub conf_low: f64,
    pub activation_thres: f64,
    pub min_consecutive_frames: usize,
    pub instant_confirm_conf: Option<f64>,
    pub fast_confirm_conf: Option<f64>,
    pub tentative_max_miss: usize,
    pub tentative_iou_threshold: f64,
    pub stage3_max_tsu: usize,
    pub lost_track_buffer_frames: usize,
    pub frame_rate: f64,
    pub buffer_seconds: Option<f64>,
    pub beta_1: f64,
    pub b_base: f64,
    pub min_biou_s1: f64,
    pub min_biou_s2: f64,
    pub min_biou_s3: f64,
    pub occlusion_iou_threshold: f64,
    pub compute_occlusion: bool,
    pub kalman: KalmanConfig,

    pub allocate_id_on_confirm: bool,
    pub enable_stage3_ext: bool,
    pub enable_stage4_low: bool,
    pub enable_class_voting: bool,
    pub enable_dup_suppression: bool,
    pub enable_spawn_guard: bool,
    pub clip_to_frame: bool,
    pub emit_coasting_on_predict_only: bool,
    pub degenerate_skip: bool,

    pub perspective_enabled: bool,
    pub perspective_norm_foot: bool,
    pub y_horizon: f64,
    pub y_near: f64,
    pub ocm_weight: f64,
    pub lost_vel_damping: f64,
    pub lost_pos_vel_damping_min_tsu: Option<usize>,
    pub enable_oru: bool,
    pub oru_obs_anchor_interp: bool,
    pub oru_require_lost: bool,
    pub direction_gate_enabled: bool,
    pub direction_obs_anchor: bool,
    pub min_direction_speed_px: f64,
    pub cos_thres: f64,

    pub half_expand: bool,
    pub p2_per_class_deferred: bool,
    pub cross_class_matching: bool,
    pub cross_class_min_biou: f64,
    pub class_compat_groups: Option<HashMap<i64, i64>>,
    pub size_ratio_max: Option<f64>,
    pub size_ratio_wh: bool,
    pub require_positive_biou: bool,
    pub cmc_after_predict: bool,
    pub stage4_low_include_lost: bool,
    pub min_biou_low: Option<f64>,
    pub tentative_beta: Option<f64>,
    pub stage4_tentative_low_biou: Option<f64>,
    pub occlusion_strict_gt: bool,
    pub closed_track_confirmed_stats: bool,
    pub min_lost_buffer_frames: usize,
    pub per_class_order: bool,
    pub clip_predicted_boxes: bool,
    pub match_high_uses_activation_floor: bool,
    pub class_vote_decay: f64,
    pub dedup_before_spawn: bool,
    pub dedup_active_only: bool,
    pub dedup_rank_hits_age_conf: bool,
    pub spawn_nested_guard: bool,
    pub spawn_overlap_iou_max: f64,
    pub dup_track_iou_thres: f64,
    pub dup_track_nested_iou: f64,
    pub dup_track_nested_iomin: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            high_conf: 0.45,
            conf_low: 0.15,
            activation_thres: 0.45,
            min_consecutive_frames: 2,
            instant_confirm_conf: Some(0.75),
            fast_confirm_conf: Some(0.70),
            tentative_max_miss: 2,
            tentative_iou_threshold: 0.25,
            stage3_max_tsu: 12,
            lost_track_buffer_frames: 30,
            frame_rate: 25.0,
            buffer_seconds: None,
            beta_1: 0.15,
            b_base: 0.25,
            min_biou_s1: 0.25,
            min_biou_s2: 0.15,
            min_biou_s3: 0.10,
            occlusion_iou_threshold: 0.45,
            compute_occlusion: true,
            kalman: KalmanConfig::default(),
            allocate_id_on_confirm: false,
            enable_stage3_ext: true,
            enable_stage4_low: true,
            enable_class_voting: true,
            enable_dup_suppression: true,
            enable_spawn_guard: true,
            clip_to_frame: true,
            emit_coasting_on_predict_only: true,
            degenerate_skip: true,
            perspective_enabled: false,
            perspective_norm_foot: false,
            y_horizon: 0.0,
            y_near: 1080.0,
            ocm_weight: 0.0,
            lost_vel_damping: 0.85,
            lost_pos_vel_damping_min_tsu: None,
            enable_oru: false,
            oru_obs_anchor_interp: false,
            oru_require_lost: false,
            direction_gate_enabled: false,
            direction_obs_anchor: false,
            min_direction_speed_px: 2.0,
            cos_thres: -0.5,
            half_expand: false,
            p2_per_class_deferred: false,
            cross_class_matching: false,
            cross_class_min_biou: 0.45,
            class_compat_groups: None,
            size_ratio_max: None,
            size_ratio_wh: false,
            require_positive_biou: false,
            cmc_after_predict: false,
            stage4_low_include_lost: true,
            min_biou_low: None,
            tentative_beta: None,
            stage4_tentative_low_biou: None,
            occlusion_strict_gt: false,
            closed_track_confirmed_stats: false,
            min_lost_buffer_frames: 0,
            per_class_order: false,
            clip_predicted_boxes: false,
            match_high_uses_activation_floor: false,
            class_vote_decay: 1.0,
            dedup_before_spawn: false,
            dedup_active_only: false,
            dedup_rank_hits_age_conf: false,
            spawn_nested_guard: false,
            spawn_overlap_iou_max: 0.65,
            dup_track_iou_thres: 0.70,
            dup_track_nested_iou: 0.45,
            dup_track_nested_iomin: 0.85,
        }
    }
}

impl TrackerConfig {
    fn effective_lost_buffer(&self) -> usize {
        let base = match self.buffer_seconds {
            Some(sec) => (sec * self.frame_rate).round().max(0.0) as usize,
            None => self.lost_track_buffer_frames,
        };
        base.max(self.min_lost_buffer_frames)
    }
}

#[derive(Clone, Debug)]
pub struct DetectionInput {
    pub xyxy: [f64; 4],
    pub conf: f64,
    pub class_id: i64,
}

#[derive(Clone, Debug)]
pub struct TrackOutputRecord {
    pub track_id: i64,
    pub xyxy: [f64; 4],
    pub conf: f64,
    pub class_id: i64,
    pub age_frames: usize,
    pub time_since_update: usize,
    pub hits: usize,
    pub foot_xy: [f64; 2],
    pub is_occluded: bool,
}

#[derive(Clone, Debug)]
pub struct ClosedTrackRecord {
    pub track_id: i64,
    pub class_id: i64,
    pub start_ts_ms: i64,
    pub end_ts_ms: i64,
    pub total_frames: usize,
}

#[derive(Clone, Debug)]
struct SmallClassVotes {
    inline_len: usize,
    inline: [(i64, f64); 4],
    overflow: Vec<(i64, f64)>,
}

impl SmallClassVotes {
    #[inline]
    fn new_single(cid: i64, score: f64) -> Self {
        let mut inline = [(0_i64, 0.0_f64); 4];
        inline[0] = (cid, score);
        Self {
            inline_len: 1,
            inline,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn decay_all(&mut self, decay: f64) {
        for item in &mut self.inline[..self.inline_len] {
            item.1 *= decay;
        }
        for item in &mut self.overflow {
            item.1 *= decay;
        }
    }

    #[inline]
    fn add_vote(&mut self, cid: i64, weight: f64) {
        for item in &mut self.inline[..self.inline_len] {
            if item.0 == cid {
                item.1 += weight;
                return;
            }
        }
        for item in &mut self.overflow {
            if item.0 == cid {
                item.1 += weight;
                return;
            }
        }
        if self.inline_len < 4 {
            self.inline[self.inline_len] = (cid, weight);
            self.inline_len += 1;
        } else {
            self.overflow.push((cid, weight));
        }
    }

    #[inline]
    fn score_of(&self, cid: i64) -> f64 {
        for &(k, v) in &self.inline[..self.inline_len] {
            if k == cid {
                return v;
            }
        }
        for &(k, v) in &self.overflow {
            if k == cid {
                return v;
            }
        }
        0.0
    }

    fn best_class_decayed(&self, cur_cls: i64) -> i64 {
        let mut best_cls = cur_cls;
        let mut best_score = self.score_of(best_cls);
        if self.overflow.is_empty() {
            let mut items = self.inline;
            let n = self.inline_len;
            items[..n].sort_by_key(|&(cid, _)| cid);
            for &(cid, score) in &items[..n] {
                if score > best_score + 1e-12 {
                    best_score = score;
                    best_cls = cid;
                }
            }
        } else {
            let mut all: Vec<(i64, f64)> = self.inline[..self.inline_len]
                .iter()
                .chain(self.overflow.iter())
                .copied()
                .collect();
            all.sort_by_key(|&(cid, _)| cid);
            for &(cid, score) in &all {
                if score > best_score + 1e-12 {
                    best_score = score;
                    best_cls = cid;
                }
            }
        }
        best_cls
    }

    fn best_class_undecayed(&self, fallback_cls: i64) -> i64 {
        let mut best_cls = fallback_cls;
        let mut best_score = f64::NEG_INFINITY;
        for &(cid, score) in self.inline[..self.inline_len].iter().chain(self.overflow.iter()) {
            // Tie-break by lowest cid, matching ascending BTreeMap iteration.
            if score > best_score || (score == best_score && cid < best_cls) {
                best_score = score;
                best_cls = cid;
            }
        }
        best_cls
    }
}

#[derive(Clone, Debug)]
struct Tracklet {
    internal_id: i64,
    track_id: Option<i64>,
    state: KalmanState,
    xyxy: [f64; 4],
    conf: f64,
    class_id: i64,
    confirmed: bool,
    hits: usize,
    age_frames: usize,
    time_since_update: usize,
    start_ts_ms: i64,
    last_ts_ms: i64,
    last_obs_xyxy: [f64; 4],
    last_obs_frame: i64,
    last_obs_state: KalmanState,
    last_obs_xy: [f64; 2],
    obs_history: [(i64, f64, f64); 3],
    obs_len: u8,
    obs_vel_xy: [f64; 2],
    class_votes: SmallClassVotes,
    confirmed_frames: usize,
}

#[derive(Default, Clone)]
struct TrackerScratch {
    lsap: LsapScratch,
    trk_boxes: Vec<[f64; 4]>,
    det_boxes: Vec<[f64; 4]>,
    beta_a: Vec<f64>,
    beta_b: Vec<f64>,
    exp_a: Vec<[f64; 4]>,
    exp_b: Vec<[f64; 4]>,
    biou: Vec<f64>,
    cost: Vec<f64>,
    used_dets: Vec<bool>,
    matched_trks: Vec<bool>,
    drop_flags: Vec<bool>,
    stage_pairs: Vec<(usize, usize)>,
}

fn perspective_scale(yc: f64, cfg: &TrackerConfig) -> f64 {
    if !cfg.perspective_enabled {
        return 1.0;
    }
    let denom = (cfg.y_near - cfg.y_horizon).max(1.0);
    let t = ((yc - cfg.y_horizon) / denom).clamp(0.0, 1.0);
    0.5 + 0.5 * t
}

fn perspective_beta_for_box(
    b: [f64; 4],
    base_beta: f64,
    frame_wh: Option<(i64, i64)>,
    cfg: &TrackerConfig,
) -> f64 {
    if !cfg.perspective_enabled {
        return base_beta;
    }
    if cfg.perspective_norm_foot {
        let Some((_, h)) = frame_wh else {
            return base_beta;
        };
        if h <= 0 || cfg.y_near <= cfg.y_horizon {
            return base_beta;
        }
        let y_norm = (b[3] / (h as f64)).clamp(0.0, 1.0);
        let raw = (y_norm - cfg.y_horizon) / (cfg.y_near - cfg.y_horizon);
        let scale = raw.clamp(0.25, 1.25);
        return base_beta * (0.8 + 0.4 * scale);
    }
    base_beta * perspective_scale(0.5 * (b[1] + b[3]), cfg)
}

fn clip_xyxy(xyxy: [f64; 4], frame_wh: Option<(i64, i64)>, min_size: f64) -> [f64; 4] {
    let Some((w, h)) = frame_wh else {
        return xyxy;
    };
    let fw = w as f64;
    let fh = h as f64;
    let mut x1 = xyxy[0].max(0.0).min(fw);
    let mut y1 = xyxy[1].max(0.0).min(fh);
    let mut x2 = xyxy[2].max(0.0).min(fw);
    let mut y2 = xyxy[3].max(0.0).min(fh);
    if x2 <= x1 {
        x2 = (x1 + min_size).min(fw);
        if x2 <= x1 {
            x1 = (fw - min_size).max(0.0);
        }
    }
    if y2 <= y1 {
        y2 = (y1 + min_size).min(fh);
        if y2 <= y1 {
            y1 = (fh - min_size).max(0.0);
        }
    }
    [x1, y1, x2, y2]
}

fn classes_compatible(cls_a: i64, cls_b: i64, cfg: &TrackerConfig) -> bool {
    if cls_a == cls_b {
        return true;
    }
    if !cfg.cross_class_matching {
        return false;
    }
    match &cfg.class_compat_groups {
        None => true,
        Some(groups) => match (groups.get(&cls_a), groups.get(&cls_b)) {
            (Some(ga), Some(gb)) => ga == gb,
            _ => false,
        },
    }
}

pub struct RustUnifiedTracker {
    config: TrackerConfig,
    tracks: Vec<Tracklet>,
    closed: Vec<ClosedTrackRecord>,
    next_track_id: i64,
    next_internal_id: i64,
    scratch: TrackerScratch,
}

impl RustUnifiedTracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            tracks: Vec::new(),
            closed: Vec::new(),
            next_track_id: 1,
            next_internal_id: 1,
            scratch: TrackerScratch::default(),
        }
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
        self.closed.clear();
        self.next_track_id = 1;
        self.next_internal_id = 1;
    }

    fn allocate_id(&mut self) -> i64 {
        let tid = self.next_track_id;
        self.next_track_id += 1;
        tid
    }

    fn next_internal(&mut self) -> i64 {
        let iid = self.next_internal_id;
        self.next_internal_id += 1;
        iid
    }

    pub fn alive_track_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.confirmed).count()
    }

    pub fn pending_track_count(&self) -> usize {
        self.tracks.iter().filter(|t| !t.confirmed).count()
    }

    fn warp_all(&mut self, affine_warp: Option<&[[f64; 3]; 2]>) {
        if let Some(aff) = affine_warp {
            let min_box = self.config.kalman.min_box_size;
            for trk in &mut self.tracks {
                trk.state = warp_kalman_state(&trk.state, aff, min_box);
                trk.xyxy = state_to_xyxy(&trk.state.mean, min_box);
            }
        }
    }

    fn predict_all(&mut self, increment_tsu: bool, frame_wh: Option<(i64, i64)>) {
        let min_box = self.config.kalman.min_box_size;
        let min_tsu_opt = self.config.lost_pos_vel_damping_min_tsu;
        let lost_vel_damp = self.config.lost_vel_damping;
        let clip_pred = self.config.clip_predicted_boxes;
        for trk in &mut self.tracks {
            if let Some(min_tsu) = min_tsu_opt {
                if trk.time_since_update >= min_tsu {
                    trk.state.mean[4] *= lost_vel_damp;
                    trk.state.mean[5] *= lost_vel_damp;
                }
            }
            trk.age_frames += 1;
            if increment_tsu {
                trk.time_since_update += 1;
            }
            let is_lost = trk.time_since_update > 1;
            let mut pred_cfg = self.config.kalman.clone();
            if min_tsu_opt.is_none()
                && is_lost
                && lost_vel_damp != pred_cfg.coasting_velocity_damping
            {
                pred_cfg.coasting_velocity_damping = lost_vel_damp;
            }
            trk.state = predict_kalman(&trk.state, &pred_cfg, is_lost);
            let mut box_xyxy = state_to_xyxy(&trk.state.mean, min_box);
            if clip_pred && frame_wh.is_some() {
                box_xyxy = clip_xyxy(box_xyxy, frame_wh, min_box);
            }
            trk.xyxy = box_xyxy;
        }
    }

    fn apply_cmc_and_predict(
        &mut self,
        affine_warp: Option<&[[f64; 3]; 2]>,
        increment_tsu: bool,
        frame_wh: Option<(i64, i64)>,
    ) {
        if self.config.cmc_after_predict {
            self.predict_all(increment_tsu, frame_wh);
            self.warp_all(affine_warp);
        } else {
            self.warp_all(affine_warp);
            self.predict_all(increment_tsu, frame_wh);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn match_stage_with_scratch(
        tracks: &[Tracklet],
        cfg: &TrackerConfig,
        scratch: &mut TrackerScratch,
        trk_indices: &[usize],
        det_indices: &[usize],
        dets: &[DetectionInput],
        base_beta: f64,
        min_biou: f64,
        frame_wh: Option<(i64, i64)>,
        use_perspective: bool,
        use_direction_gate: bool,
    ) {
        scratch.stage_pairs.clear();
        if trk_indices.is_empty() || det_indices.is_empty() {
            return;
        }
        scratch.trk_boxes.clear();
        scratch.trk_boxes.extend(trk_indices.iter().map(|&i| tracks[i].xyxy));
        scratch.det_boxes.clear();
        scratch.det_boxes.extend(det_indices.iter().map(|&j| dets[j].xyxy));

        scratch.beta_a.clear();
        scratch.beta_b.clear();
        if cfg.perspective_enabled && use_perspective {
            scratch.beta_a.extend(
                scratch
                    .trk_boxes
                    .iter()
                    .map(|&b| perspective_beta_for_box(b, base_beta, frame_wh, cfg)),
            );
            scratch.beta_b.extend(
                scratch
                    .det_boxes
                    .iter()
                    .map(|&b| perspective_beta_for_box(b, base_beta, frame_wh, cfg)),
            );
        } else {
            scratch.beta_a.resize(scratch.trk_boxes.len(), base_beta);
            scratch.beta_b.resize(scratch.det_boxes.len(), base_beta);
        }

        compute_biou_flat_into(
            &scratch.trk_boxes,
            &scratch.det_boxes,
            &scratch.beta_a,
            &scratch.beta_b,
            cfg.half_expand,
            &mut scratch.exp_a,
            &mut scratch.exp_b,
            &mut scratch.biou,
        );

        let n_t = trk_indices.len();
        let n_d = det_indices.len();
        scratch.cost.clear();
        scratch.cost.resize(n_t * n_d, 1e6_f64);

        for (r, &ti) in trk_indices.iter().enumerate() {
            let trk = &tracks[ti];
            let [tx1, ty1, tx2, ty2] = trk.xyxy;
            let tw = (tx2 - tx1).max(1e-3);
            let th = (ty2 - ty1).max(1e-3);
            let t_area = tw * th;
            let (vx, vy, speed, txc, tyc, w_trk) = if cfg.direction_obs_anchor {
                let obs_speed = trk.obs_vel_xy[0].hypot(trk.obs_vel_xy[1]);
                let (ux, uy, sp) = if obs_speed >= cfg.min_direction_speed_px {
                    (trk.obs_vel_xy[0], trk.obs_vel_xy[1], obs_speed)
                } else {
                    let kvx = trk.state.mean[4];
                    let kvy = trk.state.mean[5];
                    (kvx, kvy, kvx.hypot(kvy))
                };
                (
                    ux,
                    uy,
                    sp,
                    trk.last_obs_xy[0],
                    trk.last_obs_xy[1],
                    trk.state.mean[2].max(1.0),
                )
            } else {
                let kvx = trk.state.mean[4];
                let kvy = trk.state.mean[5];
                (
                    kvx,
                    kvy,
                    kvx.hypot(kvy),
                    0.5 * (tx1 + tx2),
                    0.5 * (ty1 + ty2),
                    tw,
                )
            };

            let row_offset = r * n_d;
            for (c, &dj) in det_indices.iter().enumerate() {
                let det = &dets[dj];
                if !classes_compatible(trk.class_id, det.class_id, cfg) {
                    continue;
                }
                let req_biou = if trk.class_id == det.class_id {
                    min_biou
                } else {
                    min_biou.max(cfg.cross_class_min_biou)
                };
                let sim = scratch.biou[row_offset + c];
                if cfg.require_positive_biou && sim <= 0.0 {
                    continue;
                }
                if sim < req_biou {
                    continue;
                }

                let [dx1, dy1, dx2, dy2] = det.xyxy;
                if let Some(ratio_max) = cfg.size_ratio_max {
                    if cfg.size_ratio_wh {
                        let tw_s = (tx2 - tx1).max(1e-6);
                        let th_s = (ty2 - ty1).max(1e-6);
                        let dw_s = (dx2 - dx1).max(1e-6);
                        let dh_s = (dy2 - dy1).max(1e-6);
                        let w_ratio = (tw_s / dw_s).max(dw_s / tw_s);
                        let h_ratio = (th_s / dh_s).max(dh_s / th_s);
                        if w_ratio > ratio_max || h_ratio > ratio_max {
                            continue;
                        }
                    } else {
                        let d_area = (dx2 - dx1).max(1e-3) * (dy2 - dy1).max(1e-3);
                        let ratio = t_area.max(d_area) / t_area.min(d_area);
                        if ratio > ratio_max {
                            continue;
                        }
                    }
                }

                let dxc = 0.5 * (dx1 + dx2);
                let dyc = 0.5 * (dy1 + dy2);
                let disp_x = dxc - txc;
                let disp_y = dyc - tyc;
                let disp_norm = disp_x.hypot(disp_y);

                let ocm_cost = if cfg.direction_obs_anchor {
                    let mut c_val = 0.0;
                    if use_direction_gate
                        && trk.hits >= cfg.min_consecutive_frames
                        && speed >= cfg.min_direction_speed_px
                        && disp_norm > 0.25 * w_trk
                    {
                        let cos_v = (vx * disp_x + vy * disp_y) / (speed * disp_norm);
                        let hard_cos = cfg.cos_thres.min(-0.75);
                        if cfg.direction_gate_enabled
                            && disp_norm > 0.60 * w_trk
                            && speed >= 4.0
                            && cos_v < hard_cos
                        {
                            continue;
                        }
                        if cfg.ocm_weight > 0.0 && disp_norm > 0.35 * w_trk && cos_v < 0.0 {
                            c_val = cfg.ocm_weight * (-cos_v);
                        }
                    }
                    c_val
                } else {
                    if use_direction_gate
                        && cfg.direction_gate_enabled
                        && speed >= cfg.min_direction_speed_px
                        && disp_norm > 1e-6
                    {
                        let cos_v = (vx * disp_x + vy * disp_y) / (speed * disp_norm);
                        if cos_v < cfg.cos_thres {
                            continue;
                        }
                    }

                    let mut c_val = 0.0;
                    if use_direction_gate
                        && cfg.ocm_weight > 0.0
                        && speed > 1e-6
                        && disp_norm > 1e-6
                    {
                        let cos_v =
                            ((vx * disp_x + vy * disp_y) / (speed * disp_norm)).clamp(-1.0, 1.0);
                        c_val = cfg.ocm_weight * (1.0 - cos_v);
                    }
                    c_val
                };

                scratch.cost[row_offset + c] = (1.0 - sim) + ocm_cost;
            }
        }

        let matched = scratch.lsap.solve_flat(
            &scratch.cost,
            n_t,
            n_d,
            Some(1.0 + 2.0 * cfg.ocm_weight),
        );
        scratch
            .stage_pairs
            .extend(matched.iter().map(|&(r, c)| (trk_indices[r], det_indices[c])));
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_match_on(
        cfg: &TrackerConfig,
        tracks: &mut [Tracklet],
        next_track_id: &mut i64,
        trk_idx: usize,
        det: &DetectionInput,
        frame_idx: i64,
        ts_ms: i64,
        count_hit: bool,
    ) {
        let trk = &mut tracks[trk_idx];
        let conf_val = if cfg.kalman.nsa_inv_conf_var {
            det.conf.clamp(0.0, 1.0)
        } else {
            det.conf
        };
        let was_lost = trk.time_since_update > 1;
        let gap = frame_idx - trk.last_obs_frame;

        if cfg.enable_oru
            && cfg.oru_obs_anchor_interp
            && gap >= 2
            && (!cfg.oru_require_lost || was_lost)
        {
            let [ox1, oy1, ox2, oy2] = trk.last_obs_xyxy;
            let [dx1, dy1, dx2, dy2] = det.xyxy;
            let x0 = 0.5 * (ox1 + ox2);
            let y0 = 0.5 * (oy1 + oy2);
            let w0 = (ox2 - ox1).max(1.0);
            let h0 = (oy2 - oy1).max(1.0);
            let mx = 0.5 * (dx1 + dx2);
            let my = 0.5 * (dy1 + dy2);
            let mw = (dx2 - dx1).max(1.0);
            let mh = (dy2 - dy1).max(1.0);
            let mut st_oru = trk.last_obs_state.clone();
            let inv_gap = 1.0 / (gap as f64);
            for step_k in 1..gap {
                let frac = (step_k as f64) * inv_gap;
                st_oru = predict_kalman(&st_oru, &cfg.kalman, false);
                let cx_k = x0 + frac * (mx - x0);
                let cy_k = y0 + frac * (my - y0);
                let w_k = w0 + frac * (mw - w0);
                let h_k = h0 + frac * (mh - h0);
                let virt_box = [
                    cx_k - 0.5 * w_k,
                    cy_k - 0.5 * h_k,
                    cx_k + 0.5 * w_k,
                    cy_k + 0.5 * h_k,
                ];
                st_oru = update_kalman(&st_oru, virt_box, conf_val, &cfg.kalman);
            }
            st_oru = predict_kalman(&st_oru, &cfg.kalman, false);
            trk.state = update_kalman(&st_oru, det.xyxy, conf_val, &cfg.kalman);
        } else {
            if cfg.enable_oru && was_lost && gap > 1 {
                let [ox1, oy1, ox2, oy2] = trk.last_obs_xyxy;
                let [dx1, dy1, dx2, dy2] = det.xyxy;
                let alpha = ((gap - 1) as f64) / (gap as f64);
                let interp = [
                    ox1 + alpha * (dx1 - ox1),
                    oy1 + alpha * (dy1 - oy1),
                    ox2 + alpha * (dx2 - ox2),
                    oy2 + alpha * (dy2 - oy2),
                ];
                trk.state = update_kalman(&trk.state, interp, det.conf * 0.5, &cfg.kalman);
            }
            trk.state = update_kalman(&trk.state, det.xyxy, conf_val, &cfg.kalman);
        }

        let min_box = cfg.kalman.min_box_size;
        let closed_stats = cfg.closed_track_confirmed_stats;
        trk.xyxy = state_to_xyxy(&trk.state.mean, min_box);
        trk.conf = conf_val;
        if count_hit {
            trk.hits += 1;
        }
        trk.time_since_update = 0;
        trk.last_obs_xyxy = det.xyxy;
        trk.last_obs_frame = frame_idx;
        trk.last_obs_state = trk.state.clone();
        let nx = 0.5 * (det.xyxy[0] + det.xyxy[2]);
        let ny = 0.5 * (det.xyxy[1] + det.xyxy[3]);
        trk.last_obs_xy = [nx, ny];
        if trk.obs_len < 3 {
            trk.obs_history[trk.obs_len as usize] = (frame_idx, nx, ny);
            trk.obs_len += 1;
        } else {
            trk.obs_history[0] = trk.obs_history[1];
            trk.obs_history[1] = trk.obs_history[2];
            trk.obs_history[2] = (frame_idx, nx, ny);
        }
        let (ref_f, ox, oy) = trk.obs_history[0];
        let dt = (frame_idx - ref_f).max(1) as f64;
        trk.obs_vel_xy = [(nx - ox) / dt, (ny - oy) / dt];

        if cfg.enable_class_voting {
            let decay = cfg.class_vote_decay;
            let cur_cls = trk.class_id;
            if decay < 1.0 {
                trk.class_votes.decay_all(decay);
            }
            trk.class_votes.add_vote(det.class_id, conf_val);
            trk.class_id = if decay < 1.0 {
                trk.class_votes.best_class_decayed(cur_cls)
            } else {
                trk.class_votes.best_class_undecayed(det.class_id)
            };
        } else {
            trk.class_id = det.class_id;
        }

        let fast_hit = cfg.fast_confirm_conf.is_some_and(|thres| det.conf >= thres);
        let need_confirm_id =
            count_hit && !trk.confirmed && (trk.hits >= cfg.min_consecutive_frames || fast_hit);
        if need_confirm_id {
            trk.confirmed = true;
            if trk.track_id.is_none() {
                let tid = *next_track_id;
                *next_track_id += 1;
                trk.track_id = Some(tid);
            }
            if closed_stats {
                trk.start_ts_ms = ts_ms;
                trk.last_ts_ms = ts_ms;
                trk.confirmed_frames = 1;
            } else {
                trk.last_ts_ms = ts_ms;
                trk.confirmed_frames += 1;
            }
        } else {
            if trk.confirmed {
                trk.confirmed_frames += 1;
            }
            trk.last_ts_ms = if closed_stats {
                trk.last_ts_ms.max(ts_ms)
            } else {
                ts_ms
            };
        }
    }

    fn suppress_duplicates(&mut self, frame_wh: Option<(i64, i64)>) {
        let cfg = &self.config;
        if !cfg.enable_dup_suppression || self.tracks.len() < 2 {
            return;
        }
        let mut confirmed_indices: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                if t.confirmed && (!cfg.dedup_active_only || t.time_since_update == 0) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if confirmed_indices.len() < 2 {
            return;
        }
        if cfg.dedup_rank_hits_age_conf {
            confirmed_indices.sort_by(|&a, &b| {
                let ta = &self.tracks[a];
                let tb = &self.tracks[b];
                tb.hits
                    .cmp(&ta.hits)
                    .then_with(|| tb.age_frames.cmp(&ta.age_frames))
                    .then_with(|| tb.conf.total_cmp(&ta.conf))
            });
        }
        let boxes: Vec<[f64; 4]> = confirmed_indices
            .iter()
            .map(|&i| {
                if cfg.dedup_rank_hits_age_conf && cfg.clip_predicted_boxes {
                    clip_xyxy(self.tracks[i].xyxy, frame_wh, cfg.kalman.min_box_size)
                } else {
                    self.tracks[i].xyxy
                }
            })
            .collect();

        let n_tracks = self.tracks.len();
        self.scratch.drop_flags.resize(n_tracks, false);
        self.scratch.drop_flags.fill(false);
        let can_aabb_skip = cfg.dup_track_iou_thres > 0.0 && cfg.dup_track_nested_iou > 0.0;
        let mut any_dropped = false;
        for a_pos in 0..confirmed_indices.len() {
            let ia = confirmed_indices[a_pos];
            if self.scratch.drop_flags[ia] {
                continue;
            }
            let ba = boxes[a_pos];
            for b_pos in (a_pos + 1)..confirmed_indices.len() {
                let ib = confirmed_indices[b_pos];
                if self.scratch.drop_flags[ib] {
                    continue;
                }
                let ta = &self.tracks[ia];
                let tb = &self.tracks[ib];
                if !classes_compatible(ta.class_id, tb.class_id, cfg) {
                    continue;
                }
                let bb = boxes[b_pos];
                if can_aabb_skip
                    && (bb[0] >= ba[2] || ba[0] >= bb[2] || bb[1] >= ba[3] || ba[1] >= bb[3])
                {
                    continue;
                }
                let iou = box_iou_raw(ba, bb);
                let iomin = box_iomin_raw(ba, bb);
                let is_dup = iou >= cfg.dup_track_iou_thres
                    || (iou >= cfg.dup_track_nested_iou && iomin >= cfg.dup_track_nested_iomin);
                if !is_dup {
                    continue;
                }
                if cfg.dedup_rank_hits_age_conf {
                    self.scratch.drop_flags[ib] = true;
                    any_dropped = true;
                } else {
                    let key_a = (
                        ta.hits,
                        -(ta.time_since_update as isize),
                        -(ta.track_id.unwrap_or(0)),
                    );
                    let key_b = (
                        tb.hits,
                        -(tb.time_since_update as isize),
                        -(tb.track_id.unwrap_or(0)),
                    );
                    if key_a >= key_b {
                        self.scratch.drop_flags[ib] = true;
                        any_dropped = true;
                    } else {
                        self.scratch.drop_flags[ia] = true;
                        any_dropped = true;
                        break;
                    }
                }
            }
        }
        if any_dropped {
            let drop_flags = &self.scratch.drop_flags;
            let mut idx = 0_usize;
            self.tracks.retain(|_| {
                let keep = !drop_flags[idx];
                idx += 1;
                keep
            });
        }
    }

    fn prune_expired(&mut self) {
        let cfg = &self.config;
        let max_lost = cfg.effective_lost_buffer();
        let closed = &mut self.closed;
        self.tracks.retain(|trk| {
            if !trk.confirmed && trk.time_since_update > cfg.tentative_max_miss {
                return false;
            }
            if trk.confirmed && trk.time_since_update > max_lost {
                if let Some(tid) = trk.track_id {
                    closed.push(ClosedTrackRecord {
                        track_id: tid,
                        class_id: trk.class_id,
                        start_ts_ms: trk.start_ts_ms,
                        end_ts_ms: trk.last_ts_ms,
                        total_frames: if cfg.closed_track_confirmed_stats {
                            trk.confirmed_frames
                        } else {
                            trk.age_frames
                        },
                    });
                }
                return false;
            }
            true
        });
    }

    fn build_outputs(
        &self,
        frame_wh: Option<(i64, i64)>,
        include_coasting: bool,
    ) -> Vec<TrackOutputRecord> {
        let cfg = &self.config;
        let active: Vec<&Tracklet> = self
            .tracks
            .iter()
            .filter(|t| {
                t.confirmed
                    && t.track_id.is_some()
                    && (include_coasting || t.time_since_update == 0)
            })
            .collect();
        let m = active.len();
        if m == 0 {
            return Vec::new();
        }
        let min_sz = if cfg.clip_predicted_boxes {
            cfg.kalman.min_box_size
        } else {
            1e-3
        };
        let clipped: Vec<[f64; 4]> = active
            .iter()
            .map(|t| {
                if cfg.clip_to_frame {
                    clip_xyxy(t.xyxy, frame_wh, min_sz)
                } else {
                    t.xyxy
                }
            })
            .collect();

        let check_occlusion = cfg.compute_occlusion && cfg.occlusion_iou_threshold <= 1.0;
        let mut occluded_flags = vec![false; m];
        if check_occlusion && m >= 2 {
            if !cfg.occlusion_strict_gt && cfg.occlusion_iou_threshold <= 0.0 {
                occluded_flags.fill(true);
            } else {
                // Sort active indices by x1 for sweep-and-prune O(N log N) occlusion detection.
                let mut order: Vec<usize> = (0..m).collect();
                order.sort_by(|&a, &b| clipped[a][0].total_cmp(&clipped[b][0]));
                let thr = cfg.occlusion_iou_threshold;
                let strict_gt = cfg.occlusion_strict_gt;
                for pos_a in 0..m {
                    let i = order[pos_a];
                    let ba = clipped[i];
                    for &j in &order[(pos_a + 1)..] {
                        let bb = clipped[j];
                        if bb[0] >= ba[2] {
                            break;
                        }
                        if occluded_flags[i] && occluded_flags[j] {
                            continue;
                        }
                        if bb[1] >= ba[3] || ba[1] >= bb[3] {
                            continue;
                        }
                        let iou_val = box_iou_raw(ba, bb);
                        let hit = if strict_gt {
                            iou_val > thr
                        } else {
                            iou_val >= thr
                        };
                        if hit {
                            occluded_flags[i] = true;
                            occluded_flags[j] = true;
                        }
                    }
                }
            }
        }

        let mut outputs = Vec::with_capacity(m);
        for (i, trk) in active.iter().enumerate() {
            let b = clipped[i];
            outputs.push(TrackOutputRecord {
                track_id: trk.track_id.unwrap_or(0),
                xyxy: b,
                conf: trk.conf,
                class_id: trk.class_id,
                age_frames: trk.age_frames,
                time_since_update: trk.time_since_update,
                hits: trk.hits,
                foot_xy: [0.5 * (b[0] + b[2]), b[3]],
                is_occluded: occluded_flags[i],
            });
        }
        if !(cfg.per_class_order && !cfg.cross_class_matching) {
            outputs.sort_by_key(|o| o.track_id);
        }
        outputs
    }

    fn spawn_tracklet(&mut self, det: &DetectionInput, frame_idx: i64, ts_ms: i64) -> Tracklet {
        let confirmed = self
            .config
            .instant_confirm_conf
            .is_some_and(|thres| det.conf >= thres)
            || self.config.min_consecutive_frames <= 1;
        let tid = if confirmed || !self.config.allocate_id_on_confirm {
            Some(self.allocate_id())
        } else {
            None
        };
        let iid = self.next_internal();
        let state = initiate_kalman(det.xyxy, &self.config.kalman);
        let xyxy = state_to_xyxy(&state.mean, self.config.kalman.min_box_size);
        let conf_val = if self.config.kalman.nsa_inv_conf_var {
            det.conf.clamp(0.0, 1.0)
        } else {
            det.conf
        };
        let votes = SmallClassVotes::new_single(det.class_id, conf_val);
        let obs_xy = [
            0.5 * (det.xyxy[0] + det.xyxy[2]),
            0.5 * (det.xyxy[1] + det.xyxy[3]),
        ];
        let last_obs_state = state.clone();
        Tracklet {
            internal_id: iid,
            track_id: tid,
            state,
            xyxy,
            conf: conf_val,
            class_id: det.class_id,
            confirmed,
            hits: 1,
            age_frames: 1,
            time_since_update: 0,
            start_ts_ms: ts_ms,
            last_ts_ms: ts_ms,
            last_obs_xyxy: det.xyxy,
            last_obs_frame: frame_idx,
            last_obs_state,
            last_obs_xy: obs_xy,
            obs_history: [(frame_idx, obs_xy[0], obs_xy[1]), (0, 0.0, 0.0), (0, 0.0, 0.0)],
            obs_len: 1,
            obs_vel_xy: [0.0, 0.0],
            class_votes: votes,
            confirmed_frames: if confirmed { 1 } else { 0 },
        }
    }

    fn spawn_blocked_by_guard(
        &self,
        det: &DetectionInput,
        guard_entries: &[([f64; 4], i64)],
    ) -> bool {
        let cfg = &self.config;
        if !cfg.enable_spawn_guard || guard_entries.is_empty() {
            return false;
        }
        for &(gb, gc) in guard_entries {
            if !classes_compatible(det.class_id, gc, cfg) {
                continue;
            }
            let iou = box_iou_raw(det.xyxy, gb);
            if iou >= cfg.spawn_overlap_iou_max {
                return true;
            }
            if cfg.spawn_nested_guard && iou >= 0.35 && box_iomin_raw(det.xyxy, gb) >= 0.80 {
                return true;
            }
        }
        false
    }

    fn update_p2_per_class_deferred(
        &mut self,
        dets: &[DetectionInput],
        high_indices: &[usize],
        low_indices: &[usize],
        frame_idx: i64,
        ts_ms: i64,
        frame_wh: Option<(i64, i64)>,
    ) {
        let beta_1 = self.config.beta_1;
        let min_biou_s1 = self.config.min_biou_s1;
        let b_base = self.config.b_base;
        let min_biou_s2 = self.config.min_biou_s2;
        let stage3_max_tsu = self.config.stage3_max_tsu;
        let enable_stage4_low = self.config.enable_stage4_low;
        let min_biou_s3 = self.config.min_biou_s3;
        let enable_stage3_ext = self.config.enable_stage3_ext;
        let stage4_tentative_low_biou = self.config.stage4_tentative_low_biou;
        let cross_class_matching = self.config.cross_class_matching;
        let cross_class_min_biou = self.config.cross_class_min_biou;
        let clip_predicted_boxes = self.config.clip_predicted_boxes;
        let kalman_min_box_size = self.config.kalman.min_box_size;
        let activation_thres = self.config.activation_thres;
        let mut cid_set = BTreeSet::new();
        for t in &self.tracks {
            cid_set.insert(t.class_id);
        }
        for d in dets {
            cid_set.insert(d.class_id);
        }
        let cids: Vec<i64> = cid_set.into_iter().collect();

        self.scratch.matched_trks.resize(self.tracks.len(), false);
        self.scratch.matched_trks.fill(false);
        self.scratch.used_dets.resize(dets.len(), false);
        self.scratch.used_dets.fill(false);
        let mut unmatched_confirmed_all: Vec<usize> = Vec::new();
        let mut unmatched_high_dets_all: Vec<usize> = Vec::new();

        for cid in cids {
            let cls_trks: Vec<usize> = self
                .tracks
                .iter()
                .enumerate()
                .filter_map(|(i, t)| if t.class_id == cid { Some(i) } else { None })
                .collect();
            let cls_high: Vec<usize> = high_indices
                .iter()
                .copied()
                .filter(|&j| dets[j].class_id == cid)
                .collect();
            let cls_low: Vec<usize> = low_indices
                .iter()
                .copied()
                .filter(|&j| dets[j].class_id == cid)
                .collect();

            let confirmed_active: Vec<usize> = cls_trks
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].confirmed && self.tracks[i].time_since_update == 1)
                .collect();
            let confirmed_lost: Vec<usize> = cls_trks
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].confirmed && self.tracks[i].time_since_update > 1)
                .collect();
            let tentative_trks: Vec<usize> = cls_trks
                .iter()
                .copied()
                .filter(|&i| !self.tracks[i].confirmed)
                .collect();

            // Stage 1 (flat beta_1)
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &confirmed_active,
                &cls_high,
                dets,
                beta_1,
                min_biou_s1,
                frame_wh,
                false,
                false,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
            }

            // Stage 2 (perspective b_base + direction gate)
            let rem_high: Vec<usize> = cls_high
                .iter()
                .copied()
                .filter(|&j| !self.scratch.used_dets[j])
                .collect();
            let mut s2_tracks: Vec<usize> = confirmed_active
                .iter()
                .copied()
                .filter(|&i| !self.scratch.matched_trks[i])
                .collect();
            s2_tracks.extend(confirmed_lost.iter().copied());
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &s2_tracks,
                &rem_high,
                dets,
                b_base,
                min_biou_s2,
                frame_wh,
                true,
                true,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
            }

            // Stage 3a & 3a-ext against low_dets
            let rem_s2_trks: Vec<usize> = s2_tracks
                .iter()
                .copied()
                .filter(|&i| !self.scratch.matched_trks[i])
                .collect();
            let s3_recent: Vec<usize> = rem_s2_trks
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].time_since_update <= 2)
                .collect();
            let s3_ext: Vec<usize> = rem_s2_trks
                .iter()
                .copied()
                .filter(|&i| {
                    let tsu = self.tracks[i].time_since_update;
                    tsu > 2 && tsu <= stage3_max_tsu
                })
                .collect();
            let still_lost: Vec<usize> = rem_s2_trks
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].time_since_update > stage3_max_tsu)
                .collect();

            if enable_stage4_low && !s3_recent.is_empty() && !cls_low.is_empty() {
                Self::match_stage_with_scratch(
                    &self.tracks,
                    &self.config,
                    &mut self.scratch,
                    &s3_recent,
                    &cls_low,
                    dets,
                    b_base,
                    min_biou_s3,
                    frame_wh,
                    true,
                    true,
                );
                for &(ti, dj) in &self.scratch.stage_pairs {
                    Self::apply_match_on(
                        &self.config,
                        &mut self.tracks,
                        &mut self.next_track_id,
                        ti,
                        &dets[dj],
                        frame_idx,
                        ts_ms,
                        true,
                    );
                    self.scratch.matched_trks[ti] = true;
                    self.scratch.used_dets[dj] = true;
                }
            }

            let rem_low: Vec<usize> = cls_low
                .iter()
                .copied()
                .filter(|&j| !self.scratch.used_dets[j])
                .collect();
            if enable_stage3_ext
                && enable_stage4_low
                && !s3_ext.is_empty()
                && !rem_low.is_empty()
            {
                Self::match_stage_with_scratch(
                    &self.tracks,
                    &self.config,
                    &mut self.scratch,
                    &s3_ext,
                    &rem_low,
                    dets,
                    b_base,
                    min_biou_s3.max(0.25),
                    frame_wh,
                    true,
                    true,
                );
                for &(ti, dj) in &self.scratch.stage_pairs {
                    Self::apply_match_on(
                        &self.config,
                        &mut self.tracks,
                        &mut self.next_track_id,
                        ti,
                        &dets[dj],
                        frame_idx,
                        ts_ms,
                        true,
                    );
                    self.scratch.matched_trks[ti] = true;
                    self.scratch.used_dets[dj] = true;
                }
            }

            unmatched_confirmed_all.extend(
                s3_recent
                    .into_iter()
                    .filter(|&i| !self.scratch.matched_trks[i]),
            );
            unmatched_confirmed_all
                .extend(s3_ext.into_iter().filter(|&i| !self.scratch.matched_trks[i]));
            unmatched_confirmed_all.extend(still_lost);

            // Stage 4 (tentative vs remaining high)
            let rem_high: Vec<usize> = cls_high
                .iter()
                .copied()
                .filter(|&j| !self.scratch.used_dets[j])
                .collect();
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &tentative_trks,
                &rem_high,
                dets,
                beta_1,
                min_biou_s1,
                frame_wh,
                false,
                false,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
            }

            // Stage 4b (tentative vs remaining low, count_hit=false)
            let rem_tent: Vec<usize> = tentative_trks
                .iter()
                .copied()
                .filter(|&i| !self.scratch.matched_trks[i])
                .collect();
            let rem_low: Vec<usize> = cls_low
                .iter()
                .copied()
                .filter(|&j| !self.scratch.used_dets[j])
                .collect();
            if let Some(s4b_biou) = stage4_tentative_low_biou {
                if !rem_tent.is_empty() && !rem_low.is_empty() {
                    Self::match_stage_with_scratch(
                        &self.tracks,
                        &self.config,
                        &mut self.scratch,
                        &rem_tent,
                        &rem_low,
                        dets,
                        beta_1,
                        min_biou_s3.max(s4b_biou),
                        frame_wh,
                        false,
                        false,
                    );
                    for &(ti, dj) in &self.scratch.stage_pairs {
                        Self::apply_match_on(
                            &self.config,
                            &mut self.tracks,
                            &mut self.next_track_id,
                            ti,
                            &dets[dj],
                            frame_idx,
                            ts_ms,
                            false,
                        );
                        self.scratch.matched_trks[ti] = true;
                        self.scratch.used_dets[dj] = true;
                    }
                }
            }

            unmatched_high_dets_all.extend(
                cls_high
                    .into_iter()
                    .filter(|&j| !self.scratch.used_dets[j]),
            );
        }

        // Stage 3b: deferred cross-class compatible recovery
        if cross_class_matching
            && !unmatched_confirmed_all.is_empty()
            && !unmatched_high_dets_all.is_empty()
        {
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &unmatched_confirmed_all,
                &unmatched_high_dets_all,
                dets,
                b_base,
                min_biou_s2.max(cross_class_min_biou),
                frame_wh,
                true,
                true,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
            }
        }

        self.prune_expired();
        self.suppress_duplicates(frame_wh);

        let mut guard_entries: Vec<([f64; 4], i64)> = self
            .tracks
            .iter()
            .filter(|t| t.confirmed && t.time_since_update == 0)
            .map(|t| {
                let b = if clip_predicted_boxes {
                    clip_xyxy(t.xyxy, frame_wh, kalman_min_box_size)
                } else {
                    t.xyxy
                };
                (b, t.class_id)
            })
            .collect();

        for dj in unmatched_high_dets_all {
            if self.scratch.used_dets[dj] {
                continue;
            }
            let det = &dets[dj];
            if det.conf < activation_thres {
                continue;
            }
            if self.spawn_blocked_by_guard(det, &guard_entries) {
                continue;
            }
            let spawned = self.spawn_tracklet(det, frame_idx, ts_ms);
            self.tracks.push(spawned);
            guard_entries.push((det.xyxy, det.class_id));
        }
    }

    fn update_per_class(
        &mut self,
        dets: &[DetectionInput],
        high_indices: &[usize],
        low_indices: &[usize],
        frame_idx: i64,
        ts_ms: i64,
    ) {
        let mut cid_set = BTreeSet::new();
        for t in &self.tracks {
            cid_set.insert(t.class_id);
        }
        for d in dets {
            cid_set.insert(d.class_id);
        }
        let cids: Vec<i64> = cid_set.into_iter().collect();
        let s4_min_biou = self.config.min_biou_low.unwrap_or(self.config.min_biou_s1);
        let tent_beta = self.config.tentative_beta.unwrap_or(0.0);

        let mut ordered_indices: Vec<usize> = Vec::new();
        let mut spawned_by_cid: Vec<(usize, Tracklet)> = Vec::new();

        self.scratch.matched_trks.resize(self.tracks.len(), false);
        self.scratch.matched_trks.fill(false);
        self.scratch.used_dets.resize(dets.len(), false);
        self.scratch.used_dets.fill(false);

        for cid in cids {
            let cls_trks: Vec<usize> = self
                .tracks
                .iter()
                .enumerate()
                .filter_map(|(i, t)| if t.class_id == cid { Some(i) } else { None })
                .collect();
            let cls_high: Vec<usize> = high_indices
                .iter()
                .copied()
                .filter(|&j| dets[j].class_id == cid)
                .collect();
            let cls_low: Vec<usize> = low_indices
                .iter()
                .copied()
                .filter(|&j| dets[j].class_id == cid)
                .collect();

            let confirmed_active: Vec<usize> = cls_trks
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].confirmed && self.tracks[i].time_since_update == 1)
                .collect();
            let confirmed_lost: Vec<usize> = cls_trks
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].confirmed && self.tracks[i].time_since_update > 1)
                .collect();
            let tentative_trks: Vec<usize> = cls_trks
                .iter()
                .copied()
                .filter(|&i| !self.tracks[i].confirmed)
                .collect();

            let mut matched_order: Vec<usize> = Vec::new();

            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &confirmed_active,
                &cls_high,
                dets,
                self.config.beta_1,
                self.config.min_biou_s1,
                None,
                true,
                true,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
                matched_order.push(ti);
            }

            let rem_high: Vec<usize> = cls_high
                .iter()
                .copied()
                .filter(|&j| !self.scratch.used_dets[j])
                .collect();
            let mut stage2_trks: Vec<usize> = confirmed_active
                .iter()
                .copied()
                .filter(|&i| !self.scratch.matched_trks[i])
                .collect();
            stage2_trks.extend(confirmed_lost.iter().copied());
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &stage2_trks,
                &rem_high,
                dets,
                self.config.b_base,
                self.config.min_biou_s2,
                None,
                true,
                true,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
                matched_order.push(ti);
            }

            if self.config.enable_stage3_ext {
                let rem_high: Vec<usize> = cls_high
                    .iter()
                    .copied()
                    .filter(|&j| !self.scratch.used_dets[j])
                    .collect();
                let stage3_trks: Vec<usize> = confirmed_lost
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !self.scratch.matched_trks[i]
                            && self.tracks[i].time_since_update <= self.config.stage3_max_tsu
                    })
                    .collect();
                Self::match_stage_with_scratch(
                    &self.tracks,
                    &self.config,
                    &mut self.scratch,
                    &stage3_trks,
                    &rem_high,
                    dets,
                    2.0 * self.config.b_base,
                    self.config.min_biou_s3,
                    None,
                    true,
                    true,
                );
                for &(ti, dj) in &self.scratch.stage_pairs {
                    Self::apply_match_on(
                        &self.config,
                        &mut self.tracks,
                        &mut self.next_track_id,
                        ti,
                        &dets[dj],
                        frame_idx,
                        ts_ms,
                        true,
                    );
                    self.scratch.matched_trks[ti] = true;
                    self.scratch.used_dets[dj] = true;
                    matched_order.push(ti);
                }
            }

            if self.config.enable_stage4_low && !cls_low.is_empty() {
                let mut stage4_trks: Vec<usize> = confirmed_active
                    .iter()
                    .copied()
                    .filter(|&i| !self.scratch.matched_trks[i])
                    .collect();
                if self.config.stage4_low_include_lost {
                    stage4_trks.extend(
                        confirmed_lost
                            .iter()
                            .copied()
                            .filter(|&i| !self.scratch.matched_trks[i]),
                    );
                }
                Self::match_stage_with_scratch(
                    &self.tracks,
                    &self.config,
                    &mut self.scratch,
                    &stage4_trks,
                    &cls_low,
                    dets,
                    self.config.beta_1,
                    s4_min_biou,
                    None,
                    true,
                    true,
                );
                for &(ti, dj) in &self.scratch.stage_pairs {
                    Self::apply_match_on(
                        &self.config,
                        &mut self.tracks,
                        &mut self.next_track_id,
                        ti,
                        &dets[dj],
                        frame_idx,
                        ts_ms,
                        true,
                    );
                    self.scratch.matched_trks[ti] = true;
                    self.scratch.used_dets[dj] = true;
                    matched_order.push(ti);
                }
            }

            let rem_high: Vec<usize> = cls_high
                .iter()
                .copied()
                .filter(|&j| !self.scratch.used_dets[j])
                .collect();
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &tentative_trks,
                &rem_high,
                dets,
                tent_beta,
                self.config.tentative_iou_threshold,
                None,
                true,
                true,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
                matched_order.push(ti);
            }

            let matched_count_start = ordered_indices.len();
            ordered_indices.extend(matched_order.iter().copied());
            for &ti in confirmed_active
                .iter()
                .chain(confirmed_lost.iter())
                .chain(tentative_trks.iter())
            {
                if !self.scratch.matched_trks[ti] {
                    ordered_indices.push(ti);
                }
            }

            let mut active_boxes_for_guard: Vec<[f64; 4]> = ordered_indices[matched_count_start..]
                .iter()
                .filter(|&&ti| self.tracks[ti].confirmed && self.tracks[ti].time_since_update == 0)
                .map(|&ti| self.tracks[ti].xyxy)
                .collect();

            for dj in cls_high {
                if self.scratch.used_dets[dj] {
                    continue;
                }
                let det = &dets[dj];
                if det.conf < self.config.activation_thres {
                    continue;
                }
                if self.config.enable_spawn_guard && !active_boxes_for_guard.is_empty() {
                    let max_iou = active_boxes_for_guard
                        .iter()
                        .map(|&b| box_iou_raw(det.xyxy, b))
                        .fold(0.0_f64, f64::max);
                    if max_iou >= self.config.spawn_overlap_iou_max {
                        continue;
                    }
                }
                let spawned = self.spawn_tracklet(det, frame_idx, ts_ms);
                if spawned.confirmed {
                    active_boxes_for_guard.push(det.xyxy);
                }
                spawned_by_cid.push((ordered_indices.len(), spawned));
            }
        }

        let mut ordered_tracks: Vec<Tracklet> =
            Vec::with_capacity(ordered_indices.len() + spawned_by_cid.len());
        let mut drained: Vec<Option<Tracklet>> = self.tracks.drain(..).map(Some).collect();
        let mut spawn_pos = 0_usize;
        for (pos, &orig_idx) in ordered_indices.iter().enumerate() {
            while spawn_pos < spawned_by_cid.len() && spawned_by_cid[spawn_pos].0 == pos {
                ordered_tracks.push(spawned_by_cid[spawn_pos].1.clone());
                spawn_pos += 1;
            }
            if let Some(trk) = drained[orig_idx].take() {
                ordered_tracks.push(trk);
            }
        }
        while spawn_pos < spawned_by_cid.len() {
            ordered_tracks.push(spawned_by_cid[spawn_pos].1.clone());
            spawn_pos += 1;
        }
        self.tracks = ordered_tracks;
    }

    pub fn update(
        &mut self,
        raw_dets: Vec<DetectionInput>,
        frame_idx: i64,
        ts_ms: i64,
        frame_wh: Option<(i64, i64)>,
        affine_warp: Option<[[f64; 3]; 2]>,
    ) -> Result<Vec<TrackOutputRecord>, String> {
        let mut dets = Vec::with_capacity(raw_dets.len());
        for (idx, d) in raw_dets.into_iter().enumerate() {
            if !d.xyxy.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "CV_TRACK_001: Detection[{idx}] xyxy contains NaN/Inf"
                ));
            }
            if !d.conf.is_finite() || d.conf < 0.0 {
                return Err(format!("CV_TRACK_001: Detection[{idx}] conf invalid"));
            }
            if d.xyxy[2] <= d.xyxy[0] || d.xyxy[3] <= d.xyxy[1] {
                if !self.config.degenerate_skip {
                    return Err(format!("CV_TRACK_001: Detection[{idx}] degenerate box"));
                }
                continue;
            }
            dets.push(d);
        }

        self.apply_cmc_and_predict(affine_warp.as_ref(), true, frame_wh);

        let high_floor = if self.config.match_high_uses_activation_floor {
            self.config.high_conf.min(self.config.activation_thres)
        } else {
            self.config.high_conf
        };
        let high_indices: Vec<usize> = dets
            .iter()
            .enumerate()
            .filter_map(|(i, d)| if d.conf >= high_floor { Some(i) } else { None })
            .collect();
        let low_indices: Vec<usize> = dets
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                if d.conf >= self.config.conf_low && d.conf < high_floor {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();

        if self.config.p2_per_class_deferred {
            self.update_p2_per_class_deferred(
                &dets,
                &high_indices,
                &low_indices,
                frame_idx,
                ts_ms,
                frame_wh,
            );
            return Ok(self.build_outputs(frame_wh, false));
        }

        if self.config.per_class_order && !self.config.cross_class_matching {
            self.update_per_class(&dets, &high_indices, &low_indices, frame_idx, ts_ms);
            self.suppress_duplicates(frame_wh);
            self.prune_expired();
            return Ok(self.build_outputs(frame_wh, false));
        }

        self.scratch.used_dets.resize(dets.len(), false);
        self.scratch.used_dets.fill(false);
        self.scratch.matched_trks.resize(self.tracks.len(), false);
        self.scratch.matched_trks.fill(false);

        let mut confirmed_active: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                if t.confirmed && t.time_since_update == 1 {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        confirmed_active.sort_by_key(|&i| self.tracks[i].track_id.unwrap_or(0));

        let mut confirmed_lost: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                if t.confirmed && t.time_since_update > 1 {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        confirmed_lost.sort_by_key(|&i| self.tracks[i].track_id.unwrap_or(0));

        // Stage 1
        Self::match_stage_with_scratch(
            &self.tracks,
            &self.config,
            &mut self.scratch,
            &confirmed_active,
            &high_indices,
            &dets,
            self.config.beta_1,
            self.config.min_biou_s1,
            frame_wh,
            true,
            true,
        );
        for &(ti, dj) in &self.scratch.stage_pairs {
            Self::apply_match_on(
                &self.config,
                &mut self.tracks,
                &mut self.next_track_id,
                ti,
                &dets[dj],
                frame_idx,
                ts_ms,
                true,
            );
            self.scratch.matched_trks[ti] = true;
            self.scratch.used_dets[dj] = true;
        }

        // Stage 2
        let rem_high: Vec<usize> = high_indices
            .iter()
            .copied()
            .filter(|&j| !self.scratch.used_dets[j])
            .collect();
        let mut stage2_trks: Vec<usize> = confirmed_active
            .iter()
            .copied()
            .filter(|&i| !self.scratch.matched_trks[i])
            .collect();
        stage2_trks.extend(confirmed_lost.iter().copied());
        Self::match_stage_with_scratch(
            &self.tracks,
            &self.config,
            &mut self.scratch,
            &stage2_trks,
            &rem_high,
            &dets,
            self.config.b_base,
            self.config.min_biou_s2,
            frame_wh,
            true,
            true,
        );
        for &(ti, dj) in &self.scratch.stage_pairs {
            Self::apply_match_on(
                &self.config,
                &mut self.tracks,
                &mut self.next_track_id,
                ti,
                &dets[dj],
                frame_idx,
                ts_ms,
                true,
            );
            self.scratch.matched_trks[ti] = true;
            self.scratch.used_dets[dj] = true;
        }

        // Stage 3
        if self.config.enable_stage3_ext {
            let rem_high: Vec<usize> = high_indices
                .iter()
                .copied()
                .filter(|&j| !self.scratch.used_dets[j])
                .collect();
            let stage3_trks: Vec<usize> = confirmed_lost
                .iter()
                .copied()
                .filter(|&i| {
                    !self.scratch.matched_trks[i]
                        && self.tracks[i].time_since_update <= self.config.stage3_max_tsu
                })
                .collect();
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &stage3_trks,
                &rem_high,
                &dets,
                2.0 * self.config.b_base,
                self.config.min_biou_s3,
                frame_wh,
                true,
                true,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
            }
        }

        // Stage 4
        if self.config.enable_stage4_low && !low_indices.is_empty() {
            let s4_min_biou = self.config.min_biou_low.unwrap_or(self.config.min_biou_s1);
            let mut stage4_trks: Vec<usize> = confirmed_active
                .iter()
                .copied()
                .filter(|&i| !self.scratch.matched_trks[i])
                .collect();
            if self.config.stage4_low_include_lost {
                stage4_trks.extend(
                    confirmed_lost
                        .iter()
                        .copied()
                        .filter(|&i| !self.scratch.matched_trks[i]),
                );
            }
            Self::match_stage_with_scratch(
                &self.tracks,
                &self.config,
                &mut self.scratch,
                &stage4_trks,
                &low_indices,
                &dets,
                self.config.beta_1,
                s4_min_biou,
                frame_wh,
                true,
                true,
            );
            for &(ti, dj) in &self.scratch.stage_pairs {
                Self::apply_match_on(
                    &self.config,
                    &mut self.tracks,
                    &mut self.next_track_id,
                    ti,
                    &dets[dj],
                    frame_idx,
                    ts_ms,
                    true,
                );
                self.scratch.matched_trks[ti] = true;
                self.scratch.used_dets[dj] = true;
            }
        }

        // Tentative matching
        let rem_high: Vec<usize> = high_indices
            .iter()
            .copied()
            .filter(|&j| !self.scratch.used_dets[j])
            .collect();
        let mut tentative_trks: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| if !t.confirmed { Some(i) } else { None })
            .collect();
        tentative_trks.sort_by_key(|&i| self.tracks[i].internal_id);
        let tent_beta = self.config.tentative_beta.unwrap_or(0.0);
        Self::match_stage_with_scratch(
            &self.tracks,
            &self.config,
            &mut self.scratch,
            &tentative_trks,
            &rem_high,
            &dets,
            tent_beta,
            self.config.tentative_iou_threshold,
            frame_wh,
            true,
            true,
        );
        for &(ti, dj) in &self.scratch.stage_pairs {
            Self::apply_match_on(
                &self.config,
                &mut self.tracks,
                &mut self.next_track_id,
                ti,
                &dets[dj],
                frame_idx,
                ts_ms,
                true,
            );
            self.scratch.matched_trks[ti] = true;
            self.scratch.used_dets[dj] = true;
        }

        // Spawn
        let mut active_boxes_for_guard: Vec<[f64; 4]> = self
            .tracks
            .iter()
            .filter(|t| t.confirmed && t.time_since_update == 0)
            .map(|t| t.xyxy)
            .collect();

        for dj in high_indices {
            if self.scratch.used_dets[dj] {
                continue;
            }
            let det = &dets[dj];
            if det.conf < self.config.activation_thres {
                continue;
            }
            if self.config.enable_spawn_guard && !active_boxes_for_guard.is_empty() {
                let max_iou = active_boxes_for_guard
                    .iter()
                    .map(|&b| box_iou_raw(det.xyxy, b))
                    .fold(0.0_f64, f64::max);
                if max_iou >= self.config.spawn_overlap_iou_max {
                    continue;
                }
            }
            let spawned = self.spawn_tracklet(det, frame_idx, ts_ms);
            if spawned.confirmed {
                active_boxes_for_guard.push(det.xyxy);
            }
            self.tracks.push(spawned);
        }

        self.suppress_duplicates(frame_wh);
        self.prune_expired();
        Ok(self.build_outputs(frame_wh, false))
    }

    pub fn predict_only(
        &mut self,
        _frame_idx: i64,
        _ts_ms: i64,
        frame_wh: Option<(i64, i64)>,
        is_stride_skip: bool,
        affine_warp: Option<[[f64; 3]; 2]>,
    ) -> Vec<TrackOutputRecord> {
        self.apply_cmc_and_predict(affine_warp.as_ref(), !is_stride_skip, frame_wh);
        if !is_stride_skip {
            self.prune_expired();
        }
        let include_coasting = !is_stride_skip && self.config.emit_coasting_on_predict_only;
        self.build_outputs(frame_wh, include_coasting)
    }

    pub fn pop_closed_tracks(&mut self) -> Vec<ClosedTrackRecord> {
        let mut out = std::mem::take(&mut self.closed);
        if self.config.closed_track_confirmed_stats {
            out.sort_by_key(|c| c.track_id);
        }
        out
    }

    pub fn flush_closed(&mut self) -> Vec<ClosedTrackRecord> {
        let closed_stats = self.config.closed_track_confirmed_stats;
        for trk in self.tracks.drain(..) {
            if trk.confirmed {
                if let Some(tid) = trk.track_id {
                    self.closed.push(ClosedTrackRecord {
                        track_id: tid,
                        class_id: trk.class_id,
                        start_ts_ms: trk.start_ts_ms,
                        end_ts_ms: trk.last_ts_ms,
                        total_frames: if closed_stats {
                            trk.confirmed_frames
                        } else {
                            trk.age_frames
                        },
                    });
                }
            }
        }
        self.pop_closed_tracks()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arbitrary_class_id_and_flush_closed() {
        let mut trk = RustUnifiedTracker::new(TrackerConfig::default());
        let out = trk
            .update(
                vec![DetectionInput {
                    xyxy: [10.0, 20.0, 60.0, 90.0],
                    conf: 0.9,
                    class_id: 42,
                }],
                0,
                1000,
                Some((1280, 720)),
                None,
            )
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].class_id, 42);
        let closed = trk.flush_closed();
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].class_id, 42);
    }

    #[test]
    fn test_compute_occlusion_false_and_oru_require_lost() {
        let cfg = TrackerConfig {
            compute_occlusion: false,
            enable_oru: true,
            oru_obs_anchor_interp: true,
            oru_require_lost: true,
            instant_confirm_conf: Some(0.5),
            ..TrackerConfig::default()
        };
        let mut trk = RustUnifiedTracker::new(cfg);
        let dets = vec![
            DetectionInput {
                xyxy: [10.0, 20.0, 60.0, 90.0],
                conf: 0.9,
                class_id: 0,
            },
            DetectionInput {
                xyxy: [22.0, 20.0, 72.0, 90.0],
                conf: 0.9,
                class_id: 0,
            },
        ];
        let out0 = trk
            .update(dets.clone(), 0, 0, Some((1280, 720)), None)
            .unwrap();
        assert_eq!(out0.len(), 2);
        assert!(!out0[0].is_occluded);
        assert!(!out0[1].is_occluded);
        let skip = trk.predict_only(1, 33, Some((1280, 720)), true, None);
        assert_eq!(skip.len(), 2);
        let dets2 = vec![
            DetectionInput {
                xyxy: [18.0, 20.0, 68.0, 90.0],
                conf: 0.9,
                class_id: 0,
            },
            DetectionInput {
                xyxy: [30.0, 20.0, 80.0, 90.0],
                conf: 0.9,
                class_id: 0,
            },
        ];
        let out2 = trk.update(dets2, 2, 66, Some((1280, 720)), None).unwrap();
        assert_eq!(out2.len(), 2);
        assert!(!out2[0].is_occluded);
    }
}
