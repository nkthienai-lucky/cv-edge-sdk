//! Taxonomy-agnostic UnifiedTracker matching PythonUnifiedTracker to <= 1e-9.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::cbiou::{box_iomin_raw, box_iou_raw, compute_biou_matrix};
use crate::kalman::{
    initiate_kalman, predict_kalman, state_to_xyxy, update_kalman, warp_kalman_state, KalmanConfig,
    KalmanState,
};
use crate::lsap::linear_match;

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
    pub y_horizon: f64,
    pub y_near: f64,
    pub ocm_weight: f64,
    pub lost_vel_damping: f64,
    pub enable_oru: bool,
    pub direction_gate_enabled: bool,
    pub min_direction_speed_px: f64,
    pub cos_thres: f64,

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
    pub occlusion_strict_gt: bool,
    pub closed_track_confirmed_stats: bool,
    pub min_lost_buffer_frames: usize,
    pub per_class_order: bool,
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
            y_horizon: 0.0,
            y_near: 1080.0,
            ocm_weight: 0.0,
            lost_vel_damping: 0.85,
            enable_oru: false,
            direction_gate_enabled: false,
            min_direction_speed_px: 2.0,
            cos_thres: -0.5,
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
            occlusion_strict_gt: false,
            closed_track_confirmed_stats: false,
            min_lost_buffer_frames: 0,
            per_class_order: false,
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
    class_votes: BTreeMap<i64, f64>,
    confirmed_frames: usize,
}

fn perspective_scale(yc: f64, cfg: &TrackerConfig) -> f64 {
    if !cfg.perspective_enabled {
        return 1.0;
    }
    let denom = (cfg.y_near - cfg.y_horizon).max(1.0);
    let t = ((yc - cfg.y_horizon) / denom).clamp(0.0, 1.0);
    0.5 + 0.5 * t
}

fn clip_xyxy(xyxy: [f64; 4], frame_wh: Option<(i64, i64)>) -> [f64; 4] {
    let Some((w, h)) = frame_wh else {
        return xyxy;
    };
    let fw = w as f64;
    let fh = h as f64;
    let x1 = xyxy[0].max(0.0).min(fw);
    let y1 = xyxy[1].max(0.0).min(fh);
    let mut x2 = xyxy[2].max(0.0).min(fw);
    let mut y2 = xyxy[3].max(0.0).min(fh);
    if x2 <= x1 {
        x2 = (x1 + 1e-3).min(fw);
    }
    if y2 <= y1 {
        y2 = (y1 + 1e-3).min(fh);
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
}

impl RustUnifiedTracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            tracks: Vec::new(),
            closed: Vec::new(),
            next_track_id: 1,
            next_internal_id: 1,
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

    fn predict_all(&mut self, increment_tsu: bool) {
        let min_box = self.config.kalman.min_box_size;
        for trk in &mut self.tracks {
            trk.age_frames += 1;
            if increment_tsu {
                trk.time_since_update += 1;
            }
            let is_lost = trk.time_since_update > 1;
            let mut pred_cfg = self.config.kalman.clone();
            if is_lost && self.config.lost_vel_damping != pred_cfg.coasting_velocity_damping {
                pred_cfg.coasting_velocity_damping = self.config.lost_vel_damping;
            }
            trk.state = predict_kalman(&trk.state, &pred_cfg, is_lost);
            trk.xyxy = state_to_xyxy(&trk.state.mean, min_box);
        }
    }

    fn apply_cmc_and_predict(
        &mut self,
        affine_warp: Option<&[[f64; 3]; 2]>,
        increment_tsu: bool,
    ) {
        if self.config.cmc_after_predict {
            self.predict_all(increment_tsu);
            self.warp_all(affine_warp);
        } else {
            self.warp_all(affine_warp);
            self.predict_all(increment_tsu);
        }
    }

    fn match_stage(
        &self,
        trk_indices: &[usize],
        det_indices: &[usize],
        dets: &[DetectionInput],
        base_beta: f64,
        min_biou: f64,
    ) -> Vec<(usize, usize)> {
        if trk_indices.is_empty() || det_indices.is_empty() {
            return Vec::new();
        }
        let cfg = &self.config;
        let trk_boxes: Vec<[f64; 4]> = trk_indices.iter().map(|&i| self.tracks[i].xyxy).collect();
        let det_boxes: Vec<[f64; 4]> = det_indices.iter().map(|&j| dets[j].xyxy).collect();

        let (beta_a, beta_b): (Vec<f64>, Vec<f64>) = if cfg.perspective_enabled {
            (
                trk_boxes
                    .iter()
                    .map(|b| base_beta * perspective_scale(0.5 * (b[1] + b[3]), cfg))
                    .collect(),
                det_boxes
                    .iter()
                    .map(|b| base_beta * perspective_scale(0.5 * (b[1] + b[3]), cfg))
                    .collect(),
            )
        } else {
            (
                vec![base_beta; trk_boxes.len()],
                vec![base_beta; det_boxes.len()],
            )
        };

        let biou = compute_biou_matrix(&trk_boxes, &det_boxes, &beta_a, &beta_b);
        let n_t = trk_indices.len();
        let n_d = det_indices.len();
        let mut cost = vec![vec![1e6_f64; n_d]; n_t];

        for (r, &ti) in trk_indices.iter().enumerate() {
            let trk = &self.tracks[ti];
            let [tx1, ty1, tx2, ty2] = trk.xyxy;
            let t_area = (tx2 - tx1).max(1e-3) * (ty2 - ty1).max(1e-3);
            let vx = trk.state.mean[4];
            let vy = trk.state.mean[5];
            let speed = vx.hypot(vy);
            let txc = 0.5 * (tx1 + tx2);
            let tyc = 0.5 * (ty1 + ty2);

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
                let sim = biou[r][c];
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

                if cfg.direction_gate_enabled
                    && speed >= cfg.min_direction_speed_px
                    && disp_norm > 1e-6
                {
                    let cos_v = (vx * disp_x + vy * disp_y) / (speed * disp_norm);
                    if cos_v < cfg.cos_thres {
                        continue;
                    }
                }

                let mut ocm_cost = 0.0;
                if cfg.ocm_weight > 0.0 && speed > 1e-6 && disp_norm > 1e-6 {
                    let cos_v = ((vx * disp_x + vy * disp_y) / (speed * disp_norm)).clamp(-1.0, 1.0);
                    ocm_cost = cfg.ocm_weight * (1.0 - cos_v);
                }

                cost[r][c] = (1.0 - sim) + ocm_cost;
            }
        }

        linear_match(&cost, 1.0 + 2.0 * cfg.ocm_weight)
            .into_iter()
            .map(|(r, c)| (trk_indices[r], det_indices[c]))
            .collect()
    }

    fn apply_match(&mut self, trk_idx: usize, det: &DetectionInput, frame_idx: i64, ts_ms: i64) {
        let cfg = &self.config;
        let was_lost = self.tracks[trk_idx].time_since_update > 1;
        let gap = frame_idx - self.tracks[trk_idx].last_obs_frame;
        if cfg.enable_oru && was_lost && gap > 1 {
            let [ox1, oy1, ox2, oy2] = self.tracks[trk_idx].last_obs_xyxy;
            let [dx1, dy1, dx2, dy2] = det.xyxy;
            let alpha = ((gap - 1) as f64) / (gap as f64);
            let interp = [
                ox1 + alpha * (dx1 - ox1),
                oy1 + alpha * (dy1 - oy1),
                ox2 + alpha * (dx2 - ox2),
                oy2 + alpha * (dy2 - oy2),
            ];
            self.tracks[trk_idx].state =
                update_kalman(&self.tracks[trk_idx].state, interp, det.conf * 0.5, &cfg.kalman);
        }

        let conf_val = if cfg.kalman.nsa_inv_conf_var {
            det.conf.clamp(0.0, 1.0)
        } else {
            det.conf
        };
        let min_box = cfg.kalman.min_box_size;
        let closed_stats = cfg.closed_track_confirmed_stats;
        self.tracks[trk_idx].state =
            update_kalman(&self.tracks[trk_idx].state, det.xyxy, conf_val, &cfg.kalman);
        self.tracks[trk_idx].xyxy = state_to_xyxy(&self.tracks[trk_idx].state.mean, min_box);
        self.tracks[trk_idx].conf = conf_val;
        self.tracks[trk_idx].hits += 1;
        self.tracks[trk_idx].time_since_update = 0;
        self.tracks[trk_idx].last_obs_xyxy = det.xyxy;
        self.tracks[trk_idx].last_obs_frame = frame_idx;

        if cfg.enable_class_voting {
            let votes = &mut self.tracks[trk_idx].class_votes;
            let entry = votes.entry(det.class_id).or_insert(0.0);
            *entry += conf_val;

            let mut best_cls = det.class_id;
            let mut best_score = f64::NEG_INFINITY;
            for (&cid, &score) in votes.iter() {
                // BTreeMap iterates cid ascending, so strict `score > best_score` breaks ties by lowest cid.
                if score > best_score {
                    best_score = score;
                    best_cls = cid;
                }
            }
            self.tracks[trk_idx].class_id = best_cls;
        } else {
            self.tracks[trk_idx].class_id = det.class_id;
        }

        let fast_hit = cfg
            .fast_confirm_conf
            .is_some_and(|thres| det.conf >= thres);
        let need_confirm_id = !self.tracks[trk_idx].confirmed
            && (self.tracks[trk_idx].hits >= cfg.min_consecutive_frames || fast_hit);
        if need_confirm_id {
            self.tracks[trk_idx].confirmed = true;
            if self.tracks[trk_idx].track_id.is_none() {
                let tid = self.allocate_id();
                self.tracks[trk_idx].track_id = Some(tid);
            }
            if closed_stats {
                self.tracks[trk_idx].start_ts_ms = ts_ms;
                self.tracks[trk_idx].last_ts_ms = ts_ms;
                self.tracks[trk_idx].confirmed_frames = 1;
            } else {
                self.tracks[trk_idx].last_ts_ms = ts_ms;
                self.tracks[trk_idx].confirmed_frames += 1;
            }
        } else {
            if self.tracks[trk_idx].confirmed {
                self.tracks[trk_idx].confirmed_frames += 1;
            }
            self.tracks[trk_idx].last_ts_ms = if closed_stats {
                self.tracks[trk_idx].last_ts_ms.max(ts_ms)
            } else {
                ts_ms
            };
        }
    }

    fn suppress_duplicates(&mut self) {
        let cfg = &self.config;
        if !cfg.enable_dup_suppression || self.tracks.len() < 2 {
            return;
        }
        let confirmed_indices: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| if t.confirmed { Some(i) } else { None })
            .collect();
        if confirmed_indices.len() < 2 {
            return;
        }
        let mut drop_set = BTreeSet::new();
        for a_pos in 0..confirmed_indices.len() {
            let ia = confirmed_indices[a_pos];
            if drop_set.contains(&ia) {
                continue;
            }
            for &ib in &confirmed_indices[(a_pos + 1)..] {
                if drop_set.contains(&ib) {
                    continue;
                }
                let ta = &self.tracks[ia];
                let tb = &self.tracks[ib];
                if !classes_compatible(ta.class_id, tb.class_id, cfg) {
                    continue;
                }
                let iou = box_iou_raw(ta.xyxy, tb.xyxy);
                let iomin = box_iomin_raw(ta.xyxy, tb.xyxy);
                let is_dup = iou >= cfg.dup_track_iou_thres
                    || (iou >= cfg.dup_track_nested_iou && iomin >= cfg.dup_track_nested_iomin);
                if !is_dup {
                    continue;
                }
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
                    drop_set.insert(ib);
                } else {
                    drop_set.insert(ia);
                    break;
                }
            }
        }
        if !drop_set.is_empty() {
            let mut idx = 0_usize;
            self.tracks.retain(|_| {
                let keep = !drop_set.contains(&idx);
                idx += 1;
                keep
            });
        }
    }

    fn prune_expired(&mut self) {
        let cfg = &self.config;
        let max_lost = cfg.effective_lost_buffer();
        let mut kept = Vec::with_capacity(self.tracks.len());
        for trk in self.tracks.drain(..) {
            if !trk.confirmed && trk.time_since_update > cfg.tentative_max_miss {
                continue;
            }
            if trk.confirmed && trk.time_since_update > max_lost {
                if let Some(tid) = trk.track_id {
                    self.closed.push(ClosedTrackRecord {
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
                continue;
            }
            kept.push(trk);
        }
        self.tracks = kept;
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
                t.confirmed && t.track_id.is_some() && (include_coasting || t.time_since_update == 0)
            })
            .collect();
        if active.is_empty() {
            return Vec::new();
        }
        let clipped: Vec<[f64; 4]> = active
            .iter()
            .map(|t| {
                if cfg.clip_to_frame {
                    clip_xyxy(t.xyxy, frame_wh)
                } else {
                    t.xyxy
                }
            })
            .collect();

        let mut outputs = Vec::with_capacity(active.len());
        for (i, trk) in active.iter().enumerate() {
            let b = clipped[i];
            let mut occluded = false;
            for (j, &other) in clipped.iter().enumerate() {
                if j != i {
                    let iou_val = box_iou_raw(b, other);
                    let hit = if cfg.occlusion_strict_gt {
                        iou_val > cfg.occlusion_iou_threshold
                    } else {
                        iou_val >= cfg.occlusion_iou_threshold
                    };
                    if hit {
                        occluded = true;
                        break;
                    }
                }
            }
            outputs.push(TrackOutputRecord {
                track_id: trk.track_id.unwrap_or(0),
                xyxy: b,
                conf: trk.conf,
                class_id: trk.class_id,
                age_frames: trk.age_frames,
                time_since_update: trk.time_since_update,
                hits: trk.hits,
                foot_xy: [0.5 * (b[0] + b[2]), b[3]],
                is_occluded: occluded,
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
        let mut votes = BTreeMap::new();
        votes.insert(det.class_id, conf_val);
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
            class_votes: votes,
            confirmed_frames: if confirmed { 1 } else { 0 },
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
        let s4_min_biou = self
            .config
            .min_biou_low
            .unwrap_or(self.config.min_biou_s1);
        let tent_beta = self.config.tentative_beta.unwrap_or(0.0);

        let mut ordered_indices: Vec<usize> = Vec::new();
        let mut spawned_by_cid: Vec<(usize, Tracklet)> = Vec::new();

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

            let mut matched_trks = BTreeSet::new();
            let mut used_dets = BTreeSet::new();
            let mut matched_order: Vec<usize> = Vec::new();

            for (ti, dj) in self.match_stage(
                &confirmed_active,
                &cls_high,
                dets,
                self.config.beta_1,
                self.config.min_biou_s1,
            ) {
                self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
                matched_trks.insert(ti);
                used_dets.insert(dj);
                matched_order.push(ti);
            }

            let rem_high: Vec<usize> = cls_high
                .iter()
                .copied()
                .filter(|j| !used_dets.contains(j))
                .collect();
            let mut stage2_trks: Vec<usize> = confirmed_active
                .iter()
                .copied()
                .filter(|i| !matched_trks.contains(i))
                .collect();
            stage2_trks.extend(confirmed_lost.iter().copied());
            for (ti, dj) in self.match_stage(
                &stage2_trks,
                &rem_high,
                dets,
                self.config.b_base,
                self.config.min_biou_s2,
            ) {
                self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
                matched_trks.insert(ti);
                used_dets.insert(dj);
                matched_order.push(ti);
            }

            if self.config.enable_stage3_ext {
                let rem_high: Vec<usize> = cls_high
                    .iter()
                    .copied()
                    .filter(|j| !used_dets.contains(j))
                    .collect();
                let stage3_trks: Vec<usize> = confirmed_lost
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !matched_trks.contains(&i)
                            && self.tracks[i].time_since_update <= self.config.stage3_max_tsu
                    })
                    .collect();
                for (ti, dj) in self.match_stage(
                    &stage3_trks,
                    &rem_high,
                    dets,
                    2.0 * self.config.b_base,
                    self.config.min_biou_s3,
                ) {
                    self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
                    matched_trks.insert(ti);
                    used_dets.insert(dj);
                    matched_order.push(ti);
                }
            }

            if self.config.enable_stage4_low && !cls_low.is_empty() {
                let mut stage4_trks: Vec<usize> = confirmed_active
                    .iter()
                    .copied()
                    .filter(|i| !matched_trks.contains(i))
                    .collect();
                if self.config.stage4_low_include_lost {
                    stage4_trks.extend(
                        confirmed_lost
                            .iter()
                            .copied()
                            .filter(|i| !matched_trks.contains(i)),
                    );
                }
                for (ti, dj) in self.match_stage(
                    &stage4_trks,
                    &cls_low,
                    dets,
                    self.config.beta_1,
                    s4_min_biou,
                ) {
                    self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
                    matched_trks.insert(ti);
                    used_dets.insert(dj);
                    matched_order.push(ti);
                }
            }

            let rem_high: Vec<usize> = cls_high
                .iter()
                .copied()
                .filter(|j| !used_dets.contains(j))
                .collect();
            for (ti, dj) in self.match_stage(
                &tentative_trks,
                &rem_high,
                dets,
                tent_beta,
                self.config.tentative_iou_threshold,
            ) {
                self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
                matched_trks.insert(ti);
                used_dets.insert(dj);
                matched_order.push(ti);
            }

            let matched_count_start = ordered_indices.len();
            ordered_indices.extend(matched_order.iter().copied());
            for &ti in confirmed_active
                .iter()
                .chain(confirmed_lost.iter())
                .chain(tentative_trks.iter())
            {
                if !matched_trks.contains(&ti) {
                    ordered_indices.push(ti);
                }
            }

            let mut active_boxes_for_guard: Vec<[f64; 4]> = ordered_indices[matched_count_start..]
                .iter()
                .filter(|&&ti| self.tracks[ti].confirmed && self.tracks[ti].time_since_update == 0)
                .map(|&ti| self.tracks[ti].xyxy)
                .collect();

            for dj in cls_high {
                if used_dets.contains(&dj) {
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
                return Err(format!("CV_TRACK_001: Detection[{idx}] xyxy contains NaN/Inf"));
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

        self.apply_cmc_and_predict(affine_warp.as_ref(), true);

        let high_indices: Vec<usize> = dets
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                if d.conf >= self.config.high_conf {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        let low_indices: Vec<usize> = dets
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                if d.conf >= self.config.conf_low && d.conf < self.config.high_conf {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();

        if self.config.per_class_order && !self.config.cross_class_matching {
            self.update_per_class(&dets, &high_indices, &low_indices, frame_idx, ts_ms);
            self.suppress_duplicates();
            self.prune_expired();
            return Ok(self.build_outputs(frame_wh, false));
        }

        let mut used_dets = BTreeSet::new();
        let mut matched_trks = BTreeSet::new();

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
        let s1_pairs = self.match_stage(
            &confirmed_active,
            &high_indices,
            &dets,
            self.config.beta_1,
            self.config.min_biou_s1,
        );
        for (ti, dj) in s1_pairs {
            self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
            matched_trks.insert(ti);
            used_dets.insert(dj);
        }

        // Stage 2
        let rem_high: Vec<usize> = high_indices
            .iter()
            .copied()
            .filter(|j| !used_dets.contains(j))
            .collect();
        let mut stage2_trks: Vec<usize> = confirmed_active
            .iter()
            .copied()
            .filter(|i| !matched_trks.contains(i))
            .collect();
        stage2_trks.extend(confirmed_lost.iter().copied());
        let s2_pairs = self.match_stage(
            &stage2_trks,
            &rem_high,
            &dets,
            self.config.b_base,
            self.config.min_biou_s2,
        );
        for (ti, dj) in s2_pairs {
            self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
            matched_trks.insert(ti);
            used_dets.insert(dj);
        }

        // Stage 3
        if self.config.enable_stage3_ext {
            let rem_high: Vec<usize> = high_indices
                .iter()
                .copied()
                .filter(|j| !used_dets.contains(j))
                .collect();
            let stage3_trks: Vec<usize> = confirmed_lost
                .iter()
                .copied()
                .filter(|&i| {
                    !matched_trks.contains(&i)
                        && self.tracks[i].time_since_update <= self.config.stage3_max_tsu
                })
                .collect();
            let s3_pairs = self.match_stage(
                &stage3_trks,
                &rem_high,
                &dets,
                2.0 * self.config.b_base,
                self.config.min_biou_s3,
            );
            for (ti, dj) in s3_pairs {
                self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
                matched_trks.insert(ti);
                used_dets.insert(dj);
            }
        }

        // Stage 4
        if self.config.enable_stage4_low && !low_indices.is_empty() {
            let s4_min_biou = self
                .config
                .min_biou_low
                .unwrap_or(self.config.min_biou_s1);
            let mut stage4_trks: Vec<usize> = confirmed_active
                .iter()
                .copied()
                .filter(|i| !matched_trks.contains(i))
                .collect();
            if self.config.stage4_low_include_lost {
                stage4_trks.extend(
                    confirmed_lost
                        .iter()
                        .copied()
                        .filter(|i| !matched_trks.contains(i)),
                );
            }
            let s4_pairs = self.match_stage(
                &stage4_trks,
                &low_indices,
                &dets,
                self.config.beta_1,
                s4_min_biou,
            );
            for (ti, dj) in s4_pairs {
                self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
                matched_trks.insert(ti);
                used_dets.insert(dj);
            }
        }

        // Tentative matching
        let rem_high: Vec<usize> = high_indices
            .iter()
            .copied()
            .filter(|j| !used_dets.contains(j))
            .collect();
        let mut tentative_trks: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| if !t.confirmed { Some(i) } else { None })
            .collect();
        tentative_trks.sort_by_key(|&i| self.tracks[i].internal_id);
        let tent_beta = self.config.tentative_beta.unwrap_or(0.0);
        let tent_pairs = self.match_stage(
            &tentative_trks,
            &rem_high,
            &dets,
            tent_beta,
            self.config.tentative_iou_threshold,
        );
        for (ti, dj) in tent_pairs {
            self.apply_match(ti, &dets[dj], frame_idx, ts_ms);
            matched_trks.insert(ti);
            used_dets.insert(dj);
        }

        // Spawn
        let mut active_boxes_for_guard: Vec<[f64; 4]> = self
            .tracks
            .iter()
            .filter(|t| t.confirmed && t.time_since_update == 0)
            .map(|t| t.xyxy)
            .collect();

        for dj in high_indices {
            if used_dets.contains(&dj) {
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

        self.suppress_duplicates();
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
        self.apply_cmc_and_predict(affine_warp.as_ref(), !is_stride_skip);
        if !is_stride_skip {
            self.prune_expired();
        }
        self.build_outputs(frame_wh, self.config.emit_coasting_on_predict_only)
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
}
