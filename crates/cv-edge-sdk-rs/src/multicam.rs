//! Rayon-parallel multi-camera tracking, analytics, and compact overlay engine.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::tracker::{ClosedTrackRecord, DetectionInput, RustUnifiedTracker, TrackOutputRecord, TrackerConfig};
use crate::{
    ClosedTrackTuple, TrackOutputTuple, dict_get_f64, dict_get_usize, extract_strict_f64,
    extract_strict_i64, parse_tracker_config,
};

const MIN_DEPTH_EPS: f64 = 1e-6;
const CROSS_EPS: f64 = 1e-9;

pub type OverlayRowTuple = (
    i64,         // track_id
    i64,         // class_id
    i64,         // x1
    i64,         // y1
    i64,         // x2
    i64,         // y2
    Option<i64>, // speed_kmh_int
    f64,         // vx
    f64,         // vy
);

pub type RustFlowEventTuple = (
    String,     // line_id
    String,     // direction
    i64,        // track_id
    i64,        // class_id
    i64,        // frame_idx
    i64,        // ts_ms
    (f64, f64), // footpoint_px
);

pub type RustViolationEventTuple = (
    String,               // event_id
    String,               // violation_type
    String,               // rule_id
    i64,                  // track_id
    i64,                  // class_id
    Option<f64>,          // speed_kmh
    Option<(f64, f64)>,   // world_xy_m
    (f64, f64, f64, f64), // bbox_xyxy
    i64,                  // frame_idx
    i64,                  // ts_ms
    String,               // evidence_json
);

pub type PackedBatchArraysTuple = (
    Vec<usize>,
    Py<PyArray2<i64>>,
    Py<PyArray2<f32>>,
    Py<PyArray1<bool>>,
    Vec<usize>,
    Vec<Vec<RustFlowEventTuple>>,
    Vec<Vec<RustViolationEventTuple>>,
    Vec<Option<Vec<TrackOutputTuple>>>,
);

#[derive(Clone, Debug)]
struct SpeedAnalyticsCfg {
    window_sec: f64,
    min_window_sec: f64,
    min_samples: usize,
    min_pair_dt_sec: f64,
    max_meters_per_pixel: f64,
    max_plausible_kmh: f64,
}

impl Default for SpeedAnalyticsCfg {
    fn default() -> Self {
        Self {
            window_sec: 1.2,
            min_window_sec: 0.4,
            min_samples: 5,
            min_pair_dt_sec: 0.20,
            max_meters_per_pixel: 0.35,
            max_plausible_kmh: 140.0,
        }
    }
}

#[derive(Clone, Debug)]
struct CountingLineCfg {
    line_id: String,
    a: (f64, f64),
    b: (f64, f64),
    in_label: String,
    out_label: String,
    countable_classes: Vec<i64>,
    cooldown_sec: f64,
    min_step_px: f64,
}

#[derive(Clone, Debug)]
struct LaneZoneCfg {
    zone_id: String,
    poly_px: Vec<(f64, f64)>,
    bbox: Option<(f64, f64, f64, f64)>,
    allowed_classes: Vec<i64>,
    unit_dir: Option<(f64, f64)>,
    speed_limit_kmh: Option<f64>,
}

#[derive(Clone, Debug)]
struct NoStopZoneCfg {
    zone_id: String,
    poly_px: Vec<(f64, f64)>,
    bbox: Option<(f64, f64, f64, f64)>,
    applicable_classes: Vec<i64>,
    dwell_threshold_sec: f64,
}

#[derive(Clone, Debug)]
struct ViolationRulesCfg {
    wrong_way_min_angle_deg: f64,
    wrong_way_min_frames: usize,
    wrong_way_min_dist_m: f64,
    wrong_way_window_sec: f64,
    wrong_lane_min_sec: f64,
    wrong_lane_min_frames: usize,
    illegal_stop_max_kmh: f64,
    illegal_stop_max_drift_m: f64,
    illegal_stop_min_frames: usize,
    overspeed_tolerance_kmh: f64,
    overspeed_min_frames: usize,
    overspeed_applicable_classes: Vec<i64>,
    lane_applicable_classes: Vec<i64>,
    suspect_grace_misses: usize,
    resolve_grace_frames: usize,
}

impl Default for ViolationRulesCfg {
    fn default() -> Self {
        Self {
            wrong_way_min_angle_deg: 135.0,
            wrong_way_min_frames: 5,
            wrong_way_min_dist_m: 2.5,
            wrong_way_window_sec: 5.0,
            wrong_lane_min_sec: 1.5,
            wrong_lane_min_frames: 5,
            illegal_stop_max_kmh: 2.0,
            illegal_stop_max_drift_m: 1.0,
            illegal_stop_min_frames: 5,
            overspeed_tolerance_kmh: 5.0,
            overspeed_min_frames: 5,
            overspeed_applicable_classes: vec![0, 1, 2, 3],
            lane_applicable_classes: vec![0, 1, 2, 3, 4],
            suspect_grace_misses: 1,
            resolve_grace_frames: 5,
        }
    }
}

#[derive(Clone, Debug)]
struct HomographyState {
    h: [f64; 9],
    scale_to_ref: f64,
    speed_roi_px: Vec<(f64, f64)>,
    speed_roi_bbox: Option<(f64, f64, f64, f64)>,
}

#[derive(Clone, Debug)]
struct AnalyticsConfig {
    camera_id: String,
    default_speed_limit_kmh: f64,
    track_stale_sec: f64,
    homography: HomographyState,
    speed: SpeedAnalyticsCfg,
    counting_lines: Vec<CountingLineCfg>,
    lane_zones: Vec<LaneZoneCfg>,
    no_stop_zones: Vec<NoStopZoneCfg>,
    violations: ViolationRulesCfg,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum RuleKind {
    WrongWay = 0,
    WrongLane = 1,
    IllegalStop = 2,
    Overspeed = 3,
}

impl RuleKind {
    fn as_str(self) -> &'static str {
        match self {
            RuleKind::WrongWay => "WRONG_WAY",
            RuleKind::WrongLane => "WRONG_LANE",
            RuleKind::IllegalStop => "ILLEGAL_STOP",
            RuleKind::Overspeed => "OVERSPEED",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FsmPhase {
    Idle,
    Suspect,
    Confirmed,
}

#[derive(Clone, Debug)]
struct RuleEntry {
    state: FsmPhase,
    hit_frames: usize,
    first_hit_ts_ms: Option<i64>,
    suspect_miss_streak: usize,
    resolve_miss_streak: usize,
    anchor_world_xy: Option<(f64, f64)>,
    episode: usize,
    last_seen_gen: u64,
}

impl Default for RuleEntry {
    fn default() -> Self {
        Self {
            state: FsmPhase::Idle,
            hit_frames: 0,
            first_hit_ts_ms: None,
            suspect_miss_streak: 0,
            resolve_miss_streak: 0,
            anchor_world_xy: None,
            episode: 0,
            last_seen_gen: 0,
        }
    }
}

impl RuleEntry {
    fn reset_to_idle(&mut self) {
        self.state = FsmPhase::Idle;
        self.hit_frames = 0;
        self.first_hit_ts_ms = None;
        self.suspect_miss_streak = 0;
        self.resolve_miss_streak = 0;
        self.anchor_world_xy = None;
    }
}

fn polygon_bbox(poly: &[(f64, f64)]) -> Option<(f64, f64, f64, f64)> {
    if poly.is_empty() {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in poly {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    Some((min_x, min_y, max_x, max_y))
}

fn point_in_polygon_pts(
    u: f64,
    v: f64,
    poly: &[(f64, f64)],
    bbox: Option<(f64, f64, f64, f64)>,
) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    if let Some((bx1, by1, bx2, by2)) = bbox {
        if u < bx1 || u > bx2 || v < by1 || v > by2 {
            return false;
        }
    }
    let mut inside = false;
    let (mut x1, mut y1) = poly[n - 1];
    for &(x2, y2) in poly {
        let dx = x2 - x1;
        let dy = y2 - y1;
        if u >= x1.min(x2) - 1e-9
            && u <= x1.max(x2) + 1e-9
            && v >= y1.min(y2) - 1e-9
            && v <= y1.max(y2) + 1e-9
            && ((u - x1) * dy - (v - y1) * dx).abs() <= 1e-7 * (dx.abs() + dy.abs() + 1.0)
        {
            return true;
        }
        if (y1 > v) != (y2 > v) {
            let x_inter = (x2 - x1) * (v - y1) / (y2 - y1) + x1;
            if u < x_inter {
                inside = !inside;
            }
        }
        x1 = x2;
        y1 = y2;
    }
    inside
}

#[inline]
fn cross2d(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    ax * by - ay * bx
}

fn segments_intersect_half_open(
    p_prev: (f64, f64),
    p_curr: (f64, f64),
    a: (f64, f64),
    b: (f64, f64),
) -> i32 {
    let ab_x = b.0 - a.0;
    let ab_y = b.1 - a.1;
    let orient_prev = cross2d(ab_x, ab_y, p_prev.0 - a.0, p_prev.1 - a.1);
    let orient_curr = cross2d(ab_x, ab_y, p_curr.0 - a.0, p_curr.1 - a.1);

    let prev_pos = orient_prev > CROSS_EPS;
    let curr_pos = orient_curr > CROSS_EPS;
    if prev_pos == curr_pos {
        return 0;
    }
    if orient_prev.abs() <= CROSS_EPS && orient_curr.abs() <= CROSS_EPS {
        return 0;
    }

    let pq_x = p_curr.0 - p_prev.0;
    let pq_y = p_curr.1 - p_prev.1;
    let denom = cross2d(pq_x, pq_y, ab_x, ab_y);
    if denom.abs() <= CROSS_EPS {
        return 0;
    }

    let ap_x = a.0 - p_prev.0;
    let ap_y = a.1 - p_prev.1;
    let t_seg = cross2d(ap_x, ap_y, ab_x, ab_y) / denom;
    let u_line = cross2d(ap_x, ap_y, pq_x, pq_y) / denom;
    if !((-CROSS_EPS..=1.0 + CROSS_EPS).contains(&t_seg)
        && (-CROSS_EPS..=1.0 + CROSS_EPS).contains(&u_line))
    {
        return 0;
    }

    if !prev_pos && curr_pos { 1 } else { -1 }
}

#[inline]
fn angle_against_unit(dx: f64, dy: f64, allowed: (f64, f64)) -> f64 {
    let dist = dx.hypot(dy);
    let dot = (dx / dist) * allowed.0 + (dy / dist) * allowed.1;
    dot.clamp(-1.0, 1.0).acos().to_degrees()
}

#[derive(Clone, Copy)]
enum EvPayload<'a> {
    None,
    WrongWay { angle_deg: f64, dist: f64, ts_ms: i64 },
    WrongLane { zone_id: &'a str },
    IllegalStop { zone_id: &'a str, drift: f64 },
    Overspeed { eff_limit: f64, tolerance_kmh: f64 },
}

struct RustCamAnalytics {
    cfg: AnalyticsConfig,
    rule_id_names: Vec<String>,
    lane_rule_idx: Vec<u32>,
    no_stop_rule_idx: Vec<u32>,
    overspeed_rule_idx: u32,
    speed_hist: HashMap<i64, VecDeque<(i64, f64, f64)>>,
    speed_last_seen: HashMap<i64, i64>,
    line_anchors: HashMap<(i64, usize), (f64, f64)>,
    line_last_cross: HashMap<(i64, usize), i64>,
    line_last_seen: HashMap<i64, i64>,
    line_totals: Vec<[HashMap<i64, usize>; 2]>,
    fsm_entries: HashMap<(i64, RuleKind, u32), RuleEntry>,
    world_trajectories: HashMap<i64, VecDeque<(i64, f64, f64)>>,
    last_world_by_tid: HashMap<i64, (f64, f64, bool)>,
    fsm_last_seen: HashMap<i64, i64>,
    active_observed_set: HashSet<i64>,
    frame_gen: u64,
    last_prune_ts_ms: i64,
}

impl RustCamAnalytics {
    fn new(cfg: AnalyticsConfig) -> Self {
        let n_lines = cfg.counting_lines.len();
        let line_totals = (0..n_lines)
            .map(|_| [HashMap::new(), HashMap::new()])
            .collect();
        let mut rule_id_names = Vec::with_capacity(
            cfg.lane_zones.len() + cfg.no_stop_zones.len() + 1,
        );
        let lane_rule_idx: Vec<u32> = cfg
            .lane_zones
            .iter()
            .map(|z| {
                let idx = rule_id_names.len() as u32;
                rule_id_names.push(z.zone_id.clone());
                idx
            })
            .collect();
        let no_stop_rule_idx: Vec<u32> = cfg
            .no_stop_zones
            .iter()
            .map(|z| {
                let idx = rule_id_names.len() as u32;
                rule_id_names.push(z.zone_id.clone());
                idx
            })
            .collect();
        let overspeed_rule_idx = rule_id_names.len() as u32;
        rule_id_names.push("overspeed".to_string());

        Self {
            cfg,
            rule_id_names,
            lane_rule_idx,
            no_stop_rule_idx,
            overspeed_rule_idx,
            speed_hist: HashMap::new(),
            speed_last_seen: HashMap::new(),
            line_anchors: HashMap::new(),
            line_last_cross: HashMap::new(),
            line_last_seen: HashMap::new(),
            line_totals,
            fsm_entries: HashMap::new(),
            world_trajectories: HashMap::new(),
            last_world_by_tid: HashMap::new(),
            fsm_last_seen: HashMap::new(),
            active_observed_set: HashSet::new(),
            frame_gen: 0,
            last_prune_ts_ms: 0,
        }
    }

    fn reset(&mut self) {
        self.speed_hist.clear();
        self.speed_last_seen.clear();
        self.line_anchors.clear();
        self.line_last_cross.clear();
        self.line_last_seen.clear();
        for pair in &mut self.line_totals {
            pair[0].clear();
            pair[1].clear();
        }
        self.fsm_entries.clear();
        self.world_trajectories.clear();
        self.last_world_by_tid.clear();
        self.fsm_last_seen.clear();
        self.active_observed_set.clear();
        self.frame_gen = 0;
        self.last_prune_ts_ms = 0;
    }

    fn evaluate_point(&self, u: f64, v: f64) -> (Option<(f64, f64)>, bool, bool) {
        let homo = &self.cfg.homography;
        let in_roi = if homo.speed_roi_px.len() < 3 {
            true
        } else {
            point_in_polygon_pts(u, v, &homo.speed_roi_px, homo.speed_roi_bbox)
        };
        let h = &homo.h;
        let w_prime = h[6] * u + h[7] * v + h[8];
        if !w_prime.is_finite() || w_prime <= MIN_DEPTH_EPS {
            return (None, in_roi, false);
        }
        let inv_w = 1.0 / w_prime;
        let x_m = (h[0] * u + h[1] * v + h[2]) * inv_w;
        let y_m = (h[3] * u + h[4] * v + h[5]) * inv_w;
        if !(x_m.is_finite() && y_m.is_finite()) {
            return (None, in_roi, false);
        }
        let a = (h[0] - x_m * h[6]) * inv_w;
        let b = (h[1] - x_m * h[7]) * inv_w;
        let c = (h[3] - y_m * h[6]) * inv_w;
        let d = (h[4] - y_m * h[7]) * inv_w;
        let p = a * a + c * c;
        let q = b * b + d * d;
        let r = a * b + c * d;
        let disc = (p - q).hypot(2.0 * r);
        let sigma_max = (0.5 * (p + q + disc)).max(0.0).sqrt();
        if !sigma_max.is_finite() {
            return (None, in_roi, false);
        }
        if !in_roi {
            return (Some((x_m, y_m)), false, false);
        }
        let sigma_ref = sigma_max * homo.scale_to_ref;
        if sigma_ref > self.cfg.speed.max_meters_per_pixel {
            return (Some((x_m, y_m)), true, false);
        }
        (Some((x_m, y_m)), true, true)
    }

    fn compute_speed_sample(&self, hist: &VecDeque<(i64, f64, f64)>) -> Option<f64> {
        let n = hist.len();
        let min_win_ms = self.cfg.speed.min_window_sec * 1000.0;
        if n < self.cfg.speed.min_samples {
            return None;
        }
        let span_ms = (hist[n - 1].0 - hist[0].0) as f64;
        if span_ms < min_win_ms {
            return None;
        }

        let step = if n <= 8 { 1 } else { ((n - 1) / 7).max(1) };
        let mut sampled = [(0_i64, 0.0_f64, 0.0_f64); 15];
        let mut m = 0_usize;
        let mut idx = 0;
        while idx < n && m < 15 {
            sampled[m] = hist[idx];
            m += 1;
            idx += step;
        }
        if m > 0 && sampled[m - 1].0 != hist[n - 1].0 && m < 15 {
            sampled[m] = hist[n - 1];
            m += 1;
        }

        let min_pair_ms = self.cfg.speed.min_pair_dt_sec * 1000.0;
        let mut speeds_mps = [0.0_f64; 105];
        let mut s_len = 0_usize;
        for i in 0..m.saturating_sub(1) {
            let (ti, xi, yi) = sampled[i];
            for &(tj, xj, yj) in &sampled[(i + 1)..m] {
                let dt_ms = tj - ti;
                if (dt_ms as f64) < min_pair_ms {
                    continue;
                }
                let inv_dt = 1000.0 / (dt_ms as f64);
                let spd = ((xj - xi) * inv_dt).hypot((yj - yi) * inv_dt);
                if spd.is_finite() && s_len < 105 {
                    speeds_mps[s_len] = spd;
                    s_len += 1;
                }
            }
        }

        let median_kmh = if s_len > 0 {
            let slice = &mut speeds_mps[..s_len];
            slice.sort_by(|a, b| a.total_cmp(b));
            let mid = s_len / 2;
            let med_mps = if (s_len & 1) == 1 {
                slice[mid]
            } else {
                0.5 * (slice[mid - 1] + slice[mid])
            };
            med_mps * 3.6
        } else {
            let dt_ms = (hist[n - 1].0 - hist[0].0) as f64;
            if dt_ms <= 0.0 {
                return None;
            }
            let inv_dt = 1000.0 / dt_ms;
            let dist = (hist[n - 1].1 - hist[0].1).hypot(hist[n - 1].2 - hist[0].2);
            dist * inv_dt * 3.6
        };

        if !median_kmh.is_finite() || median_kmh > self.cfg.speed.max_plausible_kmh {
            return None;
        }
        Some(median_kmh)
    }

    fn append_world_trajectory(&mut self, tid: i64, ts_ms: i64, world_xy: (f64, f64)) {
        let cutoff = ts_ms - (self.cfg.violations.wrong_way_window_sec * 1000.0).round() as i64;
        let traj = self.world_trajectories.entry(tid).or_default();
        if let Some(&last) = traj.back() {
            if ts_ms < last.0 {
                traj.clear();
            } else if ts_ms == last.0 {
                return;
            }
        }
        traj.push_back((ts_ms, world_xy.0, world_xy.1));
        while let Some(&front) = traj.front() {
            if front.0 < cutoff {
                traj.pop_front();
            } else {
                break;
            }
        }
    }

    fn check_wrong_way(&self, tid: i64, allowed_unit: (f64, f64)) -> (bool, f64, f64) {
        let Some(traj) = self.world_trajectories.get(&tid) else {
            return (false, 0.0, 0.0);
        };
        let n = traj.len();
        if n < 3 {
            return (false, 0.0, 0.0);
        }
        let min_dist = self.cfg.violations.wrong_way_min_dist_m;
        let min_angle = self.cfg.violations.wrong_way_min_angle_deg;

        let (dx, dy) = if n >= 6 {
            let mut hx = [traj[0].1, traj[1].1, traj[2].1];
            let mut hy = [traj[0].2, traj[1].2, traj[2].2];
            let mut tx = [traj[n - 3].1, traj[n - 2].1, traj[n - 1].1];
            let mut ty = [traj[n - 3].2, traj[n - 2].2, traj[n - 1].2];
            hx.sort_by(|a, b| a.total_cmp(b));
            hy.sort_by(|a, b| a.total_cmp(b));
            tx.sort_by(|a, b| a.total_cmp(b));
            ty.sort_by(|a, b| a.total_cmp(b));
            (tx[1] - hx[1], ty[1] - hy[1])
        } else {
            let dx_raw = traj[n - 1].1 - traj[0].1;
            let dy_raw = traj[n - 1].2 - traj[0].2;
            let dist_raw = dx_raw.hypot(dy_raw);
            if dist_raw < min_dist || dist_raw <= 1e-6 {
                return (false, 0.0, 0.0);
            }
            if angle_against_unit(dx_raw, dy_raw, allowed_unit) <= min_angle {
                return (false, 0.0, 0.0);
            }
            if n == 3 {
                for i in 0..(n - 1) {
                    let sx = traj[i + 1].1 - traj[i].1;
                    let sy = traj[i + 1].2 - traj[i].2;
                    if sx.hypot(sy) <= 1e-6 || angle_against_unit(sx, sy, allowed_unit) <= min_angle
                    {
                        return (false, 0.0, 0.0);
                    }
                }
            } else {
                let inner_dx = traj[n - 2].1 - traj[1].1;
                let inner_dy = traj[n - 2].2 - traj[1].2;
                if inner_dx.hypot(inner_dy) <= 1e-6
                    || angle_against_unit(inner_dx, inner_dy, allowed_unit) <= min_angle
                {
                    return (false, 0.0, 0.0);
                }
                // n is 4 or 5 -> at most 4 steps, stack-allocated
                let km = n - 1;
                let mut step_dxs = [0.0_f64; 4];
                let mut step_dys = [0.0_f64; 4];
                for i in 0..km {
                    step_dxs[i] = traj[i + 1].1 - traj[i].1;
                    step_dys[i] = traj[i + 1].2 - traj[i].2;
                }
                step_dxs[..km].sort_by(|a, b| a.total_cmp(b));
                step_dys[..km].sort_by(|a, b| a.total_cmp(b));
                let mid = km / 2;
                let med_sx = if (km & 1) == 1 {
                    step_dxs[mid]
                } else {
                    0.5 * (step_dxs[mid - 1] + step_dxs[mid])
                };
                let med_sy = if (km & 1) == 1 {
                    step_dys[mid]
                } else {
                    0.5 * (step_dys[mid - 1] + step_dys[mid])
                };
                if med_sx.hypot(med_sy) <= 1e-6
                    || angle_against_unit(med_sx, med_sy, allowed_unit) <= min_angle
                {
                    return (false, 0.0, 0.0);
                }
            }
            (dx_raw, dy_raw)
        };

        let dist = dx.hypot(dy);
        if dist < min_dist || dist <= 1e-6 {
            return (false, 0.0, 0.0);
        }
        let angle_deg = angle_against_unit(dx, dy, allowed_unit);
        if angle_deg > min_angle {
            (true, angle_deg, dist)
        } else {
            (false, 0.0, 0.0)
        }
    }

    #[inline]
    fn advance_miss_entry(entry: &mut RuleEntry, rules: &ViolationRulesCfg) {
        match entry.state {
            FsmPhase::Idle => {}
            FsmPhase::Suspect => {
                entry.suspect_miss_streak += 1;
                if entry.suspect_miss_streak > rules.suspect_grace_misses {
                    entry.reset_to_idle();
                }
            }
            FsmPhase::Confirmed => {
                entry.resolve_miss_streak += 1;
                if entry.resolve_miss_streak >= rules.resolve_grace_frames {
                    entry.reset_to_idle();
                }
            }
        }
    }

    #[inline]
    fn format_evidence_json(payload: EvPayload<'_>, hit_frames: usize, elapsed_sec: f64) -> String {
        match payload {
            EvPayload::None => {
                format!("{{\"hit_frames\":{hit_frames},\"duration_sec\":{elapsed_sec:.3}}}")
            }
            EvPayload::WrongWay {
                angle_deg,
                dist,
                ts_ms,
            } => format!(
                "{{\"angle_deg\":{angle_deg:.2},\"displacement_m\":{dist:.3},\"ts_ms\":{ts_ms},\"hit_frames\":{hit_frames},\"duration_sec\":{elapsed_sec:.3}}}"
            ),
            EvPayload::WrongLane { zone_id } => format!(
                "{{\"zone_id\":\"{zone_id}\",\"hit_frames\":{hit_frames},\"duration_sec\":{elapsed_sec:.3}}}"
            ),
            EvPayload::IllegalStop { zone_id, drift } => format!(
                "{{\"zone_id\":\"{zone_id}\",\"drift_m\":{drift:.3},\"hit_frames\":{hit_frames},\"duration_sec\":{elapsed_sec:.3}}}"
            ),
            EvPayload::Overspeed {
                eff_limit,
                tolerance_kmh,
            } => format!(
                "{{\"speed_limit_kmh\":{eff_limit},\"tolerance_kmh\":{tolerance_kmh},\"hit_frames\":{hit_frames},\"duration_sec\":{elapsed_sec:.3}}}"
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_entry(
        &mut self,
        key: (i64, RuleKind, u32),
        gen: u64,
        matched: bool,
        payload: EvPayload<'_>,
        track: &TrackOutputRecord,
        world_xy: Option<(f64, f64)>,
        speed_kmh: Option<f64>,
        min_frames: usize,
        min_duration_sec: f64,
        frame_idx: i64,
        ts_ms: i64,
        out_events: &mut Vec<RustViolationEventTuple>,
    ) {
        if !matched {
            if let Some(entry) = self.fsm_entries.get_mut(&key) {
                entry.last_seen_gen = gen;
                Self::advance_miss_entry(entry, &self.cfg.violations);
            }
            return;
        }
        let entry = self.fsm_entries.entry(key).or_default();
        entry.last_seen_gen = gen;
        match entry.state {
            FsmPhase::Idle => {
                entry.state = FsmPhase::Suspect;
                entry.hit_frames = 1;
                entry.first_hit_ts_ms = Some(ts_ms);
                entry.suspect_miss_streak = 0;
                entry.resolve_miss_streak = 0;
            }
            FsmPhase::Suspect => {
                entry.hit_frames += 1;
                entry.suspect_miss_streak = 0;
                entry.resolve_miss_streak = 0;
            }
            FsmPhase::Confirmed => {
                entry.hit_frames += 1;
                entry.resolve_miss_streak = 0;
                return;
            }
        }

        let elapsed_sec = entry
            .first_hit_ts_ms
            .map_or(0.0, |t0| ((ts_ms - t0) as f64) / 1000.0);
        if entry.hit_frames >= min_frames && elapsed_sec >= min_duration_sec {
            entry.state = FsmPhase::Confirmed;
            entry.episode += 1;
            let rule_str = key.1.as_str();
            let rule_name = &self.rule_id_names[key.2 as usize];
            let event_id = format!(
                "{}_{}_{}_t{}_ep{}",
                self.cfg.camera_id, rule_str, rule_name, key.0, entry.episode
            );
            let ev_json = Self::format_evidence_json(payload, entry.hit_frames, elapsed_sec);
            out_events.push((
                event_id,
                rule_str.to_string(),
                rule_name.clone(),
                key.0,
                track.class_id,
                speed_kmh,
                world_xy,
                (
                    track.xyxy[0],
                    track.xyxy[1],
                    track.xyxy[2],
                    track.xyxy[3],
                ),
                frame_idx,
                ts_ms,
                ev_json,
            ));
        }
    }

    fn process_frame(
        &mut self,
        tracks: &[TrackOutputRecord],
        frame_idx: i64,
        ts_ms: i64,
        last_speed_by_tid: &mut HashMap<i64, f64>,
    ) -> (Vec<RustFlowEventTuple>, Vec<RustViolationEventTuple>) {
        let mut flow_events = Vec::new();
        let mut violation_events = Vec::new();
        self.frame_gen += 1;
        let gen = self.frame_gen;
        self.active_observed_set.clear();
        let mut containing_lanes: Vec<usize> = Vec::new();

        for tr in tracks {
            let tid = tr.track_id;
            self.speed_last_seen
                .entry(tid)
                .and_modify(|v| *v = (*v).max(ts_ms))
                .or_insert(ts_ms);
            self.line_last_seen
                .entry(tid)
                .and_modify(|v| *v = (*v).max(ts_ms))
                .or_insert(ts_ms);
            self.fsm_last_seen
                .entry(tid)
                .and_modify(|v| *v = (*v).max(ts_ms))
                .or_insert(ts_ms);

            if tr.time_since_update > 0 {
                continue;
            }
            self.active_observed_set.insert(tid);

            let fx = 0.5 * (tr.xyxy[0] + tr.xyxy[2]);
            let fy = tr.xyxy[3];
            let (raw_world_xy, _in_roi, usable_world) = self.evaluate_point(fx, fy);
            if let Some((wx, wy)) = raw_world_xy {
                self.last_world_by_tid.insert(tid, (wx, wy, usable_world));
            } else {
                self.last_world_by_tid.insert(tid, (0.0, 0.0, false));
            }

            // 1. Speed estimation
            let speed_kmh = if usable_world {
                if let Some(wxy) = raw_world_xy {
                    let cutoff_ms = ts_ms - (self.cfg.speed.window_sec * 1000.0).round() as i64;
                    let hist = self.speed_hist.entry(tid).or_default();
                    let mut dup = false;
                    if let Some(&prev) = hist.back() {
                        if ts_ms < prev.0 {
                            hist.clear();
                        } else if ts_ms == prev.0 {
                            dup = true;
                        }
                    }
                    if !dup {
                        hist.push_back((ts_ms, wxy.0, wxy.1));
                        while let Some(&front) = hist.front() {
                            if front.0 < cutoff_ms {
                                hist.pop_front();
                            } else {
                                break;
                            }
                        }
                    }
                    let spd = {
                        let hist_ref = &self.speed_hist[&tid];
                        self.compute_speed_sample(hist_ref)
                    };
                    if let Some(s) = spd {
                        last_speed_by_tid.insert(tid, s);
                    }
                    spd
                } else {
                    None
                }
            } else {
                None
            };

            let usable_world_xy = if usable_world { raw_world_xy } else { None };
            if let Some(wxy) = usable_world_xy {
                self.append_world_trajectory(tid, ts_ms, wxy);
            }

            // 2. Line crossing counting
            for (line_idx, line) in self.cfg.counting_lines.iter().enumerate() {
                if !line.countable_classes.contains(&tr.class_id) {
                    continue;
                }
                let akey = (tid, line_idx);
                let Some(&prev_px) = self.line_anchors.get(&akey) else {
                    self.line_anchors.insert(akey, (fx, fy));
                    continue;
                };
                if (fx - prev_px.0).hypot(fy - prev_px.1) < line.min_step_px {
                    continue;
                }
                let cross_sign = segments_intersect_half_open(prev_px, (fx, fy), line.a, line.b);
                self.line_anchors.insert(akey, (fx, fy));
                if cross_sign == 0 {
                    continue;
                }
                if let Some(&last_c) = self.line_last_cross.get(&akey) {
                    if ((ts_ms - last_c) as f64) / 1000.0 < line.cooldown_sec {
                        continue;
                    }
                }
                self.line_last_cross.insert(akey, ts_ms);
                let dir_idx = if cross_sign > 0 { 0 } else { 1 };
                let dir_label = if cross_sign > 0 {
                    line.in_label.clone()
                } else {
                    line.out_label.clone()
                };
                *self.line_totals[line_idx][dir_idx]
                    .entry(tr.class_id)
                    .or_insert(0) += 1;
                flow_events.push((
                    line.line_id.clone(),
                    dir_label,
                    tid,
                    tr.class_id,
                    frame_idx,
                    ts_ms,
                    (fx, fy),
                ));
            }

            // 3. Violation FSM
            containing_lanes.clear();
            for (li, lane) in self.cfg.lane_zones.iter().enumerate() {
                if point_in_polygon_pts(fx, fy, &lane.poly_px, lane.bbox) {
                    containing_lanes.push(li);
                }
            }

            if self.cfg.violations.lane_applicable_classes.contains(&tr.class_id) {
                for &li in &containing_lanes {
                    let rule_idx = self.lane_rule_idx[li];
                    let unit_dir = self.cfg.lane_zones[li].unit_dir;
                    if let Some(ud) = unit_dir {
                        let ww_key = (tid, RuleKind::WrongWay, rule_idx);
                        let (matched, angle_deg, dist) = self.check_wrong_way(tid, ud);
                        self.step_entry(
                            ww_key,
                            gen,
                            matched,
                            if matched {
                                EvPayload::WrongWay {
                                    angle_deg,
                                    dist,
                                    ts_ms,
                                }
                            } else {
                                EvPayload::None
                            },
                            tr,
                            usable_world_xy,
                            speed_kmh,
                            self.cfg.violations.wrong_way_min_frames,
                            0.0,
                            frame_idx,
                            ts_ms,
                            &mut violation_events,
                        );
                    }

                    let wl_key = (tid, RuleKind::WrongLane, rule_idx);
                    let wl_matched = !self.cfg.lane_zones[li].allowed_classes.contains(&tr.class_id);
                    let zone_id_str = self.cfg.lane_zones[li].zone_id.clone();
                    self.step_entry(
                        wl_key,
                        gen,
                        wl_matched,
                        if wl_matched {
                            EvPayload::WrongLane {
                                zone_id: &zone_id_str,
                            }
                        } else {
                            EvPayload::None
                        },
                        tr,
                        usable_world_xy,
                        speed_kmh,
                        self.cfg.violations.wrong_lane_min_frames,
                        self.cfg.violations.wrong_lane_min_sec,
                        frame_idx,
                        ts_ms,
                        &mut violation_events,
                    );
                }
            }

            for nsi in 0..self.cfg.no_stop_zones.len() {
                let ns_applicable = self.cfg.no_stop_zones[nsi]
                    .applicable_classes
                    .contains(&tr.class_id);
                if !ns_applicable {
                    continue;
                }
                let inside = point_in_polygon_pts(
                    fx,
                    fy,
                    &self.cfg.no_stop_zones[nsi].poly_px,
                    self.cfg.no_stop_zones[nsi].bbox,
                );
                if !inside {
                    continue;
                }
                let rule_idx = self.no_stop_rule_idx[nsi];
                let dwell_sec = self.cfg.no_stop_zones[nsi].dwell_threshold_sec;
                let zone_id_str = self.cfg.no_stop_zones[nsi].zone_id.clone();
                let ns_key = (tid, RuleKind::IllegalStop, rule_idx);

                let (matched, drift_val) =
                    if let (Some(wxy), Some(spd)) = (usable_world_xy, speed_kmh) {
                        if !spd.is_finite() || spd > self.cfg.violations.illegal_stop_max_kmh {
                            (false, 0.0)
                        } else {
                            let entry = self.fsm_entries.entry(ns_key).or_default();
                            entry.last_seen_gen = gen;
                            if let Some(anchor) = entry.anchor_world_xy {
                                let drift = (wxy.0 - anchor.0).hypot(wxy.1 - anchor.1);
                                if drift > self.cfg.violations.illegal_stop_max_drift_m {
                                    entry.anchor_world_xy = Some(wxy);
                                    (false, 0.0)
                                } else {
                                    (true, drift)
                                }
                            } else {
                                entry.anchor_world_xy = Some(wxy);
                                (true, 0.0)
                            }
                        }
                    } else {
                        (false, 0.0)
                    };
                self.step_entry(
                    ns_key,
                    gen,
                    matched,
                    if matched {
                        EvPayload::IllegalStop {
                            zone_id: &zone_id_str,
                            drift: drift_val,
                        }
                    } else {
                        EvPayload::None
                    },
                    tr,
                    usable_world_xy,
                    speed_kmh,
                    self.cfg.violations.illegal_stop_min_frames,
                    dwell_sec,
                    frame_idx,
                    ts_ms,
                    &mut violation_events,
                );
            }

            if self
                .cfg
                .violations
                .overspeed_applicable_classes
                .contains(&tr.class_id)
            {
                let os_key = (tid, RuleKind::Overspeed, self.overspeed_rule_idx);
                let mut eff_limit = f64::INFINITY;
                let mut found_limit = false;
                for &li in &containing_lanes {
                    if let Some(lim) = self.cfg.lane_zones[li].speed_limit_kmh {
                        eff_limit = eff_limit.min(lim);
                        found_limit = true;
                    }
                }
                if !found_limit {
                    eff_limit = self.cfg.default_speed_limit_kmh;
                }
                let os_matched =
                    speed_kmh.is_some_and(|s| s > eff_limit + self.cfg.violations.overspeed_tolerance_kmh);
                let tol = self.cfg.violations.overspeed_tolerance_kmh;
                self.step_entry(
                    os_key,
                    gen,
                    os_matched,
                    if os_matched {
                        EvPayload::Overspeed {
                            eff_limit,
                            tolerance_kmh: tol,
                        }
                    } else {
                        EvPayload::None
                    },
                    tr,
                    usable_world_xy,
                    speed_kmh,
                    self.cfg.violations.overspeed_min_frames,
                    0.0,
                    frame_idx,
                    ts_ms,
                    &mut violation_events,
                );
            }
        }

        // O(E) pass stepping miss-only for active tracks not seen in any rule on this frame_gen.
        let rules = &self.cfg.violations;
        let active_set = &self.active_observed_set;
        for (&(tid, _, _), entry) in &mut self.fsm_entries {
            if entry.last_seen_gen != gen
                && entry.state != FsmPhase::Idle
                && active_set.contains(&tid)
            {
                Self::advance_miss_entry(entry, rules);
            }
        }

        // Periodic stale track pruning matching TrafficAnalyticsEngine.process_frame cadence.
        if ts_ms - self.last_prune_ts_ms >= 5_000 {
            self.last_prune_ts_ms = ts_ms;
            let stale_ms = (self.cfg.track_stale_sec * 1000.0).round() as i64;
            let cutoff_ts_ms = ts_ms - stale_ms;
            self.prune_stale_tracks(cutoff_ts_ms, last_speed_by_tid);
        }

        (flow_events, violation_events)
    }

    fn prune_stale_tracks(
        &mut self,
        cutoff_ts_ms: i64,
        last_speed_by_tid: &mut HashMap<i64, f64>,
    ) {
        let stale_speed: Vec<i64> = self
            .speed_last_seen
            .iter()
            .filter_map(|(&tid, &ts)| if ts < cutoff_ts_ms { Some(tid) } else { None })
            .collect();
        for tid in stale_speed {
            self.speed_last_seen.remove(&tid);
            self.speed_hist.remove(&tid);
            last_speed_by_tid.remove(&tid);
        }

        let stale_line: HashSet<i64> = self
            .line_last_seen
            .iter()
            .filter_map(|(&tid, &ts)| if ts < cutoff_ts_ms { Some(tid) } else { None })
            .collect();
        if !stale_line.is_empty() {
            for tid in &stale_line {
                self.line_last_seen.remove(tid);
            }
            self.line_anchors
                .retain(|(tid, _), _| !stale_line.contains(tid));
            self.line_last_cross
                .retain(|(tid, _), _| !stale_line.contains(tid));
        }

        let stale_fsm: HashSet<i64> = self
            .fsm_last_seen
            .iter()
            .filter_map(|(&tid, &ts)| if ts < cutoff_ts_ms { Some(tid) } else { None })
            .collect();
        if !stale_fsm.is_empty() {
            for tid in &stale_fsm {
                self.fsm_last_seen.remove(tid);
                self.world_trajectories.remove(tid);
                self.last_world_by_tid.remove(tid);
            }
            self.fsm_entries
                .retain(|(tid, _, _), _| !stale_fsm.contains(tid));
        }
    }

    fn totals_snapshot(&self) -> HashMap<String, HashMap<String, HashMap<i64, usize>>> {
        let mut out = HashMap::with_capacity(self.cfg.counting_lines.len());
        for (idx, line) in self.cfg.counting_lines.iter().enumerate() {
            let mut dir_map = HashMap::with_capacity(2);
            dir_map.insert(line.in_label.clone(), self.line_totals[idx][0].clone());
            dir_map.insert(line.out_label.clone(), self.line_totals[idx][1].clone());
            out.insert(line.line_id.clone(), dir_map);
        }
        out
    }
}

struct CompactOverlayItem {
    tid: i64,
    class_id: i64,
    x1: i64,
    y1: i64,
    x2: i64,
    y2: i64,
    spd_int: i64,
    vx: f32,
    vy: f32,
    world_x: f32,
    world_y: f32,
    world_usable: bool,
}

type CompactStepResultTuple = (
    usize,
    Vec<CompactOverlayItem>,
    Vec<RustFlowEventTuple>,
    Vec<RustViolationEventTuple>,
    Option<Vec<TrackOutputTuple>>,
);

type CamStepResultTuple = (
    usize,
    Vec<OverlayRowTuple>,
    Vec<RustFlowEventTuple>,
    Vec<RustViolationEventTuple>,
    Option<Vec<TrackOutputTuple>>,
);

struct CamSlot {
    frame_wh: (i64, i64),
    phase: i64,
    tracker: RustUnifiedTracker,
    analytics: Option<RustCamAnalytics>,
    last_speed_by_tid: HashMap<i64, f64>,
    kinematics: HashMap<i64, (f64, f64, f64, f64, f64)>,
    scratch_active_k: HashSet<i64>,
}

impl CamSlot {
    #[allow(clippy::too_many_arguments)]
    fn step_compact(
        &mut self,
        dets: Vec<DetectionInput>,
        frame_idx: i64,
        ts_ms: i64,
        t_sec: f64,
        did_detect: bool,
        stride: i64,
        analytics_on_detect_only: bool,
        need_reid: bool,
        build_overlay: bool,
    ) -> Result<CompactStepResultTuple, String> {
        let tracks = if did_detect {
            self.tracker
                .update(dets, frame_idx, ts_ms, Some(self.frame_wh), None)?
        } else {
            self.tracker
                .predict_only(frame_idx, ts_ms, Some(self.frame_wh), true, None)
        };
        let n_tracks = tracks.len();
        let crowd_skip_ana =
            n_tracks > 100 && (((frame_idx + self.phase) / stride.max(1)) & 1) == 1;
        let run_analytics = !analytics_on_detect_only || (did_detect && !crowd_skip_ana);

        let (flow_events, violation_events) = if run_analytics {
            if let Some(ana) = self.analytics.as_mut() {
                ana.process_frame(&tracks, frame_idx, ts_ms, &mut self.last_speed_by_tid)
            } else {
                (Vec::new(), Vec::new())
            }
        } else {
            (Vec::new(), Vec::new())
        };

        let overlay_items = if build_overlay {
            let mut rows = Vec::with_capacity(n_tracks);
            self.scratch_active_k.clear();
            for tr in &tracks {
                if tr.time_since_update > 0 || (tr.hits < 2 && tr.conf < 0.30) {
                    continue;
                }
                let tid = tr.track_id;
                self.scratch_active_k.insert(tid);
                let x1 = tr.xyxy[0];
                let y1 = tr.xyxy[1];
                let x2 = tr.xyxy[2];
                let y2 = tr.xyxy[3];
                let cx = 0.5 * (x1 + x2);
                let cy = 0.5 * (y1 + y2);
                let (vx, vy) = if let Some(&(pcx, pcy, pt, pvx, pvy)) = self.kinematics.get(&tid) {
                    let dt_s = t_sec - pt;
                    if (0.005..=0.5).contains(&dt_s) {
                        let ivx = ((cx - pcx) / dt_s).clamp(-1200.0, 1200.0);
                        let ivy = ((cy - pcy) / dt_s).clamp(-1200.0, 1200.0);
                        (0.55 * ivx + 0.45 * pvx, 0.55 * ivy + 0.45 * pvy)
                    } else {
                        (0.0, 0.0)
                    }
                } else {
                    (0.0, 0.0)
                };
                self.kinematics.insert(tid, (cx, cy, t_sec, vx, vy));
                let spd_int = self.last_speed_by_tid.get(&tid).map_or(-1, |v| *v as i64);
                let (wx, wy, w_usable) = if let Some(ana) = self.analytics.as_ref() {
                    if run_analytics {
                        ana.last_world_by_tid
                            .get(&tid)
                            .copied()
                            .unwrap_or((0.0, 0.0, false))
                    } else if need_reid {
                        let (raw_xy, _in_roi, usable) = ana.evaluate_point(cx, y2);
                        match raw_xy {
                            Some((xm, ym)) => (xm, ym, usable),
                            None => (0.0, 0.0, false),
                        }
                    } else {
                        (0.0, 0.0, false)
                    }
                } else {
                    (0.0, 0.0, false)
                };
                rows.push(CompactOverlayItem {
                    tid,
                    class_id: tr.class_id,
                    x1: x1 as i64,
                    y1: y1 as i64,
                    x2: x2 as i64,
                    y2: y2 as i64,
                    spd_int,
                    vx: (vx as i64) as f32,
                    vy: (vy as i64) as f32,
                    world_x: wx as f32,
                    world_y: wy as f32,
                    world_usable: w_usable,
                });
            }
            let active_set = &self.scratch_active_k;
            self.kinematics.retain(|k, _| active_set.contains(k));
            rows
        } else {
            Vec::new()
        };

        let reid_tracks = if need_reid {
            Some(
                tracks
                    .into_iter()
                    .map(|r| {
                        (
                            r.track_id,
                            (r.xyxy[0], r.xyxy[1], r.xyxy[2], r.xyxy[3]),
                            r.conf,
                            r.class_id,
                            r.age_frames,
                            r.time_since_update,
                            r.hits,
                            (r.foot_xy[0], r.foot_xy[1]),
                            r.is_occluded,
                        )
                    })
                    .collect(),
            )
        } else {
            None
        };

        Ok((
            n_tracks,
            overlay_items,
            flow_events,
            violation_events,
            reid_tracks,
        ))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        dets: Vec<DetectionInput>,
        frame_idx: i64,
        ts_ms: i64,
        t_sec: f64,
        did_detect: bool,
        stride: i64,
        analytics_on_detect_only: bool,
        need_reid: bool,
        build_overlay: bool,
    ) -> Result<CamStepResultTuple, String> {
        let (n_tracks, items, flows, viols, reid) = self.step_compact(
            dets,
            frame_idx,
            ts_ms,
            t_sec,
            did_detect,
            stride,
            analytics_on_detect_only,
            need_reid,
            build_overlay,
        )?;
        let ov_rows = items
            .into_iter()
            .map(|it| {
                (
                    it.tid,
                    it.class_id,
                    it.x1,
                    it.y1,
                    it.x2,
                    it.y2,
                    if it.spd_int >= 0 {
                        Some(it.spd_int)
                    } else {
                        None
                    },
                    it.vx as f64,
                    it.vy as f64,
                )
            })
            .collect();
        Ok((n_tracks, ov_rows, flows, viols, reid))
    }
}

fn parse_i64_vec(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<i64>> {
    let seq = obj.cast::<pyo3::types::PySequence>()?;
    let n = seq.len()?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(extract_strict_i64(&seq.get_item(i)?, ctx)?);
    }
    Ok(out)
}

fn parse_pts_vec(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<(f64, f64)>> {
    let seq = obj.cast::<pyo3::types::PySequence>()?;
    let n = seq.len()?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let pair = seq.get_item(i)?;
        let ps = pair.cast::<pyo3::types::PySequence>()?;
        if ps.len()? != 2 {
            return Err(PyValueError::new_err(format!("{ctx}: expected 2D point")));
        }
        let x = extract_strict_f64(&ps.get_item(0)?, ctx)?;
        let y = extract_strict_f64(&ps.get_item(1)?, ctx)?;
        out.push((x, y));
    }
    Ok(out)
}

fn parse_analytics_config(d: &Bound<'_, PyDict>, frame_wh: (i64, i64)) -> PyResult<AnalyticsConfig> {
    let fw = frame_wh.0.max(1) as f64;
    let fh = frame_wh.1.max(1) as f64;
    let camera_id: String = match d.get_item("camera_id")? {
        Some(v) => v.extract()?,
        None => return Err(PyValueError::new_err("analytics_config.camera_id required")),
    };
    let ref_w = dict_get_f64(d, "reference_width", fw)?;
    let ref_h = dict_get_f64(d, "reference_height", fh)?;
    let scale_to_ref = (fw / ref_w.max(1.0)).min(fh / ref_h.max(1.0));

    let mut h = [0.0f64; 9];
    let h_obj = d
        .get_item("homography_matrix")?
        .ok_or_else(|| PyValueError::new_err("analytics_config.homography_matrix required"))?;
    let h_seq = h_obj.cast::<pyo3::types::PySequence>()?;
    if h_seq.len()? != 9 {
        return Err(PyValueError::new_err(
            "analytics_config.homography_matrix must have 9 floats",
        ));
    }
    for (i, slot) in h.iter_mut().enumerate() {
        *slot = extract_strict_f64(&h_seq.get_item(i)?, "homography_matrix")?;
    }

    let speed_roi_px: Vec<(f64, f64)> = match d.get_item("speed_roi_norm")? {
        Some(v) if !v.is_none() => parse_pts_vec(&v, "speed_roi_norm")?
            .into_iter()
            .map(|(x, y)| (x * fw, y * fh))
            .collect(),
        _ => Vec::new(),
    };
    let speed_roi_bbox = polygon_bbox(&speed_roi_px);

    let speed_def = SpeedAnalyticsCfg::default();
    let speed = match d.get_item("speed")? {
        Some(v) if !v.is_none() => {
            let sd = v.cast::<PyDict>()?;
            SpeedAnalyticsCfg {
                window_sec: dict_get_f64(sd, "window_sec", speed_def.window_sec)?,
                min_window_sec: dict_get_f64(sd, "min_window_sec", speed_def.min_window_sec)?,
                min_samples: dict_get_usize(sd, "min_samples", speed_def.min_samples)?,
                min_pair_dt_sec: dict_get_f64(sd, "min_pair_dt_sec", speed_def.min_pair_dt_sec)?,
                max_meters_per_pixel: dict_get_f64(
                    sd,
                    "max_meters_per_pixel",
                    speed_def.max_meters_per_pixel,
                )?,
                max_plausible_kmh: dict_get_f64(
                    sd,
                    "max_plausible_kmh",
                    speed_def.max_plausible_kmh,
                )?,
            }
        }
        _ => speed_def,
    };

    let ref_scale = (fw / ref_w.max(1.0)).min(fh / ref_h.max(1.0));
    let mut counting_lines = Vec::new();
    if let Some(lines_obj) = d.get_item("counting_lines")? {
        let seq = lines_obj.cast::<PyList>()?;
        for item in seq.iter() {
            let ld = item.cast::<PyDict>()?;
            let line_id: String = ld
                .get_item("line_id")?
                .ok_or_else(|| PyValueError::new_err("counting_line.line_id required"))?
                .extract()?;
            let p1_seq = ld
                .get_item("p1_norm")?
                .ok_or_else(|| PyValueError::new_err("counting_line.p1_norm required"))?;
            let p1_s = p1_seq.cast::<pyo3::types::PySequence>()?;
            let p2_seq = ld
                .get_item("p2_norm")?
                .ok_or_else(|| PyValueError::new_err("p2_norm"))?;
            let p2_s = p2_seq.cast::<pyo3::types::PySequence>()?;
            let ax = extract_strict_f64(&p1_s.get_item(0)?, "p1_norm")? * fw;
            let ay = extract_strict_f64(&p1_s.get_item(1)?, "p1_norm")? * fh;
            let bx = extract_strict_f64(&p2_s.get_item(0)?, "p2_norm")? * fw;
            let by = extract_strict_f64(&p2_s.get_item(1)?, "p2_norm")? * fh;
            let in_label: String = match ld.get_item("in_label")? {
                Some(v) => v.extract()?,
                None => "in".to_string(),
            };
            let out_label: String = match ld.get_item("out_label")? {
                Some(v) => v.extract()?,
                None => "out".to_string(),
            };
            let countable_classes = match ld.get_item("countable_classes")? {
                Some(v) => parse_i64_vec(&v, "countable_classes")?,
                None => vec![0, 1, 2, 3, 4],
            };
            let cooldown_sec = dict_get_f64(ld, "cooldown_sec", 3.0)?;
            let min_step_px = dict_get_f64(ld, "min_step_px", 1.0)? * ref_scale;
            counting_lines.push(CountingLineCfg {
                line_id,
                a: (ax, ay),
                b: (bx, by),
                in_label,
                out_label,
                countable_classes,
                cooldown_sec,
                min_step_px,
            });
        }
    }

    let mut lane_zones = Vec::new();
    if let Some(lanes_obj) = d.get_item("lane_zones")? {
        let seq = lanes_obj.cast::<PyList>()?;
        for item in seq.iter() {
            let zd = item.cast::<PyDict>()?;
            let zone_id: String = zd
                .get_item("zone_id")?
                .ok_or_else(|| PyValueError::new_err("lane_zone.zone_id"))?
                .extract()?;
            let poly_px: Vec<(f64, f64)> = parse_pts_vec(
                &zd.get_item("polygon_norm")?
                    .ok_or_else(|| PyValueError::new_err("lane_zone.polygon_norm"))?,
                "polygon_norm",
            )?
            .into_iter()
            .map(|(x, y)| (x * fw, y * fh))
            .collect();
            let bbox = polygon_bbox(&poly_px);
            let allowed_classes = match zd.get_item("allowed_classes")? {
                Some(v) => parse_i64_vec(&v, "allowed_classes")?,
                None => vec![0, 1, 2, 3, 4],
            };
            let unit_dir = match zd.get_item("allowed_direction_world")? {
                Some(v) if !v.is_none() => {
                    let s = v.cast::<pyo3::types::PySequence>()?;
                    let dx = extract_strict_f64(&s.get_item(0)?, "allowed_direction_world")?;
                    let dy = extract_strict_f64(&s.get_item(1)?, "allowed_direction_world")?;
                    let norm = dx.hypot(dy);
                    if norm > 1e-9 {
                        Some((dx / norm, dy / norm))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let speed_limit_kmh = match zd.get_item("speed_limit_kmh")? {
                Some(v) if !v.is_none() => Some(extract_strict_f64(&v, "speed_limit_kmh")?),
                _ => None,
            };
            lane_zones.push(LaneZoneCfg {
                zone_id,
                poly_px,
                bbox,
                allowed_classes,
                unit_dir,
                speed_limit_kmh,
            });
        }
    }

    let mut no_stop_zones = Vec::new();
    if let Some(ns_obj) = d.get_item("no_stop_zones")? {
        let seq = ns_obj.cast::<PyList>()?;
        for item in seq.iter() {
            let nsd = item.cast::<PyDict>()?;
            let zone_id: String = nsd
                .get_item("zone_id")?
                .ok_or_else(|| PyValueError::new_err("no_stop.zone_id"))?
                .extract()?;
            let poly_px: Vec<(f64, f64)> = parse_pts_vec(
                &nsd.get_item("polygon_norm")?
                    .ok_or_else(|| PyValueError::new_err("no_stop.polygon_norm"))?,
                "polygon_norm",
            )?
            .into_iter()
            .map(|(x, y)| (x * fw, y * fh))
            .collect();
            let bbox = polygon_bbox(&poly_px);
            let applicable_classes = match nsd.get_item("applicable_classes")? {
                Some(v) => parse_i64_vec(&v, "applicable_classes")?,
                None => vec![0, 1, 2, 3],
            };
            let dwell_threshold_sec = dict_get_f64(nsd, "dwell_threshold_sec", 5.0)?;
            no_stop_zones.push(NoStopZoneCfg {
                zone_id,
                poly_px,
                bbox,
                applicable_classes,
                dwell_threshold_sec,
            });
        }
    }

    let vdef = ViolationRulesCfg::default();
    let violations = match d.get_item("violations")? {
        Some(v) if !v.is_none() => {
            let vd = v.cast::<PyDict>()?;
            ViolationRulesCfg {
                wrong_way_min_angle_deg: dict_get_f64(
                    vd,
                    "wrong_way_min_angle_deg",
                    vdef.wrong_way_min_angle_deg,
                )?,
                wrong_way_min_frames: dict_get_usize(
                    vd,
                    "wrong_way_min_frames",
                    vdef.wrong_way_min_frames,
                )?,
                wrong_way_min_dist_m: dict_get_f64(
                    vd,
                    "wrong_way_min_dist_m",
                    vdef.wrong_way_min_dist_m,
                )?,
                wrong_way_window_sec: dict_get_f64(
                    vd,
                    "wrong_way_window_sec",
                    vdef.wrong_way_window_sec,
                )?,
                wrong_lane_min_sec: dict_get_f64(
                    vd,
                    "wrong_lane_min_sec",
                    vdef.wrong_lane_min_sec,
                )?,
                wrong_lane_min_frames: dict_get_usize(
                    vd,
                    "wrong_lane_min_frames",
                    vdef.wrong_lane_min_frames,
                )?,
                illegal_stop_max_kmh: dict_get_f64(
                    vd,
                    "illegal_stop_max_kmh",
                    vdef.illegal_stop_max_kmh,
                )?,
                illegal_stop_max_drift_m: dict_get_f64(
                    vd,
                    "illegal_stop_max_drift_m",
                    vdef.illegal_stop_max_drift_m,
                )?,
                illegal_stop_min_frames: dict_get_usize(
                    vd,
                    "illegal_stop_min_frames",
                    vdef.illegal_stop_min_frames,
                )?,
                overspeed_tolerance_kmh: dict_get_f64(
                    vd,
                    "overspeed_tolerance_kmh",
                    vdef.overspeed_tolerance_kmh,
                )?,
                overspeed_min_frames: dict_get_usize(
                    vd,
                    "overspeed_min_frames",
                    vdef.overspeed_min_frames,
                )?,
                overspeed_applicable_classes: match vd.get_item("overspeed_applicable_classes")? {
                    Some(x) => parse_i64_vec(&x, "overspeed_applicable_classes")?,
                    None => vdef.overspeed_applicable_classes,
                },
                lane_applicable_classes: match vd.get_item("lane_applicable_classes")? {
                    Some(x) => parse_i64_vec(&x, "lane_applicable_classes")?,
                    None => vdef.lane_applicable_classes,
                },
                suspect_grace_misses: dict_get_usize(
                    vd,
                    "suspect_grace_misses",
                    vdef.suspect_grace_misses,
                )?,
                resolve_grace_frames: dict_get_usize(
                    vd,
                    "resolve_grace_frames",
                    vdef.resolve_grace_frames,
                )?,
            }
        }
        _ => vdef,
    };

    Ok(AnalyticsConfig {
        camera_id,
        default_speed_limit_kmh: dict_get_f64(d, "default_speed_limit_kmh", 60.0)?,
        track_stale_sec: dict_get_f64(d, "track_stale_sec", 2.0)?,
        homography: HomographyState {
            h,
            scale_to_ref,
            speed_roi_px,
            speed_roi_bbox,
        },
        speed,
        counting_lines,
        lane_zones,
        no_stop_zones,
        violations,
    })
}

#[pyclass(name = "RustMultiCamEngine")]
pub struct PyRustMultiCamEngine {
    cams: Vec<Mutex<CamSlot>>,
    pool: Option<rayon::ThreadPool>,
}

#[pymethods]
impl PyRustMultiCamEngine {
    #[new]
    #[pyo3(signature = (cam_specs, num_threads=None))]
    fn new(cam_specs: Vec<Bound<'_, PyDict>>, num_threads: Option<usize>) -> PyResult<Self> {
        let pool = match num_threads {
            Some(0) => return Err(PyValueError::new_err("num_threads must be >= 1")),
            Some(n) => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .map_err(|e| PyValueError::new_err(format!("Failed to build Rayon pool: {e}")))?,
            ),
            None => None,
        };
        let mut cams = Vec::with_capacity(cam_specs.len());
        for spec in cam_specs {
            let wh_obj = spec
                .get_item("frame_wh")?
                .ok_or_else(|| PyValueError::new_err("cam_spec.frame_wh required"))?;
            let frame_wh: (i64, i64) = wh_obj.extract()?;
            let phase = match spec.get_item("detect_phase")? {
                Some(v) if !v.is_none() => extract_strict_i64(&v, "detect_phase")?,
                _ => 0,
            };
            let tracker_cfg = match spec.get_item("tracker_config")? {
                Some(v) if !v.is_none() => parse_tracker_config(v.cast::<PyDict>()?)?,
                _ => TrackerConfig::default(),
            };
            let analytics = match spec.get_item("analytics_config")? {
                Some(v) if !v.is_none() => {
                    Some(RustCamAnalytics::new(parse_analytics_config(v.cast::<PyDict>()?, frame_wh)?))
                }
                _ => None,
            };
            cams.push(Mutex::new(CamSlot {
                frame_wh,
                phase,
                tracker: RustUnifiedTracker::new(tracker_cfg),
                analytics,
                last_speed_by_tid: HashMap::new(),
                kinematics: HashMap::new(),
                scratch_active_k: HashSet::new(),
            }));
        }
        Ok(Self { cams, pool })
    }

    #[pyo3(signature = (
        cam_indices,
        frame_indices,
        ts_ms_list,
        clip_times,
        did_detect,
        det_slot_for_cam,
        detect_stride,
        analytics_on_detect_only,
        need_reid,
        build_overlay,
        det_boxes,
        det_classes,
        det_offsets
    ))]
    #[allow(clippy::too_many_arguments)]
    fn step_batch_packed(
        &self,
        py: Python<'_>,
        cam_indices: Vec<usize>,
        frame_indices: Vec<i64>,
        ts_ms_list: Vec<i64>,
        clip_times: Vec<f64>,
        did_detect: Vec<bool>,
        det_slot_for_cam: Vec<i64>,
        detect_stride: i64,
        analytics_on_detect_only: bool,
        need_reid: bool,
        build_overlay: bool,
        det_boxes: PyReadonlyArray2<'_, f32>,
        det_classes: PyReadonlyArray1<'_, i64>,
        det_offsets: Vec<usize>,
    ) -> PyResult<Vec<CamStepResultTuple>> {
        let compact = self.step_batch_compact_inner(
            py,
            cam_indices,
            frame_indices,
            ts_ms_list,
            clip_times,
            did_detect,
            det_slot_for_cam,
            detect_stride,
            analytics_on_detect_only,
            need_reid,
            build_overlay,
            det_boxes,
            det_classes,
            det_offsets,
        )?;
        Ok(compact
            .into_iter()
            .map(|(n_tracks, items, flows, viols, reid)| {
                let ov_rows = items
                    .into_iter()
                    .map(|it| {
                        (
                            it.tid,
                            it.class_id,
                            it.x1,
                            it.y1,
                            it.x2,
                            it.y2,
                            if it.spd_int >= 0 {
                                Some(it.spd_int)
                            } else {
                                None
                            },
                            it.vx as f64,
                            it.vy as f64,
                        )
                    })
                    .collect();
                (n_tracks, ov_rows, flows, viols, reid)
            })
            .collect())
    }

    #[pyo3(signature = (
        cam_indices,
        frame_indices,
        ts_ms_list,
        clip_times,
        did_detect,
        det_slot_for_cam,
        detect_stride,
        analytics_on_detect_only,
        need_reid,
        build_overlay,
        det_boxes,
        det_classes,
        det_offsets
    ))]
    #[allow(clippy::too_many_arguments)]
    fn step_batch_packed_arrays(
        &self,
        py: Python<'_>,
        cam_indices: Vec<usize>,
        frame_indices: Vec<i64>,
        ts_ms_list: Vec<i64>,
        clip_times: Vec<f64>,
        did_detect: Vec<bool>,
        det_slot_for_cam: Vec<i64>,
        detect_stride: i64,
        analytics_on_detect_only: bool,
        need_reid: bool,
        build_overlay: bool,
        det_boxes: PyReadonlyArray2<'_, f32>,
        det_classes: PyReadonlyArray1<'_, i64>,
        det_offsets: Vec<usize>,
    ) -> PyResult<PackedBatchArraysTuple> {
        let compact = self.step_batch_compact_inner(
            py,
            cam_indices,
            frame_indices,
            ts_ms_list,
            clip_times,
            did_detect,
            det_slot_for_cam,
            detect_stride,
            analytics_on_detect_only,
            need_reid,
            build_overlay,
            det_boxes,
            det_classes,
            det_offsets,
        )?;
        let b_len = compact.len();
        let total_ov: usize = compact.iter().map(|c| c.1.len()).sum();

        let mut n_tracks_vec = Vec::with_capacity(b_len);
        let mut ov_i64_flat = Vec::with_capacity(total_ov * 7);
        let mut ov_f32_flat = Vec::with_capacity(total_ov * 4);
        let mut ov_usable_flat = Vec::with_capacity(total_ov);
        let mut ov_offsets = Vec::with_capacity(b_len + 1);
        ov_offsets.push(0);
        let mut flows_all = Vec::with_capacity(b_len);
        let mut viols_all = Vec::with_capacity(b_len);
        let mut reid_all = Vec::with_capacity(b_len);

        let mut cur_off = 0_usize;
        for (n_tracks, items, flows, viols, reid) in compact {
            n_tracks_vec.push(n_tracks);
            for it in &items {
                ov_i64_flat.extend_from_slice(&[
                    it.tid, it.class_id, it.x1, it.y1, it.x2, it.y2, it.spd_int,
                ]);
                ov_f32_flat.extend_from_slice(&[it.vx, it.vy, it.world_x, it.world_y]);
                ov_usable_flat.push(it.world_usable);
            }
            cur_off += items.len();
            ov_offsets.push(cur_off);
            flows_all.push(flows);
            viols_all.push(viols);
            reid_all.push(reid);
        }

        let ov_i64_arr = PyArray1::from_vec(py, ov_i64_flat)
            .reshape([total_ov, 7])?
            .unbind();
        let ov_f32_arr = PyArray1::from_vec(py, ov_f32_flat)
            .reshape([total_ov, 4])?
            .unbind();
        let ov_usable_arr = PyArray1::from_vec(py, ov_usable_flat).unbind();

        Ok((
            n_tracks_vec,
            ov_i64_arr,
            ov_f32_arr,
            ov_usable_arr,
            ov_offsets,
            flows_all,
            viols_all,
            reid_all,
        ))
    }

    #[allow(clippy::type_complexity)]
    fn flow_totals(&self, cam_idx: usize) -> PyResult<HashMap<String, HashMap<String, HashMap<i64, usize>>>> {
        let cam = self
            .cams
            .get(cam_idx)
            .ok_or_else(|| PyValueError::new_err(format!("cam_idx out of bounds: {cam_idx}")))?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Ok(cam
            .analytics
            .as_ref()
            .map(RustCamAnalytics::totals_snapshot)
            .unwrap_or_default())
    }

    fn pop_all_closed_tracks(&self, py: Python<'_>) -> Vec<(usize, Vec<ClosedTrackTuple>)> {
        py.detach(|| {
            let mut out = Vec::new();
            for (idx, cam_m) in self.cams.iter().enumerate() {
                let closed: Vec<ClosedTrackRecord> = cam_m
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .tracker
                    .pop_closed_tracks();
                if !closed.is_empty() {
                    let tuples = closed
                        .into_iter()
                        .map(|c| {
                            (
                                c.track_id,
                                c.class_id,
                                c.start_ts_ms,
                                c.end_ts_ms,
                                c.total_frames,
                            )
                        })
                        .collect();
                    out.push((idx, tuples));
                }
            }
            out
        })
    }

    fn reset(&self) {
        for cam_m in &self.cams {
            let mut cam = cam_m.lock().unwrap_or_else(|e| e.into_inner());
            cam.tracker.reset();
            cam.last_speed_by_tid.clear();
            cam.kinematics.clear();
            if let Some(ana) = cam.analytics.as_mut() {
                ana.reset();
            }
        }
    }
}

impl PyRustMultiCamEngine {
    #[allow(clippy::too_many_arguments)]
    fn step_batch_compact_inner(
        &self,
        py: Python<'_>,
        cam_indices: Vec<usize>,
        frame_indices: Vec<i64>,
        ts_ms_list: Vec<i64>,
        clip_times: Vec<f64>,
        did_detect: Vec<bool>,
        det_slot_for_cam: Vec<i64>,
        detect_stride: i64,
        analytics_on_detect_only: bool,
        need_reid: bool,
        build_overlay: bool,
        det_boxes: PyReadonlyArray2<'_, f32>,
        det_classes: PyReadonlyArray1<'_, i64>,
        det_offsets: Vec<usize>,
    ) -> PyResult<Vec<CompactStepResultTuple>> {
        let b_len = cam_indices.len();
        if frame_indices.len() != b_len
            || ts_ms_list.len() != b_len
            || clip_times.len() != b_len
            || did_detect.len() != b_len
            || det_slot_for_cam.len() != b_len
        {
            return Err(PyValueError::new_err("step_batch_packed batch lengths mismatch"));
        }
        for &cidx in &cam_indices {
            if cidx >= self.cams.len() {
                return Err(PyValueError::new_err(format!("cam_idx out of bounds: {cidx}")));
            }
        }
        if det_boxes.shape().len() != 2 || det_boxes.shape()[1] != 5 {
            return Err(PyValueError::new_err("det_boxes must have shape (N, 5)"));
        }
        if det_classes.shape().len() != 1 || det_classes.shape()[0] != det_boxes.shape()[0] {
            return Err(PyValueError::new_err("det_classes must have shape (N,)"));
        }
        if !det_boxes.is_c_contiguous() || !det_classes.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "det_boxes and det_classes must be C-contiguous",
            ));
        }

        let boxes_slice = det_boxes
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("det_boxes must be C-contiguous: {e}")))?;
        let cls_slice = det_classes
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("det_classes must be C-contiguous: {e}")))?;
        let total_dets = det_classes.len();

        let stride = detect_stride.max(1);
        let jobs: Vec<(usize, i64, i64, f64, bool, i64)> = (0..b_len)
            .map(|k| {
                (
                    cam_indices[k],
                    frame_indices[k],
                    ts_ms_list[k],
                    clip_times[k],
                    did_detect[k],
                    det_slot_for_cam[k],
                )
            })
            .collect();

        let results = py.detach(|| {
            let run_one = |&(cam_idx, frame_idx, ts_ms, t_sec, det_flag, slot): &(
                usize,
                i64,
                i64,
                f64,
                bool,
                i64,
            )| {
                let dets = if det_flag && slot >= 0 {
                    let s_idx = slot as usize;
                    if s_idx + 1 >= det_offsets.len() {
                        return Err(format!("det_offsets out of bounds for slot {s_idx}"));
                    }
                    let start = det_offsets[s_idx];
                    let end = det_offsets[s_idx + 1];
                    if end > total_dets || start > end {
                        return Err(format!("Invalid det_offsets [{start}..{end}]"));
                    }
                    let mut v = Vec::with_capacity(end - start);
                    for (rel_i, &cid_val) in cls_slice[start..end].iter().enumerate() {
                        let base = (start + rel_i) * 5;
                        v.push(DetectionInput {
                            xyxy: [
                                boxes_slice[base] as f64,
                                boxes_slice[base + 1] as f64,
                                boxes_slice[base + 2] as f64,
                                boxes_slice[base + 3] as f64,
                            ],
                            conf: boxes_slice[base + 4] as f64,
                            class_id: cid_val,
                        });
                    }
                    v
                } else {
                    Vec::new()
                };

                let mut cam = self.cams[cam_idx].lock().unwrap_or_else(|e| e.into_inner());
                cam.step_compact(
                    dets,
                    frame_idx,
                    ts_ms,
                    t_sec,
                    det_flag,
                    stride,
                    analytics_on_detect_only,
                    need_reid,
                    build_overlay,
                )
            };

            if jobs.len() <= 4 {
                jobs.iter().map(run_one).collect::<Result<Vec<_>, String>>()
            } else if let Some(pool) = self.pool.as_ref() {
                pool.install(|| jobs.par_iter().map(run_one).collect::<Result<Vec<_>, String>>())
            } else {
                jobs.par_iter()
                    .map(run_one)
                    .collect::<Result<Vec<_>, String>>()
            }
        });
        results.map_err(PyValueError::new_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_analytics_cfg(camera_id: &str) -> AnalyticsConfig {
        AnalyticsConfig {
            camera_id: camera_id.to_string(),
            default_speed_limit_kmh: 50.0,
            track_stale_sec: 2.0,
            homography: HomographyState {
                // Simple identity-like scale: 10 px = 1 meter -> (0.1 * u, 0.1 * v)
                h: [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0],
                scale_to_ref: 1.0,
                speed_roi_px: Vec::new(),
                speed_roi_bbox: None,
            },
            speed: SpeedAnalyticsCfg::default(),
            counting_lines: vec![CountingLineCfg {
                line_id: "line_main".to_string(),
                a: (0.0, 200.0),
                b: (1000.0, 200.0),
                in_label: "in".to_string(),
                out_label: "out".to_string(),
                countable_classes: vec![0, 1, 2, 3, 4],
                cooldown_sec: 3.0,
                min_step_px: 1.0,
            }],
            lane_zones: vec![LaneZoneCfg {
                zone_id: "lane_up".to_string(),
                poly_px: vec![(0.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0), (0.0, 1000.0)],
                bbox: Some((0.0, 0.0, 1000.0, 1000.0)),
                allowed_classes: vec![1],
                unit_dir: Some((0.0, -1.0)),
                speed_limit_kmh: Some(40.0),
            }],
            no_stop_zones: Vec::new(),
            violations: ViolationRulesCfg {
                wrong_way_min_frames: 3,
                overspeed_min_frames: 3,
                wrong_lane_min_frames: 3,
                wrong_lane_min_sec: 0.2,
                ..ViolationRulesCfg::default()
            },
        }
    }

    #[test]
    fn test_multicam_parallel_32cams_220obj_and_analytics_parity() {
        // 1. 32 cameras x 220 detections parallel stress test using Rayon.
        let mut cams: Vec<Mutex<CamSlot>> = (0..32)
            .map(|c| {
                Mutex::new(CamSlot {
                    frame_wh: (1280, 720),
                    phase: (c % 2) as i64,
                    tracker: RustUnifiedTracker::new(TrackerConfig {
                        compute_occlusion: false,
                        oru_require_lost: true,
                        ..TrackerConfig::default()
                    }),
                    analytics: Some(RustCamAnalytics::new(synthetic_analytics_cfg(&format!(
                        "cam_{c:02}"
                    )))),
                    last_speed_by_tid: HashMap::new(),
                    kinematics: HashMap::new(),
                    scratch_active_k: HashSet::new(),
                })
            })
            .collect();

        let step_outs: Vec<CamStepResultTuple> = cams
            .par_iter_mut()
            .enumerate()
            .map(|(c, cam_m)| {
                let cam = cam_m.get_mut().unwrap();
                let mut dets = Vec::with_capacity(220);
                for i in 0..220 {
                    let row = (i / 22) as f64;
                    let col = (i % 22) as f64;
                    let x1 = 40.0 + col * 52.0;
                    let y1 = 40.0 + row * 60.0;
                    dets.push(DetectionInput {
                        xyxy: [x1, y1, x1 + 38.0, y1 + 42.0],
                        conf: 0.85,
                        class_id: ((i + c) % 4) as i64,
                    });
                }
                cam.step(dets, 0, 1000, 1.0, true, 1, false, false, true)
                    .unwrap()
            })
            .collect();

        assert_eq!(step_outs.len(), 32);
        for (n_trks, _ov, _flows, _viols, reid) in &step_outs {
            assert_eq!(*n_trks, 220);
            assert!(reid.is_none());
        }

        // 2. Line crossing + Speed + Overspeed + Wrong-lane + Wrong-way parity test.
        let mut slot = CamSlot {
            frame_wh: (1000, 1000),
            phase: 0,
            tracker: RustUnifiedTracker::new(TrackerConfig {
                min_consecutive_frames: 1,
                instant_confirm_conf: Some(0.5),
                ..TrackerConfig::default()
            }),
            analytics: Some(RustCamAnalytics::new(synthetic_analytics_cfg("cam_test"))),
            last_speed_by_tid: HashMap::new(),
            kinematics: HashMap::new(),
            scratch_active_k: HashSet::new(),
        };

        // Move downward at ~72 km/h (20 m/s = 200 px/s => 20 px per 100 ms), crossing y=200 line
        // with class_id=0 (disallowed in lane_up, moving +y opposite to (0, -1), and >40 km/h).
        let mut total_flows = 0usize;
        let mut viol_types: Vec<String> = Vec::new();
        for f in 0..10 {
            let y2 = 170.0 + (f as f64) * 20.0;
            let det = DetectionInput {
                xyxy: [480.0, y2 - 40.0, 520.0, y2],
                conf: 0.90,
                class_id: 0,
            };
            let (_n, _ov, flows, viols, _reid) = slot
                .step(
                    vec![det],
                    f,
                    1000 + f * 100,
                    (1000 + f * 100) as f64 / 1000.0,
                    true,
                    1,
                    false,
                    false,
                    true,
                )
                .unwrap();
            total_flows += flows.len();
            for v in viols {
                viol_types.push(v.1);
            }
        }
        assert_eq!(total_flows, 1);
        assert!(viol_types.contains(&"WRONG_WAY".to_string()));
        assert!(viol_types.contains(&"WRONG_LANE".to_string()));
        assert!(viol_types.contains(&"OVERSPEED".to_string()));

        if let Some(ana) = slot.analytics.as_mut() {
            assert_eq!(ana.line_totals[0][0].get(&0).copied(), Some(1));
            ana.reset();
            assert!(ana.line_totals[0][0].is_empty());
            assert!(ana.speed_hist.is_empty());
            assert!(ana.fsm_entries.is_empty());
            assert_eq!(ana.last_prune_ts_ms, 0);
        }
    }
}
