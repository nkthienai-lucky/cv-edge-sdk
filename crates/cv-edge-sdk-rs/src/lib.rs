//! PyO3 0.28 bindings exposing PyRustUnifiedTracker and PyRustVectorGallery.

pub mod cbiou;
pub mod gallery;
pub mod kalman;
pub mod lsap;
pub mod multicam;
pub mod tracker;
pub mod yolo_post;

use std::collections::HashMap;
use std::sync::{Mutex, RwLock};

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PySequence};

use gallery::RustVectorGallery;
use kalman::KalmanConfig;
use lsap::LsapScratch;
use multicam::PyRustMultiCamEngine;
use tracker::{DetectionInput, RustUnifiedTracker, TrackerConfig};
use yolo_post::{decode_yolo_batch_slices, postprocess_pre_nms_boxes, SuppressionRules};

pub(crate) type TrackOutputTuple = (
    i64,
    (f64, f64, f64, f64),
    f64,
    i64,
    usize,
    usize,
    usize,
    (f64, f64),
    bool,
);
pub(crate) type ClosedTrackTuple = (i64, i64, i64, i64, usize);
type TrackerArraysTuple = (
    Py<PyArray1<i64>>,
    Py<PyArray2<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<usize>>,
    Py<PyArray1<usize>>,
    Py<PyArray1<usize>>,
    Py<PyArray2<f64>>,
    Py<PyArray1<bool>>,
);
type GalleryHitTuple = (
    String,
    String,
    String,
    String,
    i64,
    i64,
    Option<String>,
    f64,
    (f64, f64),
    Option<Vec<f32>>,
    Option<Vec<f32>>,
);
type SearchHitTuple = (
    String,
    String,
    String,
    String,
    i64,
    i64,
    Option<String>,
    f64,
    (f64, f64),
);

pub(crate) fn extract_strict_f64(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<f64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!("{ctx}: bool is not allowed")));
    }
    let val: f64 = obj.extract()?;
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{ctx}: value must be finite"
        )));
    }
    Ok(val)
}

pub(crate) fn extract_strict_i64(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<i64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!("{ctx}: bool is not allowed")));
    }
    obj.extract()
}

pub(crate) fn dict_get_f64(d: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => extract_strict_f64(&v, key),
        _ => Ok(default),
    }
}

fn dict_get_opt_f64(
    d: &Bound<'_, PyDict>,
    key: &str,
    default: Option<f64>,
) -> PyResult<Option<f64>> {
    match d.get_item(key)? {
        Some(v) if v.is_none() => Ok(None),
        Some(v) => Ok(Some(extract_strict_f64(&v, key)?)),
        None => Ok(default),
    }
}

pub(crate) fn dict_get_usize(d: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!("{key}: bool not allowed")));
            }
            v.extract()
        }
        _ => Ok(default),
    }
}

fn dict_get_opt_usize(
    d: &Bound<'_, PyDict>,
    key: &str,
    default: Option<usize>,
) -> PyResult<Option<usize>> {
    match d.get_item(key)? {
        Some(v) if v.is_none() => Ok(None),
        Some(v) => {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!("{key}: bool not allowed")));
            }
            Ok(Some(v.extract()?))
        }
        None => Ok(default),
    }
}

pub(crate) fn dict_get_bool(d: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => v.extract(),
        _ => Ok(default),
    }
}

fn parse_kalman_config(d: &Bound<'_, PyDict>) -> PyResult<KalmanConfig> {
    let def = KalmanConfig::default();
    let nsa_inv_conf_var = match d.get_item("nsa_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "inv_conf_var",
        _ => def.nsa_inv_conf_var,
    };
    Ok(KalmanConfig {
        sigma_p: dict_get_f64(d, "sigma_p", def.sigma_p)?,
        sigma_s: dict_get_f64(d, "sigma_s", def.sigma_s)?,
        sigma_qp: dict_get_f64(d, "sigma_qp", def.sigma_qp)?,
        sigma_qs: dict_get_f64(d, "sigma_qs", def.sigma_qs)?,
        sigma_qv: dict_get_f64(d, "sigma_qv", def.sigma_qv)?,
        sigma_qvs: dict_get_f64(d, "sigma_qvs", def.sigma_qvs)?,
        use_nsa_kalman: dict_get_bool(d, "use_nsa_kalman", def.use_nsa_kalman)?,
        nsa_alpha_min: dict_get_f64(d, "nsa_alpha_min", def.nsa_alpha_min)?,
        nsa_alpha_max: dict_get_f64(d, "nsa_alpha_max", def.nsa_alpha_max)?,
        coasting_velocity_damping: dict_get_f64(
            d,
            "coasting_velocity_damping",
            def.coasting_velocity_damping,
        )?,
        nsa_inv_conf_var,
        damp_pos_velocity: dict_get_bool(d, "damp_pos_velocity", def.damp_pos_velocity)?,
        min_box_size: dict_get_f64(d, "min_box_size", def.min_box_size)?,
        init_pos_uses_qp: dict_get_bool(d, "init_pos_uses_qp", def.init_pos_uses_qp)?,
    })
}

pub(crate) fn parse_tracker_config(d: &Bound<'_, PyDict>) -> PyResult<TrackerConfig> {
    let def = TrackerConfig::default();
    let kalman = match d.get_item("kalman")? {
        Some(k) if !k.is_none() => parse_kalman_config(k.cast::<PyDict>()?)?,
        _ => def.kalman,
    };
    let buffer_seconds = dict_get_opt_f64(d, "buffer_seconds", def.buffer_seconds)?;
    let size_ratio_max = dict_get_opt_f64(d, "size_ratio_max", def.size_ratio_max)?;
    let instant_confirm_conf =
        dict_get_opt_f64(d, "instant_confirm_conf", def.instant_confirm_conf)?;
    let fast_confirm_conf = dict_get_opt_f64(d, "fast_confirm_conf", def.fast_confirm_conf)?;
    let min_biou_low = dict_get_opt_f64(d, "min_biou_low", def.min_biou_low)?;
    let tentative_beta = dict_get_opt_f64(d, "tentative_beta", def.tentative_beta)?;
    let size_ratio_wh = match d.get_item("size_ratio_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "wh",
        _ => def.size_ratio_wh,
    };
    let class_compat_groups: Option<HashMap<i64, i64>> = match d.get_item("class_compat_groups")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let degenerate_skip = match d.get_item("degenerate_box_policy")? {
        Some(v) if !v.is_none() => v.extract::<String>()? != "raise",
        _ => def.degenerate_skip,
    };
    let half_expand = match d.get_item("biou_expand_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "half",
        _ => def.half_expand,
    };
    let perspective_norm_foot = match d.get_item("perspective_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "norm_foot",
        _ => def.perspective_norm_foot,
    };
    let p2_per_class_deferred = match d.get_item("stage_order_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "p2_per_class_deferred",
        _ => def.p2_per_class_deferred,
    };
    let direction_obs_anchor = match d.get_item("direction_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "obs_anchor",
        _ => def.direction_obs_anchor,
    };
    let oru_obs_anchor_interp = match d.get_item("oru_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "obs_anchor_interp",
        _ => def.oru_obs_anchor_interp,
    };
    let dedup_rank_hits_age_conf = match d.get_item("dedup_rank_mode")? {
        Some(v) if !v.is_none() => v.extract::<String>()? == "hits_age_conf",
        _ => def.dedup_rank_hits_age_conf,
    };
    let lost_pos_vel_damping_min_tsu = dict_get_opt_usize(
        d,
        "lost_pos_vel_damping_min_tsu",
        def.lost_pos_vel_damping_min_tsu,
    )?;
    let stage4_tentative_low_biou = dict_get_opt_f64(
        d,
        "stage4_tentative_low_biou",
        def.stage4_tentative_low_biou,
    )?;

    Ok(TrackerConfig {
        high_conf: dict_get_f64(d, "high_conf", def.high_conf)?,
        conf_low: dict_get_f64(d, "conf_low", def.conf_low)?,
        activation_thres: dict_get_f64(d, "activation_thres", def.activation_thres)?,
        min_consecutive_frames: dict_get_usize(
            d,
            "min_consecutive_frames",
            def.min_consecutive_frames,
        )?,
        instant_confirm_conf,
        fast_confirm_conf,
        tentative_max_miss: dict_get_usize(d, "tentative_max_miss", def.tentative_max_miss)?,
        tentative_iou_threshold: dict_get_f64(
            d,
            "tentative_iou_threshold",
            def.tentative_iou_threshold,
        )?,
        stage3_max_tsu: dict_get_usize(d, "stage3_max_tsu", def.stage3_max_tsu)?,
        lost_track_buffer_frames: dict_get_usize(
            d,
            "lost_track_buffer_frames",
            def.lost_track_buffer_frames,
        )?,
        frame_rate: dict_get_f64(d, "frame_rate", def.frame_rate)?,
        buffer_seconds,
        beta_1: dict_get_f64(d, "beta_1", def.beta_1)?,
        b_base: dict_get_f64(d, "b_base", def.b_base)?,
        min_biou_s1: dict_get_f64(d, "min_biou_s1", def.min_biou_s1)?,
        min_biou_s2: dict_get_f64(d, "min_biou_s2", def.min_biou_s2)?,
        min_biou_s3: dict_get_f64(d, "min_biou_s3", def.min_biou_s3)?,
        occlusion_iou_threshold: dict_get_f64(
            d,
            "occlusion_iou_threshold",
            def.occlusion_iou_threshold,
        )?,
        compute_occlusion: dict_get_bool(d, "compute_occlusion", def.compute_occlusion)?,
        kalman,
        allocate_id_on_confirm: dict_get_bool(
            d,
            "allocate_id_on_confirm",
            def.allocate_id_on_confirm,
        )?,
        enable_stage3_ext: dict_get_bool(d, "enable_stage3_ext", def.enable_stage3_ext)?,
        enable_stage4_low: dict_get_bool(d, "enable_stage4_low", def.enable_stage4_low)?,
        enable_class_voting: dict_get_bool(d, "enable_class_voting", def.enable_class_voting)?,
        enable_dup_suppression: dict_get_bool(
            d,
            "enable_dup_suppression",
            def.enable_dup_suppression,
        )?,
        enable_spawn_guard: dict_get_bool(d, "enable_spawn_guard", def.enable_spawn_guard)?,
        clip_to_frame: dict_get_bool(d, "clip_to_frame", def.clip_to_frame)?,
        emit_coasting_on_predict_only: dict_get_bool(
            d,
            "emit_coasting_on_predict_only",
            def.emit_coasting_on_predict_only,
        )?,
        degenerate_skip,
        perspective_enabled: dict_get_bool(d, "perspective_enabled", def.perspective_enabled)?,
        perspective_norm_foot,
        y_horizon: dict_get_f64(d, "y_horizon", def.y_horizon)?,
        y_near: dict_get_f64(d, "y_near", def.y_near)?,
        ocm_weight: dict_get_f64(d, "ocm_weight", def.ocm_weight)?,
        lost_vel_damping: dict_get_f64(d, "lost_vel_damping", def.lost_vel_damping)?,
        lost_pos_vel_damping_min_tsu,
        enable_oru: dict_get_bool(d, "enable_oru", def.enable_oru)?,
        oru_obs_anchor_interp,
        oru_require_lost: dict_get_bool(d, "oru_require_lost", def.oru_require_lost)?,
        direction_gate_enabled: dict_get_bool(
            d,
            "direction_gate_enabled",
            def.direction_gate_enabled,
        )?,
        direction_obs_anchor,
        min_direction_speed_px: dict_get_f64(
            d,
            "min_direction_speed_px",
            def.min_direction_speed_px,
        )?,
        cos_thres: dict_get_f64(d, "cos_thres", def.cos_thres)?,
        half_expand,
        p2_per_class_deferred,
        cross_class_matching: dict_get_bool(d, "cross_class_matching", def.cross_class_matching)?,
        cross_class_min_biou: dict_get_f64(d, "cross_class_min_biou", def.cross_class_min_biou)?,
        class_compat_groups,
        size_ratio_max,
        size_ratio_wh,
        require_positive_biou: dict_get_bool(
            d,
            "require_positive_biou",
            def.require_positive_biou,
        )?,
        cmc_after_predict: dict_get_bool(d, "cmc_after_predict", def.cmc_after_predict)?,
        stage4_low_include_lost: dict_get_bool(
            d,
            "stage4_low_include_lost",
            def.stage4_low_include_lost,
        )?,
        min_biou_low,
        tentative_beta,
        stage4_tentative_low_biou,
        occlusion_strict_gt: dict_get_bool(d, "occlusion_strict_gt", def.occlusion_strict_gt)?,
        closed_track_confirmed_stats: dict_get_bool(
            d,
            "closed_track_confirmed_stats",
            def.closed_track_confirmed_stats,
        )?,
        min_lost_buffer_frames: dict_get_usize(
            d,
            "min_lost_buffer_frames",
            def.min_lost_buffer_frames,
        )?,
        per_class_order: dict_get_bool(d, "per_class_order", def.per_class_order)?,
        clip_predicted_boxes: dict_get_bool(d, "clip_predicted_boxes", def.clip_predicted_boxes)?,
        match_high_uses_activation_floor: dict_get_bool(
            d,
            "match_high_uses_activation_floor",
            def.match_high_uses_activation_floor,
        )?,
        class_vote_decay: dict_get_f64(d, "class_vote_decay", def.class_vote_decay)?,
        dedup_before_spawn: dict_get_bool(d, "dedup_before_spawn", def.dedup_before_spawn)?,
        dedup_active_only: dict_get_bool(d, "dedup_active_only", def.dedup_active_only)?,
        dedup_rank_hits_age_conf,
        spawn_nested_guard: dict_get_bool(d, "spawn_nested_guard", def.spawn_nested_guard)?,
        spawn_overlap_iou_max: dict_get_f64(d, "spawn_overlap_iou_max", def.spawn_overlap_iou_max)?,
        dup_track_iou_thres: dict_get_f64(d, "dup_track_iou_thres", def.dup_track_iou_thres)?,
        dup_track_nested_iou: dict_get_f64(d, "dup_track_nested_iou", def.dup_track_nested_iou)?,
        dup_track_nested_iomin: dict_get_f64(
            d,
            "dup_track_nested_iomin",
            def.dup_track_nested_iomin,
        )?,
    })
}

fn parse_warp(affine_warp: Option<&Bound<'_, PyAny>>) -> PyResult<Option<[[f64; 3]; 2]>> {
    let Some(w_obj) = affine_warp else {
        return Ok(None);
    };
    if w_obj.is_none() {
        return Ok(None);
    }
    let rows = w_obj.cast::<PySequence>()?;
    if rows.len()? != 2 {
        return Err(PyValueError::new_err("affine_warp must have shape (2, 3)"));
    }
    let mut mat = [[0.0_f64; 3]; 2];
    for (r, row_slot) in mat.iter_mut().enumerate() {
        let row_obj = rows.get_item(r)?;
        let cols = row_obj.cast::<PySequence>()?;
        if cols.len()? != 3 {
            return Err(PyValueError::new_err("affine_warp must have shape (2, 3)"));
        }
        for (c, cell) in row_slot.iter_mut().enumerate() {
            *cell = extract_strict_f64(&cols.get_item(c)?, "affine_warp")?;
        }
    }
    Ok(Some(mat))
}

fn parse_float_vec(seq_obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<f64>> {
    use pyo3::buffer::PyBuffer;

    if let Ok(buf) = PyBuffer::<f32>::get(seq_obj) {
        if buf.dimensions() != 1 {
            return Err(PyValueError::new_err(format!(
                "{ctx}: expected 1-D vector, got {}D",
                buf.dimensions()
            )));
        }
        if let Some(slice) = buf.as_slice(seq_obj.py()) {
            return Ok(slice.iter().map(|ro| ro.get() as f64).collect());
        }
        return Ok(buf
            .to_vec(seq_obj.py())?
            .into_iter()
            .map(|v| v as f64)
            .collect());
    }
    if let Ok(buf) = PyBuffer::<f64>::get(seq_obj) {
        if buf.dimensions() != 1 {
            return Err(PyValueError::new_err(format!(
                "{ctx}: expected 1-D vector, got {}D",
                buf.dimensions()
            )));
        }
        if let Some(slice) = buf.as_slice(seq_obj.py()) {
            return Ok(slice.iter().map(|ro| ro.get()).collect());
        }
        return buf.to_vec(seq_obj.py());
    }
    let seq = seq_obj.cast::<PySequence>()?;
    let n = seq.len()?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let item = seq.get_item(i)?;
        out.push(extract_strict_f64(&item, ctx)?);
    }
    Ok(out)
}

#[pyclass]
pub struct PyRustUnifiedTracker {
    inner: Mutex<RustUnifiedTracker>,
}

#[pymethods]
impl PyRustUnifiedTracker {
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let cfg = match config {
            Some(d) => parse_tracker_config(d)?,
            None => TrackerConfig::default(),
        };
        Ok(Self {
            inner: Mutex::new(RustUnifiedTracker::new(cfg)),
        })
    }

    fn reset(&self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).reset();
    }

    #[getter]
    fn alive_track_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alive_track_count()
    }

    #[getter]
    fn pending_track_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_track_count()
    }

    #[pyo3(signature = (detections, frame_idx, ts_ms, frame_wh=None, affine_warp=None))]
    fn update(
        &self,
        py: Python<'_>,
        detections: &Bound<'_, PyList>,
        frame_idx: i64,
        ts_ms: i64,
        frame_wh: Option<(i64, i64)>,
        affine_warp: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<TrackOutputTuple>> {
        let mut parsed = Vec::with_capacity(detections.len());
        for (idx, item) in detections.iter().enumerate() {
            let tup = item.cast::<PySequence>()?;
            if tup.len()? != 3 {
                return Err(PyValueError::new_err(format!(
                    "CV_TRACK_001: Detection[{idx}] must be (xyxy, conf, class_id)"
                )));
            }
            let box_seq_obj = tup.get_item(0)?;
            let box_seq = box_seq_obj.cast::<PySequence>()?;
            if box_seq.len()? != 4 {
                return Err(PyValueError::new_err(format!(
                    "CV_TRACK_001: Detection[{idx}] xyxy must have length 4"
                )));
            }
            let xyxy = [
                extract_strict_f64(&box_seq.get_item(0)?, "CV_TRACK_001: xyxy[0]")?,
                extract_strict_f64(&box_seq.get_item(1)?, "CV_TRACK_001: xyxy[1]")?,
                extract_strict_f64(&box_seq.get_item(2)?, "CV_TRACK_001: xyxy[2]")?,
                extract_strict_f64(&box_seq.get_item(3)?, "CV_TRACK_001: xyxy[3]")?,
            ];
            let conf = extract_strict_f64(&tup.get_item(1)?, "CV_TRACK_001: conf")?;
            let class_id = extract_strict_i64(&tup.get_item(2)?, "CV_TRACK_001: class_id")?;
            parsed.push(DetectionInput {
                xyxy,
                conf,
                class_id,
            });
        }
        let warp = parse_warp(affine_warp)?;
        let out = py
            .detach(|| {
                let mut tracker = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                tracker.update(parsed, frame_idx, ts_ms, frame_wh, warp)
            })
            .map_err(PyValueError::new_err)?;
        Ok(out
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
            .collect())
    }

    #[pyo3(signature = (frame_idx, ts_ms, frame_wh=None, is_stride_skip=false, affine_warp=None))]
    fn predict_only(
        &self,
        py: Python<'_>,
        frame_idx: i64,
        ts_ms: i64,
        frame_wh: Option<(i64, i64)>,
        is_stride_skip: bool,
        affine_warp: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<TrackOutputTuple>> {
        let warp = parse_warp(affine_warp)?;
        let out = py.detach(|| {
            let mut tracker = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            tracker.predict_only(frame_idx, ts_ms, frame_wh, is_stride_skip, warp)
        });
        Ok(out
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
            .collect())
    }

    #[pyo3(signature = (boxes, scores, class_ids, frame_idx, ts_ms, frame_wh=None, affine_warp=None))]
    #[allow(clippy::too_many_arguments)]
    fn update_arrays(
        &self,
        py: Python<'_>,
        boxes: PyReadonlyArray2<'_, f32>,
        scores: PyReadonlyArray1<'_, f32>,
        class_ids: PyReadonlyArray1<'_, i64>,
        frame_idx: i64,
        ts_ms: i64,
        frame_wh: Option<(i64, i64)>,
        affine_warp: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<TrackerArraysTuple> {
        let shape = boxes.shape();
        if shape.len() != 2 || shape[1] != 4 {
            return Err(PyValueError::new_err("CV_TRACK_001: boxes must have shape (N, 4)"));
        }
        let n = shape[0];
        if scores.len() != n || class_ids.len() != n {
            return Err(PyValueError::new_err("CV_TRACK_001: scores/class_ids length mismatch"));
        }
        if !boxes.is_c_contiguous() || !scores.is_c_contiguous() || !class_ids.is_c_contiguous() {
            return Err(PyValueError::new_err("CV_TRACK_001: inputs must be C-contiguous"));
        }
        let b_slice = boxes
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("CV_TRACK_001: boxes must be C-contiguous: {e}")))?;
        let s_slice = scores
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("CV_TRACK_001: scores must be C-contiguous: {e}")))?;
        let c_slice = class_ids
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("CV_TRACK_001: class_ids must be C-contiguous: {e}")))?;

        let mut parsed = Vec::with_capacity(n);
        for i in 0..n {
            let base = i * 4;
            let xyxy = [
                b_slice[base] as f64,
                b_slice[base + 1] as f64,
                b_slice[base + 2] as f64,
                b_slice[base + 3] as f64,
            ];
            let conf = s_slice[i] as f64;
            if !xyxy.iter().all(|v| v.is_finite()) || !conf.is_finite() || conf < 0.0 {
                return Err(PyValueError::new_err(format!("CV_TRACK_001: Detection[{i}] invalid")));
            }
            parsed.push(DetectionInput {
                xyxy,
                conf,
                class_id: c_slice[i],
            });
        }
        let warp = parse_warp(affine_warp)?;
        let out = py
            .detach(|| {
                let mut tracker = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                tracker.update(parsed, frame_idx, ts_ms, frame_wh, warp)
            })
            .map_err(PyValueError::new_err)?;

        let m = out.len();
        let mut tids = Vec::with_capacity(m);
        let mut xyxy_flat = Vec::with_capacity(m * 4);
        let mut confs = Vec::with_capacity(m);
        let mut cids = Vec::with_capacity(m);
        let mut ages = Vec::with_capacity(m);
        let mut tsus = Vec::with_capacity(m);
        let mut hits = Vec::with_capacity(m);
        let mut feet_flat = Vec::with_capacity(m * 2);
        let mut occs = Vec::with_capacity(m);
        for r in out {
            tids.push(r.track_id);
            xyxy_flat.extend_from_slice(&r.xyxy);
            confs.push(r.conf);
            cids.push(r.class_id);
            ages.push(r.age_frames);
            tsus.push(r.time_since_update);
            hits.push(r.hits);
            feet_flat.extend_from_slice(&r.foot_xy);
            occs.push(r.is_occluded);
        }

        Ok((
            PyArray1::from_vec(py, tids).unbind(),
            PyArray1::from_vec(py, xyxy_flat).reshape([m, 4])?.unbind(),
            PyArray1::from_vec(py, confs).unbind(),
            PyArray1::from_vec(py, cids).unbind(),
            PyArray1::from_vec(py, ages).unbind(),
            PyArray1::from_vec(py, tsus).unbind(),
            PyArray1::from_vec(py, hits).unbind(),
            PyArray1::from_vec(py, feet_flat).reshape([m, 2])?.unbind(),
            PyArray1::from_vec(py, occs).unbind(),
        ))
    }

    fn pop_closed_tracks(&self) -> Vec<ClosedTrackTuple> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_closed_tracks()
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
            .collect()
    }

    fn flush_closed(&self) -> Vec<ClosedTrackTuple> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .flush_closed()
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
            .collect()
    }
}

#[pyclass]
pub struct PyRustVectorGallery {
    inner: RwLock<RustVectorGallery>,
}

#[pymethods]
impl PyRustVectorGallery {
    #[new]
    #[pyo3(signature = (dim=512, max_entries=None, part_layout="half_split"))]
    fn new(dim: usize, max_entries: Option<usize>, part_layout: &str) -> PyResult<Self> {
        let inner =
            RustVectorGallery::new(dim, max_entries, part_layout).map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: RwLock::new(inner),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (uid, global_id, camera_id, class_label, t_start_ms, t_end_ms, emb, alt_emb=None, part_vis=(1.0, 1.0), exact_key=None))]
    fn upsert(
        &self,
        py: Python<'_>,
        uid: String,
        global_id: String,
        camera_id: String,
        class_label: String,
        t_start_ms: i64,
        t_end_ms: i64,
        emb: &Bound<'_, PyAny>,
        alt_emb: Option<&Bound<'_, PyAny>>,
        part_vis: (f64, f64),
        exact_key: Option<String>,
    ) -> PyResult<()> {
        let emb_vec = parse_float_vec(emb, "CV_MTMC_001: emb")?;
        if !part_vis.0.is_finite() || !part_vis.1.is_finite() {
            return Err(PyValueError::new_err("CV_MTMC_001: part_vis must be finite"));
        }
        let alt_vec = match alt_emb {
            Some(a) if !a.is_none() => Some(parse_float_vec(a, "CV_MTMC_001: alt_emb")?),
            _ => None,
        };
        py.detach(|| {
            let mut gallery = self.inner.write().unwrap_or_else(|e| e.into_inner());
            gallery.upsert(
                uid,
                global_id,
                camera_id,
                class_label,
                t_start_ms,
                t_end_ms,
                emb_vec,
                alt_vec,
                part_vis,
                exact_key,
            )
        })
        .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (exact_key, class_label=None, include_embeddings=false))]
    fn lookup_exact_key(
        &self,
        py: Python<'_>,
        exact_key: &str,
        class_label: Option<&str>,
        include_embeddings: bool,
    ) -> Vec<GalleryHitTuple> {
        py.detach(|| {
            let gallery = self.inner.read().unwrap_or_else(|e| e.into_inner());
            gallery.lookup_exact_key(exact_key, class_label, include_embeddings)
        })
        .into_iter()
        .map(|h| {
            (
                h.uid,
                h.global_id,
                h.camera_id,
                h.class_label,
                h.t_start_ms,
                h.t_end_ms,
                h.exact_key,
                h.sim,
                h.part_vis,
                h.emb,
                h.alt_emb,
            )
        })
        .collect()
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (query_emb, top_k=10, class_label=None, allowed_classes=None, exclude_camera_id=None, exclude_uids=None, min_t_ms=None, max_t_ms=None, min_sim=0.0, part_vis_q=(1.0, 1.0), allowed_camera_ids=None, approximate=false))]
    fn search(
        &self,
        py: Python<'_>,
        query_emb: &Bound<'_, PyAny>,
        top_k: usize,
        class_label: Option<&str>,
        allowed_classes: Option<Vec<String>>,
        exclude_camera_id: Option<&str>,
        exclude_uids: Option<Vec<String>>,
        min_t_ms: Option<i64>,
        max_t_ms: Option<i64>,
        min_sim: f64,
        part_vis_q: (f64, f64),
        allowed_camera_ids: Option<Vec<String>>,
        approximate: bool,
    ) -> PyResult<Vec<SearchHitTuple>> {
        let q_vec = parse_float_vec(query_emb, "CV_MTMC_001: query_emb")?;
        if !part_vis_q.0.is_finite() || !part_vis_q.1.is_finite() {
            return Err(PyValueError::new_err(
                "CV_MTMC_001: part_vis_q must be finite",
            ));
        }
        let hits = py
            .detach(|| {
                let gallery = self.inner.read().unwrap_or_else(|e| e.into_inner());
                gallery.search(
                    q_vec,
                    top_k,
                    class_label,
                    allowed_classes.as_deref(),
                    exclude_camera_id,
                    exclude_uids.as_deref(),
                    min_t_ms,
                    max_t_ms,
                    min_sim,
                    part_vis_q,
                    allowed_camera_ids.as_deref(),
                    approximate,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(hits
            .into_iter()
            .map(|h| {
                (
                    h.uid,
                    h.global_id,
                    h.camera_id,
                    h.class_label,
                    h.t_start_ms,
                    h.t_end_ms,
                    h.exact_key,
                    h.sim,
                    h.part_vis,
                )
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (query_embs, top_k=10, class_label=None, allowed_classes=None, exclude_camera_id=None, exclude_uids=None, min_t_ms=None, max_t_ms=None, min_sim=0.0, part_vis_qs=None, allowed_camera_ids=None, approximate=false))]
    fn search_batch(
        &self,
        py: Python<'_>,
        query_embs: PyReadonlyArray2<'_, f32>,
        top_k: usize,
        class_label: Option<&str>,
        allowed_classes: Option<Vec<String>>,
        exclude_camera_id: Option<&str>,
        exclude_uids: Option<Vec<String>>,
        min_t_ms: Option<i64>,
        max_t_ms: Option<i64>,
        min_sim: f64,
        part_vis_qs: Option<Vec<(f64, f64)>>,
        allowed_camera_ids: Option<Vec<String>>,
        approximate: bool,
    ) -> PyResult<Vec<Vec<SearchHitTuple>>> {
        let shape = query_embs.shape();
        if shape.len() != 2 {
            return Err(PyValueError::new_err(
                "CV_MTMC_001: query_embs must be 2D float32 array",
            ));
        }
        if !query_embs.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "CV_MTMC_001: query_embs must be C-contiguous",
            ));
        }
        let n_queries = shape[0];
        let flat = query_embs.as_slice().map_err(|e| {
            PyValueError::new_err(format!("CV_MTMC_001: query_embs slice error: {e}"))
        })?;
        let pv_vec = match part_vis_qs {
            Some(v) => {
                for &(p0, p1) in &v {
                    if !p0.is_finite() || !p1.is_finite() {
                        return Err(PyValueError::new_err(
                            "CV_MTMC_001: part_vis_qs must be finite",
                        ));
                    }
                }
                v
            }
            None => vec![(1.0, 1.0); n_queries],
        };
        let batches = py
            .detach(|| {
                let gallery = self.inner.read().unwrap_or_else(|e| e.into_inner());
                gallery.search_batch_flat(
                    flat,
                    n_queries,
                    top_k,
                    class_label,
                    allowed_classes.as_deref(),
                    exclude_camera_id,
                    exclude_uids.as_deref(),
                    min_t_ms,
                    max_t_ms,
                    min_sim,
                    &pv_vec,
                    allowed_camera_ids.as_deref(),
                    approximate,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(batches
            .into_iter()
            .map(|hits| {
                hits.into_iter()
                    .map(|h| {
                        (
                            h.uid,
                            h.global_id,
                            h.camera_id,
                            h.class_label,
                            h.t_start_ms,
                            h.t_end_ms,
                            h.exact_key,
                            h.sim,
                            h.part_vis,
                        )
                    })
                    .collect()
            })
            .collect())
    }

    fn rebind_global_id(&self, py: Python<'_>, old_global_id: &str, new_global_id: &str) -> usize {
        py.detach(|| {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .rebind_global_id(old_global_id, new_global_id)
        })
    }

    fn delete_by_uids(&self, py: Python<'_>, uids: Vec<String>) -> usize {
        py.detach(|| {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .delete_by_uids(&uids)
        })
    }

    fn evict_older_than(&self, py: Python<'_>, cutoff_ms: i64) -> usize {
        py.detach(|| {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .evict_older_than(cutoff_ms)
        })
    }

    fn clear(&self, py: Python<'_>) {
        py.detach(|| {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear()
        });
    }
}

type LsapArraysTuple = (Py<PyArray1<usize>>, Py<PyArray1<usize>>);

#[pyfunction]
fn solve_lsap(
    py: Python<'_>,
    cost: PyReadonlyArray2<'_, f64>,
) -> PyResult<LsapArraysTuple> {
    let shape = cost.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err("cost matrix must be 2D"));
    }
    let nr = shape[0];
    let nc = shape[1];
    if !cost.is_c_contiguous() {
        return Err(PyValueError::new_err("cost must be C-contiguous"));
    }
    let flat = cost
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("cost must be C-contiguous: {e}")))?;
    if flat.iter().any(|v| v.is_nan()) {
        return Err(PyValueError::new_err("cost matrix must not contain NaN"));
    }
    let expected_matches = nr.min(nc);
    let pairs = py.detach(|| {
        let mut scratch = LsapScratch::default();
        scratch.solve_flat(flat, nr, nc, None).to_vec()
    });
    if pairs.len() < expected_matches {
        return Err(PyValueError::new_err("cost matrix is infeasible"));
    }
    let mut rows = Vec::with_capacity(pairs.len());
    let mut cols = Vec::with_capacity(pairs.len());
    for (r, c) in pairs {
        rows.push(r);
        cols.push(c);
    }
    Ok((
        PyArray1::from_vec(py, rows).unbind(),
        PyArray1::from_vec(py, cols).unbind(),
    ))
}

fn extract_strict_i64_vec(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i64>> {
    let mut out = Vec::new();
    for item in v.try_iter()? {
        let item = item?;
        out.push(extract_strict_i64(&item, name)?);
    }
    Ok(out)
}

fn parse_suppression_rules(d: &Bound<'_, PyDict>) -> PyResult<SuppressionRules> {
    let def = SuppressionRules::default();
    let compat_group: Vec<i64> = match d.get_item("compat_group")? {
        Some(v) if !v.is_none() => extract_strict_i64_vec(&v, "compat_group")?,
        _ => def.compat_group,
    };
    let carrier_cids: Vec<i64> = match d.get_item("carrier_cids")? {
        Some(v) if !v.is_none() => extract_strict_i64_vec(&v, "carrier_cids")?,
        _ => def.carrier_cids,
    };
    let child_cid: Option<i64> = match d.get_item("child_cid")? {
        Some(v) if !v.is_none() => Some(extract_strict_i64(&v, "child_cid")?),
        _ => None,
    };
    Ok(SuppressionRules {
        same_class_iou_thres: dict_get_f64(
            d,
            "same_class_iou_thres",
            def.same_class_iou_thres as f64,
        )? as f32,
        nested_iou_thres: dict_get_f64(d, "nested_iou_thres", def.nested_iou_thres as f64)? as f32,
        nested_iomin_thres: dict_get_f64(d, "nested_iomin_thres", def.nested_iomin_thres as f64)?
            as f32,
        compat_group,
        cross_group_iou_thres: dict_get_f64(
            d,
            "cross_group_iou_thres",
            def.cross_group_iou_thres as f64,
        )? as f32,
        cross_group_nested_iou: dict_get_f64(
            d,
            "cross_group_nested_iou",
            def.cross_group_nested_iou as f64,
        )? as f32,
        cross_group_nested_iomin: dict_get_f64(
            d,
            "cross_group_nested_iomin",
            def.cross_group_nested_iomin as f64,
        )? as f32,
        carrier_cids,
        child_cid,
        carrier_min_conf: dict_get_f64(d, "carrier_min_conf", def.carrier_min_conf as f64)?
            as f32,
    })
}

type PackedYoloBatchTuple = (Py<PyArray2<f32>>, Py<PyArray1<i64>>, Vec<usize>);
type PackedBoxesTuple = (Py<PyArray2<f32>>, Py<PyArray1<i64>>);

fn pack_yolo_outputs<'py>(
    py: Python<'py>,
    per_frame: &[Vec<[f32; 6]>],
) -> PyResult<PackedYoloBatchTuple> {
    let mut total = 0_usize;
    let mut offsets = Vec::with_capacity(per_frame.len() + 1);
    offsets.push(0);
    for frame_rows in per_frame {
        total += frame_rows.len();
        offsets.push(total);
    }
    let mut boxes_flat = Vec::with_capacity(total * 5);
    let mut cids = Vec::with_capacity(total);
    for frame_rows in per_frame {
        for r in frame_rows {
            boxes_flat.extend_from_slice(&r[0..5]);
            cids.push(r[5] as i64);
        }
    }
    let boxes_arr = if total == 0 {
        PyArray2::<f32>::zeros(py, [0, 5], false)
    } else {
        PyArray1::from_vec(py, boxes_flat).reshape([total, 5])?
    };
    let cids_arr = PyArray1::from_vec(py, cids);
    Ok((boxes_arr.unbind(), cids_arr.unbind(), offsets))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (raw_batch, scales, pad_xs, pad_ys, src_hs, src_ws, conf_thres=0.25, iou_thres=0.45, max_det=300, agnostic_nms=false, class_indices=None, remap_class_ids=false, conf_by_class=None, rules=None))]
fn decode_yolo_batch_packed(
    py: Python<'_>,
    raw_batch: PyReadonlyArray3<'_, f32>,
    scales: Vec<f32>,
    pad_xs: Vec<f32>,
    pad_ys: Vec<f32>,
    src_hs: Vec<u32>,
    src_ws: Vec<u32>,
    conf_thres: f32,
    iou_thres: f32,
    max_det: usize,
    agnostic_nms: bool,
    class_indices: Option<Vec<i64>>,
    remap_class_ids: bool,
    conf_by_class: Option<Vec<f32>>,
    rules: Option<&Bound<'_, PyDict>>,
) -> PyResult<PackedYoloBatchTuple> {
    let shape = raw_batch.shape();
    if shape.len() != 3 {
        return Err(PyValueError::new_err("raw_batch must be 3D (B, R, C)"));
    }
    if !raw_batch.is_c_contiguous() {
        return Err(PyValueError::new_err("raw_batch must be C-contiguous"));
    }
    let b = shape[0];
    let rows = shape[1];
    let cols = shape[2];
    if scales.len() != b
        || pad_xs.len() != b
        || pad_ys.len() != b
        || src_hs.len() != b
        || src_ws.len() != b
    {
        return Err(PyValueError::new_err(
            "scales/pad_xs/pad_ys/src_hs/src_ws lengths must equal batch size",
        ));
    }
    let parsed_rules = match rules {
        Some(d) => Some(parse_suppression_rules(d)?),
        None => None,
    };
    let flat = raw_batch
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("raw_batch slice error: {e}")))?;
    let per_frame = py.detach(|| {
        decode_yolo_batch_slices(
            flat,
            b,
            rows,
            cols,
            &scales,
            &pad_xs,
            &pad_ys,
            &src_hs,
            &src_ws,
            conf_thres,
            iou_thres,
            max_det,
            agnostic_nms,
            class_indices.as_deref(),
            remap_class_ids,
            conf_by_class.as_deref(),
            parsed_rules.as_ref(),
        )
    });
    pack_yolo_outputs(py, &per_frame)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (boxes_xyxy, confs, cids, src_w, src_h, conf_by_class=None, default_conf=0.0, rules=None, max_det=300))]
fn postprocess_boxes_packed(
    py: Python<'_>,
    boxes_xyxy: PyReadonlyArray2<'_, f32>,
    confs: PyReadonlyArray1<'_, f32>,
    cids: PyReadonlyArray1<'_, i64>,
    src_w: u32,
    src_h: u32,
    conf_by_class: Option<Vec<f32>>,
    default_conf: f32,
    rules: Option<&Bound<'_, PyDict>>,
    max_det: usize,
) -> PyResult<PackedBoxesTuple> {
    let bshape = boxes_xyxy.shape();
    if bshape.len() != 2 || bshape[1] != 4 {
        return Err(PyValueError::new_err("boxes_xyxy must have shape (N, 4)"));
    }
    if !boxes_xyxy.is_c_contiguous() || !confs.is_c_contiguous() || !cids.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "boxes_xyxy, confs, and cids must be C-contiguous",
        ));
    }
    if confs.shape()[0] != bshape[0] || cids.shape()[0] != bshape[0] {
        return Err(PyValueError::new_err(
            "boxes_xyxy, confs, and cids lengths must match",
        ));
    }
    let parsed_rules = match rules {
        Some(d) => Some(parse_suppression_rules(d)?),
        None => None,
    };
    let b_flat = boxes_xyxy
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("boxes slice error: {e}")))?;
    let cf_flat = confs
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("confs slice error: {e}")))?;
    let cd_flat = cids
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("cids slice error: {e}")))?;

    let rows = py.detach(|| {
        postprocess_pre_nms_boxes(
            b_flat,
            cf_flat,
            cd_flat,
            src_w,
            src_h,
            conf_by_class.as_deref(),
            default_conf,
            parsed_rules.as_ref(),
            max_det,
        )
    });
    let (boxes_arr, cids_arr, _) = pack_yolo_outputs(py, &[rows])?;
    Ok((boxes_arr, cids_arr))
}

#[pymodule]
fn cv_edge_sdk_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRustUnifiedTracker>()?;
    m.add_class::<PyRustVectorGallery>()?;
    m.add_class::<PyRustMultiCamEngine>()?;
    m.add_function(wrap_pyfunction!(solve_lsap, m)?)?;
    m.add_function(wrap_pyfunction!(decode_yolo_batch_packed, m)?)?;
    m.add_function(wrap_pyfunction!(postprocess_boxes_packed, m)?)?;
    Ok(())
}
