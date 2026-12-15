//! Rayon-parallel YOLO output decoding, class-aware NMS, and generic box suppression.

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct SuppressionRules {
    pub same_class_iou_thres: f32,
    pub nested_iou_thres: f32,
    pub nested_iomin_thres: f32,
    pub compat_group: Vec<i64>,
    pub cross_group_iou_thres: f32,
    pub cross_group_nested_iou: f32,
    pub cross_group_nested_iomin: f32,
    pub carrier_cids: Vec<i64>,
    pub child_cid: Option<i64>,
    pub carrier_min_conf: f32,
}

impl Default for SuppressionRules {
    fn default() -> Self {
        Self {
            same_class_iou_thres: 0.45,
            nested_iou_thres: 0.0,
            nested_iomin_thres: 0.0,
            compat_group: Vec::new(),
            cross_group_iou_thres: 1.0,
            cross_group_nested_iou: 1.0,
            cross_group_nested_iomin: 1.0,
            carrier_cids: Vec::new(),
            child_cid: None,
            carrier_min_conf: 0.25,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RawBox {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    conf: f32,
    cid: i64,
}

#[inline]
fn box_iou_and_iomin(a: &RawBox, b: &RawBox) -> (f32, f32) {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return (0.0, 0.0);
    }
    let area_a = ((a.x2 - a.x1) * (a.y2 - a.y1)).max(1e-6);
    let area_b = ((b.x2 - b.x1) * (b.y2 - b.y1)).max(1e-6);
    let union = (area_a + area_b - inter).max(1e-6);
    let min_area = area_a.min(area_b).max(1e-6);
    (inter / union, inter / min_area)
}

#[inline]
fn iou_only(a: &RawBox, b: &RawBox) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = ((a.x2 - a.x1) * (a.y2 - a.y1)).max(0.0);
    let area_b = ((b.x2 - b.x1) * (b.y2 - b.y1)).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

pub(crate) fn apply_nms_and_rules(
    mut candidates: Vec<RawBox>,
    iou_thres: f32,
    max_det: usize,
    agnostic_nms: bool,
    rules: Option<&SuppressionRules>,
) -> Vec<RawBox> {
    if candidates.is_empty() || max_det == 0 {
        return Vec::new();
    }
    candidates.sort_by(|a, b| b.conf.total_cmp(&a.conf));

    let mut kept: Vec<RawBox> = Vec::with_capacity(candidates.len().min(max_det));
    match rules {
        None => {
            for cand in candidates {
                let mut suppressed = false;
                for prev in &kept {
                    if !agnostic_nms && prev.cid != cand.cid {
                        continue;
                    }
                    if iou_only(&cand, prev) > iou_thres {
                        suppressed = true;
                        break;
                    }
                }
                if !suppressed {
                    kept.push(cand);
                    if kept.len() >= max_det {
                        break;
                    }
                }
            }
            kept
        }
        Some(r) => {
            let use_compat = !r.compat_group.is_empty();
            for cand in candidates {
                let c_in_compat = use_compat && r.compat_group.contains(&cand.cid);
                let mut suppressed = false;
                for prev in &kept {
                    let (iou, iomin) = box_iou_and_iomin(&cand, prev);
                    if iou == 0.0 {
                        continue;
                    }
                    if cand.cid == prev.cid || agnostic_nms {
                        if iou >= r.same_class_iou_thres
                            || (r.nested_iou_thres > 0.0
                                && iou >= r.nested_iou_thres
                                && iomin >= r.nested_iomin_thres)
                        {
                            suppressed = true;
                            break;
                        }
                    } else if c_in_compat
                        && r.compat_group.contains(&prev.cid)
                        && (iou >= r.cross_group_iou_thres
                            || (r.cross_group_nested_iou > 0.0
                                && iou >= r.cross_group_nested_iou
                                && iomin >= r.cross_group_nested_iomin))
                    {
                        suppressed = true;
                        break;
                    }
                }
                if !suppressed {
                    kept.push(cand);
                }
            }
            if let Some(child_cid) = r.child_cid {
                if !r.carrier_cids.is_empty() {
                    let carriers: Vec<RawBox> = kept
                        .iter()
                        .copied()
                        .filter(|b| {
                            r.carrier_cids.contains(&b.cid) && b.conf >= r.carrier_min_conf
                        })
                        .collect();
                    if !carriers.is_empty() {
                        kept.retain(|cand| {
                            if cand.cid != child_cid {
                                return true;
                            }
                            let p_cx = 0.5 * (cand.x1 + cand.x2);
                            let p_w = (cand.x2 - cand.x1).max(1.0);
                            let p_y2 = cand.y2;
                            for bike in &carriers {
                                let (iou, iomin) = box_iou_and_iomin(cand, bike);
                                if iou < 0.20 && iomin < 0.45 {
                                    continue;
                                }
                                let m_cx = 0.5 * (bike.x1 + bike.x2);
                                let m_w = (bike.x2 - bike.x1).max(1.0);
                                let m_h = (bike.y2 - bike.y1).max(1.0);
                                if (p_cx - m_cx).abs() <= 0.60 * m_w.max(p_w)
                                    && p_y2 <= bike.y2 + 0.15 * m_h
                                {
                                    return false;
                                }
                            }
                            true
                        });
                    }
                }
            }
            if kept.len() > max_det {
                kept.truncate(max_det);
            }
            kept
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn decode_single_yolo_slice(
    raw: &[f32],
    rows: usize,
    cols: usize,
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    src_h: u32,
    src_w: u32,
    conf_thres: f32,
    iou_thres: f32,
    max_det: usize,
    agnostic_nms: bool,
    class_indices: Option<&[i64]>,
    remap_class_ids: bool,
    conf_by_class: Option<&[f32]>,
    rules: Option<&SuppressionRules>,
) -> Vec<[f32; 6]> {
    if rows == 0 || cols == 0 || max_det == 0 || !conf_thres.is_finite() {
        return Vec::new();
    }
    let inv_scale = if scale > 0.0 { 1.0 / scale } else { 1.0 };
    let max_w = src_w as f32;
    let max_h = src_h as f32;
    let mut cands: Vec<RawBox> = Vec::new();

    // End-to-end NMS output (N, 6): [x1, y1, x2, y2, conf, class_id]
    if cols == 6 && rows != 6 {
        for r in 0..rows {
            let base = r * 6;
            let conf = raw[base + 4];
            if !conf.is_finite() || conf < conf_thres {
                continue;
            }
            let x1_r = raw[base];
            let y1_r = raw[base + 1];
            let x2_r = raw[base + 2];
            let y2_r = raw[base + 3];
            let cid_f = raw[base + 5];
            if !x1_r.is_finite()
                || !y1_r.is_finite()
                || !x2_r.is_finite()
                || !y2_r.is_finite()
                || !cid_f.is_finite()
            {
                continue;
            }
            let mut cid = cid_f as i64;
            if cid < 0 {
                continue;
            }
            if let Some(allowed) = class_indices {
                let Some(pos) = allowed.iter().position(|&c| c == cid) else {
                    continue;
                };
                if remap_class_ids {
                    cid = pos as i64;
                }
            }
            if let Some(cbc) = conf_by_class {
                if cid >= 0 && (cid as usize) < cbc.len() {
                    let thr = cbc[cid as usize];
                    if !thr.is_finite() || conf < thr {
                        continue;
                    }
                }
            }
            let x1 = ((x1_r - pad_x) * inv_scale).clamp(0.0, max_w);
            let y1 = ((y1_r - pad_y) * inv_scale).clamp(0.0, max_h);
            let x2 = ((x2_r - pad_x) * inv_scale).clamp(0.0, max_w);
            let y2 = ((y2_r - pad_y) * inv_scale).clamp(0.0, max_h);
            if x2 > x1 && y2 > y1 {
                cands.push(RawBox {
                    x1,
                    y1,
                    x2,
                    y2,
                    conf,
                    cid,
                });
            }
        }
        let kept = if rules.is_some() {
            apply_nms_and_rules(cands, iou_thres, max_det, agnostic_nms, rules)
        } else {
            cands.sort_by(|a, b| b.conf.total_cmp(&a.conf));
            if cands.len() > max_det {
                cands.truncate(max_det);
            }
            cands
        };
        return kept
            .into_iter()
            .map(|b| [b.x1, b.y1, b.x2, b.y2, b.conf, b.cid as f32])
            .collect();
    }

    // Standard YOLOv8/YOLO11 head: (4+C, N) OR (N, 4+C)
    let channels_first = if cols < 5 && rows >= 5 {
        true
    } else if rows < 5 && cols >= 5 {
        false
    } else {
        rows < cols
    };
    let (n_anchors, n_dims) = if channels_first {
        (cols, rows)
    } else {
        (rows, cols)
    };
    if n_dims < 5 {
        return Vec::new();
    }
    let num_classes = n_dims - 4;
    if let Some(allowed) = class_indices {
        if allowed.is_empty() {
            return Vec::new();
        }
    }

    for a in 0..n_anchors {
        let mut best_conf = f32::NEG_INFINITY;
        let mut best_cid: i64 = 0;

        if let Some(allowed) = class_indices {
            for (pos, &cls_orig) in allowed.iter().enumerate() {
                if cls_orig < 0 || (cls_orig as usize) >= num_classes {
                    continue;
                }
                let score = if channels_first {
                    raw[(4 + cls_orig as usize) * cols + a]
                } else {
                    raw[a * cols + 4 + cls_orig as usize]
                };
                if score > best_conf {
                    best_conf = score;
                    best_cid = if remap_class_ids {
                        pos as i64
                    } else {
                        cls_orig
                    };
                }
            }
        } else {
            for c in 0..num_classes {
                let score = if channels_first {
                    raw[(4 + c) * cols + a]
                } else {
                    raw[a * cols + 4 + c]
                };
                if score > best_conf {
                    best_conf = score;
                    best_cid = c as i64;
                }
            }
        }

        if !best_conf.is_finite() || best_conf < conf_thres {
            continue;
        }
        if let Some(cbc) = conf_by_class {
            if best_cid >= 0 && (best_cid as usize) < cbc.len() {
                let thr = cbc[best_cid as usize];
                if !thr.is_finite() || best_conf < thr {
                    continue;
                }
            }
        }

        let (cx, cy, bw, bh) = if channels_first {
            (
                raw[a],
                raw[cols + a],
                raw[2 * cols + a],
                raw[3 * cols + a],
            )
        } else {
            let base = a * cols;
            (raw[base], raw[base + 1], raw[base + 2], raw[base + 3])
        };
        if !cx.is_finite() || !cy.is_finite() || !bw.is_finite() || !bh.is_finite() {
            continue;
        }
        let x1 = ((cx - bw * 0.5 - pad_x) * inv_scale).clamp(0.0, max_w);
        let y1 = ((cy - bh * 0.5 - pad_y) * inv_scale).clamp(0.0, max_h);
        let x2 = ((cx + bw * 0.5 - pad_x) * inv_scale).clamp(0.0, max_w);
        let y2 = ((cy + bh * 0.5 - pad_y) * inv_scale).clamp(0.0, max_h);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        cands.push(RawBox {
            x1,
            y1,
            x2,
            y2,
            conf: best_conf,
            cid: best_cid,
        });
    }

    let kept = apply_nms_and_rules(cands, iou_thres, max_det, agnostic_nms, rules);
    kept.into_iter()
        .map(|b| [b.x1, b.y1, b.x2, b.y2, b.conf, b.cid as f32])
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub fn decode_yolo_batch_slices(
    raw: &[f32],
    batch_size: usize,
    rows: usize,
    cols: usize,
    scales: &[f32],
    pad_xs: &[f32],
    pad_ys: &[f32],
    src_hs: &[u32],
    src_ws: &[u32],
    conf_thres: f32,
    iou_thres: f32,
    max_det: usize,
    agnostic_nms: bool,
    class_indices: Option<&[i64]>,
    remap_class_ids: bool,
    conf_by_class: Option<&[f32]>,
    rules: Option<&SuppressionRules>,
) -> Vec<Vec<[f32; 6]>> {
    let stride = rows * cols;
    let run_one = |i: usize| -> Vec<[f32; 6]> {
        let slice = &raw[(i * stride)..((i + 1) * stride)];
        decode_single_yolo_slice(
            slice,
            rows,
            cols,
            scales[i],
            pad_xs[i],
            pad_ys[i],
            src_hs[i],
            src_ws[i],
            conf_thres,
            iou_thres,
            max_det,
            agnostic_nms,
            class_indices,
            remap_class_ids,
            conf_by_class,
            rules,
        )
    };
    if batch_size >= 2 {
        (0..batch_size).into_par_iter().map(run_one).collect()
    } else {
        (0..batch_size).map(run_one).collect()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn postprocess_pre_nms_boxes(
    boxes_xyxy: &[f32],
    confs: &[f32],
    cids: &[i64],
    src_w: u32,
    src_h: u32,
    conf_by_class: Option<&[f32]>,
    default_conf: f32,
    rules: Option<&SuppressionRules>,
    max_det: usize,
) -> Vec<[f32; 6]> {
    let n = confs.len();
    let max_w = src_w as f32;
    let max_h = src_h as f32;
    let mut cands: Vec<RawBox> = Vec::with_capacity(n);
    for i in 0..n {
        let cf = confs[i];
        let cid = cids[i];
        if !cf.is_finite() || !(0.0..=1.0).contains(&cf) || cid < 0 {
            continue;
        }
        let thr = conf_by_class
            .and_then(|s| s.get(cid as usize).copied())
            .unwrap_or(default_conf);
        if cf < thr {
            continue;
        }
        let b4 = i * 4;
        let x1_r = boxes_xyxy[b4];
        let y1_r = boxes_xyxy[b4 + 1];
        let x2_r = boxes_xyxy[b4 + 2];
        let y2_r = boxes_xyxy[b4 + 3];
        if !x1_r.is_finite() || !y1_r.is_finite() || !x2_r.is_finite() || !y2_r.is_finite() {
            continue;
        }
        let x1 = x1_r.clamp(0.0, max_w);
        let y1 = y1_r.clamp(0.0, max_h);
        let x2 = x2_r.clamp(0.0, max_w);
        let y2 = y2_r.clamp(0.0, max_h);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        cands.push(RawBox {
            x1,
            y1,
            x2,
            y2,
            conf: cf,
            cid,
        });
    }
    let iou_t = rules.map_or(0.45, |r| r.same_class_iou_thres);
    let kept = apply_nms_and_rules(cands, iou_t, max_det, false, rules);
    kept.into_iter()
        .map(|b| [b.x1, b.y1, b.x2, b.y2, b.conf, b.cid as f32])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_yolo_single_and_nested_rider_rules() {
        // (1, 6, 3) layout: 4 coords + 2 classes, 3 anchors
        // anchor 0: car-like box [50, 50, 40, 40] class 0 conf 0.9
        // anchor 1: overlapping class 0 box [52, 52, 40, 40] conf 0.7 -> suppressed
        // anchor 2: child class 1 atop anchor 0 [50, 40, 20, 20] conf 0.6 -> suppressed by rider rule
        let cols = 3_usize;
        let rows = 6_usize;
        let mut raw = vec![0.0_f32; rows * cols];
        // cx
        raw[0] = 50.0;
        raw[1] = 52.0;
        raw[2] = 50.0;
        // cy
        raw[cols] = 50.0;
        raw[cols + 1] = 52.0;
        raw[cols + 2] = 45.0;
        // w
        raw[2 * cols] = 40.0;
        raw[2 * cols + 1] = 40.0;
        raw[2 * cols + 2] = 20.0;
        // h
        raw[3 * cols] = 40.0;
        raw[3 * cols + 1] = 40.0;
        raw[3 * cols + 2] = 20.0;
        // cls 0
        raw[4 * cols] = 0.9;
        raw[4 * cols + 1] = 0.7;
        // cls 1
        raw[5 * cols + 2] = 0.6;

        let out_basic = decode_single_yolo_slice(
            &raw,
            rows,
            cols,
            1.0,
            0.0,
            0.0,
            100,
            100,
            0.25,
            0.45,
            100,
            false,
            None,
            false,
            None,
            None,
        );
        assert_eq!(out_basic.len(), 2);

        let rules = SuppressionRules {
            same_class_iou_thres: 0.45,
            carrier_cids: vec![0],
            child_cid: Some(1),
            carrier_min_conf: 0.25,
            ..SuppressionRules::default()
        };
        let out_rules = decode_single_yolo_slice(
            &raw,
            rows,
            cols,
            1.0,
            0.0,
            0.0,
            100,
            100,
            0.25,
            0.45,
            100,
            false,
            None,
            false,
            None,
            Some(&rules),
        );
        assert_eq!(out_rules.len(), 1);
        assert_eq!(out_rules[0][5] as i64, 0);
    }
}
