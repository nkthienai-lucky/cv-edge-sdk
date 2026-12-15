//! Buffered IoU (C-BIoU), standard IoU, and IoMin geometry helpers.

#[inline]
pub fn expand_box(b: [f64; 4], beta: f64, half_expand: bool) -> [f64; 4] {
    let w = (b[2] - b[0]).max(0.0);
    let h = (b[3] - b[1]).max(0.0);
    let factor = if half_expand { 0.5 } else { 1.0 };
    let dx = factor * beta * w;
    let dy = factor * beta * h;
    [b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy]
}

#[inline]
pub fn box_iou_raw(a: [f64; 4], b: [f64; 4]) -> f64 {
    let xx1 = a[0].max(b[0]);
    let yy1 = a[1].max(b[1]);
    let xx2 = a[2].min(b[2]);
    let yy2 = a[3].min(b[3]);
    let inter = (xx2 - xx1).max(0.0) * (yy2 - yy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 1e-12 {
        inter / union
    } else {
        0.0
    }
}

#[inline]
pub fn box_iomin_raw(a: [f64; 4], b: [f64; 4]) -> f64 {
    let xx1 = a[0].max(b[0]);
    let yy1 = a[1].max(b[1]);
    let xx2 = a[2].min(b[2]);
    let yy2 = a[3].min(b[3]);
    let inter = (xx2 - xx1).max(0.0) * (yy2 - yy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let denom = area_a.min(area_b);
    if denom > 1e-12 {
        inter / denom
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_biou_flat_into(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    beta_a: &[f64],
    beta_b: &[f64],
    half_expand: bool,
    exp_a: &mut Vec<[f64; 4]>,
    exp_b: &mut Vec<[f64; 4]>,
    out_flat: &mut Vec<f64>,
) {
    let na = boxes_a.len();
    let nb = boxes_b.len();
    out_flat.clear();
    if na == 0 || nb == 0 {
        return;
    }
    exp_a.clear();
    exp_a.extend(
        boxes_a
            .iter()
            .zip(beta_a.iter())
            .map(|(&b, &beta)| expand_box(b, beta, half_expand)),
    );
    exp_b.clear();
    exp_b.extend(
        boxes_b
            .iter()
            .zip(beta_b.iter())
            .map(|(&b, &beta)| expand_box(b, beta, half_expand)),
    );

    out_flat.resize(na * nb, 0.0);
    for (i, &ea) in exp_a.iter().enumerate() {
        let row = &mut out_flat[i * nb..(i + 1) * nb];
        let area_a = (ea[2] - ea[0]).max(0.0) * (ea[3] - ea[1]).max(0.0);
        for (j, &eb) in exp_b.iter().enumerate() {
            let xx1 = ea[0].max(eb[0]);
            let xx2 = ea[2].min(eb[2]);
            if xx2 <= xx1 {
                continue;
            }
            let yy1 = ea[1].max(eb[1]);
            let yy2 = ea[3].min(eb[3]);
            if yy2 <= yy1 {
                continue;
            }
            let inter = (xx2 - xx1) * (yy2 - yy1);
            let area_b = (eb[2] - eb[0]).max(0.0) * (eb[3] - eb[1]).max(0.0);
            let union = area_a + area_b - inter;
            if union > 1e-12 {
                row[j] = inter / union;
            }
        }
    }
}

pub fn compute_biou_matrix(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    beta_a: &[f64],
    beta_b: &[f64],
    half_expand: bool,
) -> Vec<Vec<f64>> {
    let mut exp_a = Vec::with_capacity(boxes_a.len());
    let mut exp_b = Vec::with_capacity(boxes_b.len());
    let mut flat = Vec::with_capacity(boxes_a.len() * boxes_b.len());
    compute_biou_flat_into(
        boxes_a,
        boxes_b,
        beta_a,
        beta_b,
        half_expand,
        &mut exp_a,
        &mut exp_b,
        &mut flat,
    );
    let nb = boxes_b.len();
    flat.chunks_exact(nb).map(|c| c.to_vec()).collect()
}
