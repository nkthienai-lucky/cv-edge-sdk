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
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let denom = area_a.min(area_b);
    if denom > 1e-12 {
        inter / denom
    } else {
        0.0
    }
}

pub fn compute_biou_matrix(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    beta_a: &[f64],
    beta_b: &[f64],
    half_expand: bool,
) -> Vec<Vec<f64>> {
    let exp_a: Vec<[f64; 4]> = boxes_a
        .iter()
        .zip(beta_a.iter())
        .map(|(&b, &beta)| expand_box(b, beta, half_expand))
        .collect();
    let exp_b: Vec<[f64; 4]> = boxes_b
        .iter()
        .zip(beta_b.iter())
        .map(|(&b, &beta)| expand_box(b, beta, half_expand))
        .collect();

    let mut out = vec![vec![0.0_f64; exp_b.len()]; exp_a.len()];
    for (i, &ea) in exp_a.iter().enumerate() {
        for (j, &eb) in exp_b.iter().enumerate() {
            out[i][j] = box_iou_raw(ea, eb);
        }
    }
    out
}
