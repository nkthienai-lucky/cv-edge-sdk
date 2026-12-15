//! SoA SIMD + Rayon parallel cosine search, symmetric i8 slab, O(1) exact_key/O(k) gid index, and LRU VectorGallery.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct GalleryHitRecord {
    pub uid: String,
    pub global_id: String,
    pub camera_id: String,
    pub class_label: String,
    pub t_start_ms: i64,
    pub t_end_ms: i64,
    pub exact_key: Option<String>,
    pub sim: f64,
    pub part_vis: (f64, f64),
    pub emb: Option<Vec<f32>>,
    pub alt_emb: Option<Vec<f32>>,
}

type DotF32Fn = fn(&[f32], &[f32]) -> f64;
type DotI8Fn = fn(&[i8], &[i8]) -> i32;

fn validate_and_normalize_f64(vec: &[f64], dim: usize, name: &str) -> Result<Vec<f32>, String> {
    if vec.len() != dim {
        return Err(format!(
            "CV_MTMC_001: Embedding '{name}' length {} != expected {dim}",
            vec.len()
        ));
    }
    let mut sq_sum = 0.0_f64;
    for &x in vec {
        if !x.is_finite() {
            return Err(format!("CV_MTMC_001: Embedding '{name}' contains NaN/Inf"));
        }
        sq_sum += x * x;
    }
    let norm = sq_sum.sqrt();
    if !norm.is_finite() || norm < 1e-6 {
        return Err(format!(
            "CV_MTMC_001: Embedding '{name}' norm {norm:.3e} below 1e-6"
        ));
    }
    Ok(vec.iter().map(|&x| (x / norm) as f32).collect())
}

fn validate_and_normalize_f32(vec: &[f32], dim: usize, name: &str) -> Result<Vec<f32>, String> {
    if vec.len() != dim {
        return Err(format!(
            "CV_MTMC_001: Embedding '{name}' length {} != expected {dim}",
            vec.len()
        ));
    }
    let mut sq_sum = 0.0_f64;
    for &x in vec {
        let xf = x as f64;
        if !xf.is_finite() {
            return Err(format!("CV_MTMC_001: Embedding '{name}' contains NaN/Inf"));
        }
        sq_sum += xf * xf;
    }
    let norm = sq_sum.sqrt();
    if !norm.is_finite() || norm < 1e-6 {
        return Err(format!(
            "CV_MTMC_001: Embedding '{name}' norm {norm:.3e} below 1e-6"
        ));
    }
    let inv = 1.0 / norm;
    Ok(vec.iter().map(|&x| ((x as f64) * inv) as f32).collect())
}

fn quantize_symmetric_i8(unit_f32: &[f32]) -> (Vec<i8>, f32) {
    let mut max_abs = 0.0_f32;
    for &x in unit_f32 {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = (max_abs / 127.0).max(1e-12);
    let inv_scale = 1.0 / scale;
    let q = unit_f32
        .iter()
        .map(|&x| (x * inv_scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len().min(b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let chunks = len / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += (a[base] as f64) * (b[base] as f64);
        s1 += (a[base + 1] as f64) * (b[base + 1] as f64);
        s2 += (a[base + 2] as f64) * (b[base + 2] as f64);
        s3 += (a[base + 3] as f64) * (b[base + 3] as f64);
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for idx in (chunks * 4)..len {
        total += (a[idx] as f64) * (b[idx] as f64);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma_inner(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0_usize;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len guarantees both slices have 16 readable f32 elements.
        let va0 = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = unsafe { _mm256_loadu_ps(a.as_ptr().add(i + 8)) };
        let vb1 = unsafe { _mm256_loadu_ps(b.as_ptr().add(i + 8)) };
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= len {
        // SAFETY: i + 8 <= len guarantees 8 readable f32 elements.
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let sum8 = _mm256_add_ps(acc0, acc1);
    let mut tmp = [0.0_f32; 8];
    // SAFETY: tmp has exactly 8 f32 elements (256 bits).
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), sum8) };
    let mut total: f64 = tmp.iter().map(|&v| v as f64).sum();
    for idx in i..len {
        total += (a[idx] as f64) * (b[idx] as f64);
    }
    total
}

#[cfg(target_arch = "x86_64")]
fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f64 {
    // SAFETY: Caller only selects this function pointer after checking AVX2 + FMA once.
    unsafe { dot_f32_avx2_fma_inner(a, b) }
}

#[inline]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let len = a.len().min(b.len());
    let mut total = 0_i32;
    for i in 0..len {
        total += (a[i] as i32) * (b[i] as i32);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2_inner(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let mut acc = _mm256_setzero_si256();
    let mut i = 0_usize;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len guarantees 16 readable i8 elements in both slices.
        let va8 = unsafe { _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i) };
        let vb8 = unsafe { _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i) };
        let va16 = _mm256_cvtepi8_epi16(va8);
        let vb16 = _mm256_cvtepi8_epi16(vb8);
        let prod32 = _mm256_madd_epi16(va16, vb16);
        acc = _mm256_add_epi32(acc, prod32);
        i += 16;
    }
    let mut tmp = [0_i32; 8];
    // SAFETY: tmp holds 8 x i32 = 256 bits.
    unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc) };
    let mut total: i32 = tmp.iter().sum();
    for idx in i..len {
        total += (a[idx] as i32) * (b[idx] as i32);
    }
    total
}

#[cfg(target_arch = "x86_64")]
fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    // SAFETY: Caller selects this pointer only when AVX2 was detected once at init.
    unsafe { dot_i8_avx2_inner(a, b) }
}

#[inline]
fn compute_part_sq(v: &[f32], tri_part: bool, dot_f32: DotF32Fn) -> [f64; 3] {
    if tri_part && v.len() >= 512 {
        [
            dot_f32(&v[..256], &v[..256]),
            dot_f32(&v[256..384], &v[256..384]),
            dot_f32(&v[384..512], &v[384..512]),
        ]
    } else {
        let mid = v.len() / 2;
        if mid == 0 {
            [dot_f32(v, v), 0.0, 0.0]
        } else {
            [
                dot_f32(&v[..mid], &v[..mid]),
                dot_f32(&v[mid..], &v[mid..]),
                0.0,
            ]
        }
    }
}

struct PartVecRef<'a> {
    emb: &'a [f32],
    part_sq: [f64; 3],
    vis: (f64, f64),
}

#[inline]
fn part_aware_cosine_sim_precomputed(
    q: PartVecRef<'_>,
    p: PartVecRef<'_>,
    occ_threshold: f64,
    tri_part: bool,
    dot_f32: DotF32Fn,
) -> f64 {
    if q.vis.0.min(q.vis.1) >= occ_threshold && p.vis.0.min(p.vis.1) >= occ_threshold {
        return dot_f32(q.emb, p.emb).clamp(-1.0, 1.0);
    }

    if tri_part {
        if q.emb.len() < 512 {
            return dot_f32(q.emb, p.emb).clamp(-1.0, 1.0);
        }
        let v_up = q.vis.0.min(p.vis.0);
        let v_lo = q.vis.1.min(p.vis.1);
        let w_u = if v_up >= occ_threshold { 1.0 } else { 0.15 };
        let w_l = if v_lo >= occ_threshold { 1.0 } else { 0.15 };
        let g = dot_f32(&q.emb[..256], &p.emb[..256]);
        let u = dot_f32(&q.emb[256..384], &p.emb[256..384]);
        let l = dot_f32(&q.emb[384..512], &p.emb[384..512]);
        let nq = (q.part_sq[0] + w_u * w_u * q.part_sq[1] + w_l * w_l * q.part_sq[2]).sqrt();
        let np = (p.part_sq[0] + w_u * w_u * p.part_sq[1] + w_l * w_l * p.part_sq[2]).sqrt();
        let denom = nq * np;
        if denom <= 1e-12 {
            return 0.0;
        }
        return ((g + w_u * w_u * u + w_l * w_l * l) / denom).clamp(-1.0, 1.0);
    }

    let mid = q.emb.len() / 2;
    if mid == 0 {
        return dot_f32(q.emb, p.emb).clamp(-1.0, 1.0);
    }

    let raw_top = q.vis.0.min(p.vis.0).max(0.0);
    let raw_bot = q.vis.1.min(p.vis.1).max(0.0);
    let w_top = if raw_top >= occ_threshold {
        raw_top
    } else {
        0.0
    };
    let w_bot = if raw_bot >= occ_threshold {
        raw_bot
    } else {
        0.0
    };
    let denom = w_top + w_bot;
    if denom <= 1e-6 {
        return dot_f32(q.emb, p.emb).clamp(-1.0, 1.0);
    }

    let nt_q = q.part_sq[0].sqrt();
    let nt_p = p.part_sq[0].sqrt();
    let sim_top = if nt_q > 1e-6 && nt_p > 1e-6 {
        dot_f32(&q.emb[..mid], &p.emb[..mid]) / (nt_q * nt_p)
    } else {
        0.0
    };

    let nb_q = q.part_sq[1].sqrt();
    let nb_p = p.part_sq[1].sqrt();
    let sim_bot = if nb_q > 1e-6 && nb_p > 1e-6 {
        dot_f32(&q.emb[mid..], &p.emb[mid..]) / (nb_q * nb_p)
    } else {
        0.0
    };

    ((w_top * sim_top + w_bot * sim_bot) / denom).clamp(-1.0, 1.0)
}

pub struct RustVectorGallery {
    dim: usize,
    max_entries: Option<usize>,
    tri_part: bool,
    dot_f32: DotF32Fn,
    dot_i8: DotI8Fn,
    next_seq: u64,

    // Indexes
    uid_to_slot: HashMap<String, usize>,
    lru_order: BTreeMap<u64, String>,
    exact_index: HashMap<String, BTreeSet<String>>,
    gid_index: HashMap<String, BTreeSet<String>>,

    // SoA parallel metadata columns (len == N)
    uids: Vec<String>,
    global_ids: Vec<String>,
    camera_ids: Vec<String>,
    class_labels: Vec<String>,
    t_start_ms: Vec<i64>,
    t_end_ms: Vec<i64>,
    exact_keys: Vec<Option<String>>,
    part_vis: Vec<(f64, f64)>,
    seqs: Vec<u64>,

    // SoA dense contiguous slabs (len == N * dim or N)
    embs_f32: Vec<f32>,
    embs_i8: Vec<i8>,
    emb_i8_scales: Vec<f32>,
    part_sq: Vec<[f64; 3]>,
    alt_slot: Vec<usize>,

    // Compact SoA slab for secondary prototypes (len == M_alt)
    alt_embs_f32: Vec<f32>,
    alt_embs_i8: Vec<i8>,
    alt_i8_scales: Vec<f32>,
    alt_part_sq: Vec<[f64; 3]>,
    alt_owner_slot: Vec<usize>,
}

impl RustVectorGallery {
    pub fn new(dim: usize, max_entries: Option<usize>, part_layout: &str) -> Result<Self, String> {
        if dim == 0 {
            return Err("dim must be positive".to_string());
        }
        if let Some(m) = max_entries {
            if m == 0 {
                return Err("max_entries must be positive".to_string());
            }
        }
        let tri_part = match part_layout {
            "half_split" => false,
            "tri_part_256_128_128" => true,
            other => {
                return Err(format!(
                    "Unsupported part_layout '{other}'; expected 'half_split' or 'tri_part_256_128_128'"
                ));
            }
        };

        let mut dot_f32: DotF32Fn = dot_f32_scalar;
        let mut dot_i8: DotI8Fn = dot_i8_scalar;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                dot_i8 = dot_i8_avx2;
                if std::arch::is_x86_feature_detected!("fma") {
                    dot_f32 = dot_f32_avx2_fma;
                }
            }
        }

        Ok(Self {
            dim,
            max_entries,
            tri_part,
            dot_f32,
            dot_i8,
            next_seq: 1,
            uid_to_slot: HashMap::new(),
            lru_order: BTreeMap::new(),
            exact_index: HashMap::new(),
            gid_index: HashMap::new(),
            uids: Vec::new(),
            global_ids: Vec::new(),
            camera_ids: Vec::new(),
            class_labels: Vec::new(),
            t_start_ms: Vec::new(),
            t_end_ms: Vec::new(),
            exact_keys: Vec::new(),
            part_vis: Vec::new(),
            seqs: Vec::new(),
            embs_f32: Vec::new(),
            embs_i8: Vec::new(),
            emb_i8_scales: Vec::new(),
            part_sq: Vec::new(),
            alt_slot: Vec::new(),
            alt_embs_f32: Vec::new(),
            alt_embs_i8: Vec::new(),
            alt_i8_scales: Vec::new(),
            alt_part_sq: Vec::new(),
            alt_owner_slot: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.uids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.uids.is_empty()
    }

    fn remove_alt_at(&mut self, alt_idx: usize) {
        let last_alt = self.alt_owner_slot.len() - 1;
        let d = self.dim;
        if alt_idx != last_alt {
            self.alt_embs_f32
                .copy_within((last_alt * d)..((last_alt + 1) * d), alt_idx * d);
            self.alt_embs_i8
                .copy_within((last_alt * d)..((last_alt + 1) * d), alt_idx * d);
            let moved_owner = self.alt_owner_slot[last_alt];
            self.alt_slot[moved_owner] = alt_idx;
        }
        self.alt_embs_f32.truncate(last_alt * d);
        self.alt_embs_i8.truncate(last_alt * d);
        self.alt_i8_scales.swap_remove(alt_idx);
        self.alt_part_sq.swap_remove(alt_idx);
        self.alt_owner_slot.swap_remove(alt_idx);
    }

    fn remove_entry(&mut self, uid: &str) -> bool {
        let Some(idx) = self.uid_to_slot.remove(uid) else {
            return false;
        };

        let seq = self.seqs[idx];
        self.lru_order.remove(&seq);
        if let Some(ref ek) = self.exact_keys[idx] {
            if let Some(bucket) = self.exact_index.get_mut(ek) {
                bucket.remove(uid);
                if bucket.is_empty() {
                    self.exact_index.remove(ek);
                }
            }
        }
        let old_gid = &self.global_ids[idx];
        if let Some(bucket) = self.gid_index.get_mut(old_gid) {
            bucket.remove(uid);
            if bucket.is_empty() {
                self.gid_index.remove(old_gid);
            }
        }

        let old_alt = self.alt_slot[idx];
        if old_alt != usize::MAX {
            self.remove_alt_at(old_alt);
        }

        let last = self.uids.len() - 1;
        let d = self.dim;
        if idx != last {
            self.embs_f32
                .copy_within((last * d)..((last + 1) * d), idx * d);
            self.embs_i8
                .copy_within((last * d)..((last + 1) * d), idx * d);
        }
        self.embs_f32.truncate(last * d);
        self.embs_i8.truncate(last * d);
        self.emb_i8_scales.swap_remove(idx);
        self.part_sq.swap_remove(idx);

        self.uids.swap_remove(idx);
        self.global_ids.swap_remove(idx);
        self.camera_ids.swap_remove(idx);
        self.class_labels.swap_remove(idx);
        self.t_start_ms.swap_remove(idx);
        self.t_end_ms.swap_remove(idx);
        self.exact_keys.swap_remove(idx);
        self.part_vis.swap_remove(idx);
        self.seqs.swap_remove(idx);
        self.alt_slot.swap_remove(idx);

        if idx < self.uids.len() {
            let moved_uid = self.uids[idx].clone();
            self.uid_to_slot.insert(moved_uid, idx);
            let moved_alt = self.alt_slot[idx];
            if moved_alt != usize::MAX {
                self.alt_owner_slot[moved_alt] = idx;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert(
        &mut self,
        uid: String,
        global_id: String,
        camera_id: String,
        class_label: String,
        t_start_ms: i64,
        t_end_ms: i64,
        emb: Vec<f64>,
        alt_emb: Option<Vec<f64>>,
        part_vis: (f64, f64),
        exact_key: Option<String>,
    ) -> Result<(), String> {
        let norm_emb = validate_and_normalize_f64(&emb, self.dim, "emb")?;
        let norm_alt = match alt_emb {
            Some(ref a) => Some(validate_and_normalize_f64(a, self.dim, "alt_emb")?),
            None => None,
        };

        self.remove_entry(&uid);
        let seq = self.next_seq;
        self.next_seq += 1;

        if let Some(ref ek) = exact_key {
            self.exact_index
                .entry(ek.clone())
                .or_default()
                .insert(uid.clone());
        }
        self.gid_index
            .entry(global_id.clone())
            .or_default()
            .insert(uid.clone());
        self.lru_order.insert(seq, uid.clone());

        let slot = self.uids.len();
        self.uid_to_slot.insert(uid.clone(), slot);
        self.uids.push(uid);
        self.global_ids.push(global_id);
        self.camera_ids.push(camera_id);
        self.class_labels.push(class_label);
        self.t_start_ms.push(t_start_ms);
        self.t_end_ms.push(t_end_ms);
        self.exact_keys.push(exact_key);
        self.part_vis.push(part_vis);
        self.seqs.push(seq);

        let (q_i8, scale_i8) = quantize_symmetric_i8(&norm_emb);
        let psq = compute_part_sq(&norm_emb, self.tri_part, self.dot_f32);
        self.embs_f32.extend_from_slice(&norm_emb);
        self.embs_i8.extend_from_slice(&q_i8);
        self.emb_i8_scales.push(scale_i8);
        self.part_sq.push(psq);

        if let Some(alt_vec) = norm_alt {
            let alt_idx = self.alt_owner_slot.len();
            let (alt_q, alt_scale) = quantize_symmetric_i8(&alt_vec);
            let alt_psq = compute_part_sq(&alt_vec, self.tri_part, self.dot_f32);
            self.alt_embs_f32.extend_from_slice(&alt_vec);
            self.alt_embs_i8.extend_from_slice(&alt_q);
            self.alt_i8_scales.push(alt_scale);
            self.alt_part_sq.push(alt_psq);
            self.alt_owner_slot.push(slot);
            self.alt_slot.push(alt_idx);
        } else {
            self.alt_slot.push(usize::MAX);
        }

        if let Some(max_n) = self.max_entries {
            while self.uids.len() > max_n {
                let oldest_seq = *self.lru_order.keys().next().unwrap();
                let oldest_uid = self.lru_order.get(&oldest_seq).unwrap().clone();
                self.remove_entry(&oldest_uid);
            }
        }
        Ok(())
    }

    pub fn lookup_exact_key(
        &self,
        exact_key: &str,
        class_label: Option<&str>,
        include_embeddings: bool,
    ) -> Vec<GalleryHitRecord> {
        let Some(uids) = self.exact_index.get(exact_key) else {
            return Vec::new();
        };
        let d = self.dim;
        let mut out = Vec::new();
        for uid in uids {
            if let Some(&slot) = self.uid_to_slot.get(uid) {
                if let Some(cls) = class_label {
                    if self.class_labels[slot] != cls {
                        continue;
                    }
                }
                let alt_emb = if include_embeddings && self.alt_slot[slot] != usize::MAX {
                    let ai = self.alt_slot[slot];
                    Some(self.alt_embs_f32[(ai * d)..((ai + 1) * d)].to_vec())
                } else {
                    None
                };
                out.push(GalleryHitRecord {
                    uid: self.uids[slot].clone(),
                    global_id: self.global_ids[slot].clone(),
                    camera_id: self.camera_ids[slot].clone(),
                    class_label: self.class_labels[slot].clone(),
                    t_start_ms: self.t_start_ms[slot],
                    t_end_ms: self.t_end_ms[slot],
                    exact_key: self.exact_keys[slot].clone(),
                    sim: 1.0,
                    part_vis: self.part_vis[slot],
                    emb: if include_embeddings {
                        Some(self.embs_f32[(slot * d)..((slot + 1) * d)].to_vec())
                    } else {
                        None
                    },
                    alt_emb,
                });
            }
        }
        out
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn slot_passes_filters(
        &self,
        slot: usize,
        class_label: Option<&str>,
        allowed_set: Option<&BTreeSet<&str>>,
        allowed_cam_set: Option<&BTreeSet<&str>>,
        exclude_camera_id: Option<&str>,
        excluded_uid_set: &BTreeSet<&str>,
        min_t_ms: Option<i64>,
        max_t_ms: Option<i64>,
    ) -> bool {
        if !excluded_uid_set.is_empty() && excluded_uid_set.contains(self.uids[slot].as_str()) {
            return false;
        }
        if let Some(allowed_cams) = allowed_cam_set {
            if !allowed_cams.contains(self.camera_ids[slot].as_str()) {
                return false;
            }
        }
        if let Some(ex_cam) = exclude_camera_id {
            if self.camera_ids[slot] == ex_cam {
                return false;
            }
        }
        if let Some(cls) = class_label {
            if self.class_labels[slot] != cls {
                return false;
            }
        }
        if let Some(allowed) = allowed_set {
            if !allowed.contains(self.class_labels[slot].as_str()) {
                return false;
            }
        }
        if let Some(min_t) = min_t_ms {
            if self.t_end_ms[slot] < min_t {
                return false;
            }
        }
        if let Some(max_t) = max_t_ms {
            if self.t_start_ms[slot] > max_t {
                return false;
            }
        }
        true
    }

    #[inline]
    fn score_slot(
        &self,
        slot: usize,
        q_norm: &[f32],
        q_i8: Option<(&[i8], f32)>,
        q_part_sq: [f64; 3],
        part_vis_q: (f64, f64),
    ) -> f64 {
        let d = self.dim;
        let pv_p = self.part_vis[slot];
        if let Some((qi8, q_scale)) = q_i8 {
            if part_vis_q.0.min(part_vis_q.1) >= 0.40 && pv_p.0.min(pv_p.1) >= 0.40 {
                let raw = (self.dot_i8)(qi8, &self.embs_i8[(slot * d)..((slot + 1) * d)]);
                let mut sim = ((raw as f64) * (q_scale as f64) * (self.emb_i8_scales[slot] as f64))
                    .clamp(-1.0, 1.0);
                let alt_idx = self.alt_slot[slot];
                if alt_idx != usize::MAX {
                    let alt_raw = (self.dot_i8)(
                        qi8,
                        &self.alt_embs_i8[(alt_idx * d)..((alt_idx + 1) * d)],
                    );
                    let alt_sim = ((alt_raw as f64)
                        * (q_scale as f64)
                        * (self.alt_i8_scales[alt_idx] as f64))
                        .clamp(-1.0, 1.0);
                    if alt_sim > sim {
                        sim = alt_sim;
                    }
                }
                return sim;
            }
        }

        let q_ref = PartVecRef {
            emb: q_norm,
            part_sq: q_part_sq,
            vis: part_vis_q,
        };
        let mut sim = part_aware_cosine_sim_precomputed(
            PartVecRef {
                emb: q_ref.emb,
                part_sq: q_ref.part_sq,
                vis: q_ref.vis,
            },
            PartVecRef {
                emb: &self.embs_f32[(slot * d)..((slot + 1) * d)],
                part_sq: self.part_sq[slot],
                vis: pv_p,
            },
            0.40,
            self.tri_part,
            self.dot_f32,
        );
        let alt_idx = self.alt_slot[slot];
        if alt_idx != usize::MAX {
            let alt_sim = part_aware_cosine_sim_precomputed(
                q_ref,
                PartVecRef {
                    emb: &self.alt_embs_f32[(alt_idx * d)..((alt_idx + 1) * d)],
                    part_sq: self.alt_part_sq[alt_idx],
                    vis: pv_p,
                },
                0.40,
                self.tri_part,
                self.dot_f32,
            );
            if alt_sim > sim {
                sim = alt_sim;
            }
        }
        sim
    }

    fn finish_top_k(
        &self,
        mut candidates: Vec<(f64, usize)>,
        top_k: usize,
    ) -> Vec<GalleryHitRecord> {
        let cmp = |a: &(f64, usize), b: &(f64, usize)| match b.0.total_cmp(&a.0) {
            Ordering::Equal => self.uids[a.1].cmp(&self.uids[b.1]),
            ord => ord,
        };
        if candidates.len() > top_k {
            candidates.select_nth_unstable_by(top_k - 1, cmp);
            candidates.truncate(top_k);
        }
        candidates.sort_by(cmp);

        candidates
            .into_iter()
            .map(|(sim, slot)| GalleryHitRecord {
                uid: self.uids[slot].clone(),
                global_id: self.global_ids[slot].clone(),
                camera_id: self.camera_ids[slot].clone(),
                class_label: self.class_labels[slot].clone(),
                t_start_ms: self.t_start_ms[slot],
                t_end_ms: self.t_end_ms[slot],
                exact_key: self.exact_keys[slot].clone(),
                sim,
                part_vis: self.part_vis[slot],
                emb: None,
                alt_emb: None,
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        query_emb: Vec<f64>,
        top_k: usize,
        class_label: Option<&str>,
        allowed_classes: Option<&[String]>,
        exclude_camera_id: Option<&str>,
        exclude_uids: Option<&[String]>,
        min_t_ms: Option<i64>,
        max_t_ms: Option<i64>,
        min_sim: f64,
        part_vis_q: (f64, f64),
        allowed_camera_ids: Option<&[String]>,
        approximate: bool,
    ) -> Result<Vec<GalleryHitRecord>, String> {
        let q_norm = validate_and_normalize_f64(&query_emb, self.dim, "query_emb")?;
        if top_k == 0 || self.uids.is_empty() {
            return Ok(Vec::new());
        }

        let allowed_set: Option<BTreeSet<&str>> =
            allowed_classes.map(|xs| xs.iter().map(|s| s.as_str()).collect());
        let allowed_cam_set: Option<BTreeSet<&str>> =
            allowed_camera_ids.map(|xs| xs.iter().map(|s| s.as_str()).collect());
        let excluded_uid_set: BTreeSet<&str> = exclude_uids
            .map(|xs| xs.iter().map(|s| s.as_str()).collect())
            .unwrap_or_default();

        let q_part_sq = compute_part_sq(&q_norm, self.tri_part, self.dot_f32);
        let q_quant = if approximate {
            Some(quantize_symmetric_i8(&q_norm))
        } else {
            None
        };
        let q_i8_ref = q_quant.as_ref().map(|(v, s)| (v.as_slice(), *s));

        let n = self.uids.len();
        let candidates: Vec<(f64, usize)> = if n >= 512 {
            (0..n)
                .into_par_iter()
                .filter_map(|slot| {
                    if !self.slot_passes_filters(
                        slot,
                        class_label,
                        allowed_set.as_ref(),
                        allowed_cam_set.as_ref(),
                        exclude_camera_id,
                        &excluded_uid_set,
                        min_t_ms,
                        max_t_ms,
                    ) {
                        return None;
                    }
                    let sim = self.score_slot(slot, &q_norm, q_i8_ref, q_part_sq, part_vis_q);
                    if sim >= min_sim {
                        Some((sim, slot))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            let mut out = Vec::new();
            for slot in 0..n {
                if !self.slot_passes_filters(
                    slot,
                    class_label,
                    allowed_set.as_ref(),
                    allowed_cam_set.as_ref(),
                    exclude_camera_id,
                    &excluded_uid_set,
                    min_t_ms,
                    max_t_ms,
                ) {
                    continue;
                }
                let sim = self.score_slot(slot, &q_norm, q_i8_ref, q_part_sq, part_vis_q);
                if sim >= min_sim {
                    out.push((sim, slot));
                }
            }
            out
        };

        Ok(self.finish_top_k(candidates, top_k))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_batch_flat(
        &self,
        queries_flat: &[f32],
        n_queries: usize,
        top_k: usize,
        class_label: Option<&str>,
        allowed_classes: Option<&[String]>,
        exclude_camera_id: Option<&str>,
        exclude_uids: Option<&[String]>,
        min_t_ms: Option<i64>,
        max_t_ms: Option<i64>,
        min_sim: f64,
        part_vis_qs: &[(f64, f64)],
        allowed_camera_ids: Option<&[String]>,
        approximate: bool,
    ) -> Result<Vec<Vec<GalleryHitRecord>>, String> {
        let d = self.dim;
        if queries_flat.len() != n_queries * d {
            return Err(format!(
                "CV_MTMC_001: query batch flat length {} != {n_queries} * {d}",
                queries_flat.len()
            ));
        }
        if part_vis_qs.len() != n_queries {
            return Err(format!(
                "CV_MTMC_001: part_vis_qs len {} != {n_queries}",
                part_vis_qs.len()
            ));
        }
        let mut norm_queries: Vec<Vec<f32>> = Vec::with_capacity(n_queries);
        for qi in 0..n_queries {
            let slice = &queries_flat[(qi * d)..((qi + 1) * d)];
            norm_queries.push(validate_and_normalize_f32(slice, d, "query_emb")?);
        }
        if n_queries == 0 {
            return Ok(Vec::new());
        }
        if top_k == 0 || self.uids.is_empty() {
            return Ok(vec![Vec::new(); n_queries]);
        }

        let allowed_set: Option<BTreeSet<&str>> =
            allowed_classes.map(|xs| xs.iter().map(|s| s.as_str()).collect());
        let allowed_cam_set: Option<BTreeSet<&str>> =
            allowed_camera_ids.map(|xs| xs.iter().map(|s| s.as_str()).collect());
        let excluded_uid_set: BTreeSet<&str> = exclude_uids
            .map(|xs| xs.iter().map(|s| s.as_str()).collect())
            .unwrap_or_default();

        // Pre-filter matching gallery slots once for the entire batch.
        let matching_slots: Vec<usize> = (0..self.uids.len())
            .filter(|&slot| {
                self.slot_passes_filters(
                    slot,
                    class_label,
                    allowed_set.as_ref(),
                    allowed_cam_set.as_ref(),
                    exclude_camera_id,
                    &excluded_uid_set,
                    min_t_ms,
                    max_t_ms,
                )
            })
            .collect();

        if matching_slots.is_empty() {
            return Ok(vec![Vec::new(); n_queries]);
        }

        let per_query = |qi: usize| -> Vec<GalleryHitRecord> {
            let q_norm = &norm_queries[qi];
            let pv_q = part_vis_qs[qi];
            let q_part_sq = compute_part_sq(q_norm, self.tri_part, self.dot_f32);
            let q_quant = if approximate {
                Some(quantize_symmetric_i8(q_norm))
            } else {
                None
            };
            let q_i8_ref = q_quant.as_ref().map(|(v, s)| (v.as_slice(), *s));

            let mut candidates = Vec::new();
            for &slot in &matching_slots {
                let sim = self.score_slot(slot, q_norm, q_i8_ref, q_part_sq, pv_q);
                if sim >= min_sim {
                    candidates.push((sim, slot));
                }
            }
            self.finish_top_k(candidates, top_k)
        };

        let results: Vec<Vec<GalleryHitRecord>> = if n_queries >= 2 {
            (0..n_queries).into_par_iter().map(per_query).collect()
        } else {
            (0..n_queries).map(per_query).collect()
        };
        Ok(results)
    }

    pub fn rebind_global_id(&mut self, old_global_id: &str, new_global_id: &str) -> usize {
        if old_global_id == new_global_id {
            return self.gid_index.get(old_global_id).map_or(0, BTreeSet::len);
        }
        let Some(uids) = self.gid_index.remove(old_global_id) else {
            return 0;
        };
        let changed = uids.len();
        let dst = self.gid_index.entry(new_global_id.to_string()).or_default();
        for uid in uids {
            if let Some(&slot) = self.uid_to_slot.get(&uid) {
                self.global_ids[slot] = new_global_id.to_string();
            }
            dst.insert(uid);
        }
        changed
    }

    pub fn delete_by_uids(&mut self, uids: &[String]) -> usize {
        let mut removed = 0;
        for uid in uids {
            if self.remove_entry(uid) {
                removed += 1;
            }
        }
        removed
    }

    pub fn evict_older_than(&mut self, cutoff_ms: i64) -> usize {
        let victims: Vec<String> = (0..self.uids.len())
            .filter(|&slot| self.t_end_ms[slot] < cutoff_ms)
            .map(|slot| self.uids[slot].clone())
            .collect();
        for uid in &victims {
            self.remove_entry(uid);
        }
        victims.len()
    }

    pub fn clear(&mut self) {
        self.uid_to_slot.clear();
        self.lru_order.clear();
        self.exact_index.clear();
        self.gid_index.clear();
        self.uids.clear();
        self.global_ids.clear();
        self.camera_ids.clear();
        self.class_labels.clear();
        self.t_start_ms.clear();
        self.t_end_ms.clear();
        self.exact_keys.clear();
        self.part_vis.clear();
        self.seqs.clear();
        self.embs_f32.clear();
        self.embs_i8.clear();
        self.emb_i8_scales.clear();
        self.part_sq.clear();
        self.alt_slot.clear();
        self.alt_embs_f32.clear();
        self.alt_embs_i8.clear();
        self.alt_i8_scales.clear();
        self.alt_part_sq.clear();
        self.alt_owner_slot.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gallery_lru_and_exact_index() {
        let mut g = RustVectorGallery::new(4, Some(2), "half_split").unwrap();
        g.upsert(
            "u1".into(),
            "g1".into(),
            "c1".into(),
            "car".into(),
            0,
            100,
            vec![1.0, 0.0, 0.0, 0.0],
            None,
            (1.0, 1.0),
            Some("PLATE-1".into()),
        )
        .unwrap();
        g.upsert(
            "u2".into(),
            "g2".into(),
            "c1".into(),
            "car".into(),
            10,
            110,
            vec![0.0, 1.0, 0.0, 0.0],
            Some(vec![0.0, 0.0, 1.0, 0.0]),
            (1.0, 1.0),
            Some("PLATE-2".into()),
        )
        .unwrap();
        g.upsert(
            "u3".into(),
            "g3".into(),
            "c2".into(),
            "bus".into(),
            20,
            120,
            vec![0.0, 0.0, 1.0, 0.0],
            Some(vec![0.0, 0.0, 0.0, 1.0]),
            (1.0, 1.0),
            None,
        )
        .unwrap();
        assert_eq!(g.len(), 2);
        assert!(g.lookup_exact_key("PLATE-1", None, false).is_empty());
        assert_eq!(g.lookup_exact_key("PLATE-2", None, true).len(), 1);
        assert_eq!(g.rebind_global_id("g2", "g99"), 1);
        let hits = g
            .search(
                vec![0.0, 1.0, 0.0, 0.0],
                2,
                None,
                None,
                None,
                None,
                None,
                None,
                0.5,
                (1.0, 1.0),
                None,
                false,
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].global_id, "g99");
    }

    #[test]
    fn test_gallery_search_batch_and_quantized_i8() {
        let mut g = RustVectorGallery::new(4, None, "half_split").unwrap();
        g.upsert(
            "u1".into(),
            "g1".into(),
            "c1".into(),
            "car".into(),
            0,
            10,
            vec![1.0, 0.0, 0.0, 0.0],
            None,
            (1.0, 1.0),
            None,
        )
        .unwrap();
        g.upsert(
            "u2".into(),
            "g2".into(),
            "c2".into(),
            "car".into(),
            0,
            10,
            vec![0.0, 1.0, 0.0, 0.0],
            None,
            (1.0, 1.0),
            None,
        )
        .unwrap();
        let flat = vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let pvs = vec![(1.0, 1.0), (1.0, 1.0)];
        let batch_exact = g
            .search_batch_flat(
                &flat, 2, 1, None, None, None, None, None, None, 0.0, &pvs, None, false,
            )
            .unwrap();
        let batch_i8 = g
            .search_batch_flat(
                &flat, 2, 1, None, None, None, None, None, None, 0.0, &pvs, None, true,
            )
            .unwrap();
        assert_eq!(batch_exact[0][0].uid, "u1");
        assert_eq!(batch_exact[1][0].uid, "u2");
        assert_eq!(batch_i8[0][0].uid, "u1");
        assert_eq!(batch_i8[1][0].uid, "u2");
    }
}
