//! SIMD-friendly cosine search, O(1) exact_key index, and deterministic LRU VectorGallery.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Debug)]
struct GalleryEntry {
    uid: String,
    global_id: String,
    camera_id: String,
    class_label: String,
    t_start_ms: i64,
    t_end_ms: i64,
    exact_key: Option<String>,
    emb: Vec<f32>,
    alt_emb: Option<Vec<f32>>,
    part_vis: (f64, f64),
    seq: u64,
}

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

fn validate_and_normalize(vec: &[f64], dim: usize, name: &str) -> Result<Vec<f32>, String> {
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
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f64 {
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

#[inline]
fn dot_f32_as_f64(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU runtime check verified AVX2 + FMA support.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline]
fn part_aware_cosine_sim(
    q: &[f32],
    p: &[f32],
    part_vis_q: (f64, f64),
    part_vis_p: (f64, f64),
    occ_threshold: f64,
    tri_part: bool,
) -> f64 {
    let full_dot = dot_f32_as_f64(q, p);
    if part_vis_q.0.min(part_vis_q.1) >= occ_threshold
        && part_vis_p.0.min(part_vis_p.1) >= occ_threshold
    {
        return full_dot.clamp(-1.0, 1.0);
    }

    if tri_part {
        if q.len() < 512 {
            return full_dot.clamp(-1.0, 1.0);
        }
        let v_up = part_vis_q.0.min(part_vis_p.0);
        let v_lo = part_vis_q.1.min(part_vis_p.1);
        let w_u = if v_up >= occ_threshold { 1.0 } else { 0.15 };
        let w_l = if v_lo >= occ_threshold { 1.0 } else { 0.15 };
        let g = dot_f32_as_f64(&q[..256], &p[..256]);
        let u = dot_f32_as_f64(&q[256..384], &p[256..384]);
        let l = dot_f32_as_f64(&q[384..512], &p[384..512]);
        let nq = (dot_f32_as_f64(&q[..256], &q[..256])
            + w_u * w_u * dot_f32_as_f64(&q[256..384], &q[256..384])
            + w_l * w_l * dot_f32_as_f64(&q[384..512], &q[384..512]))
        .sqrt();
        let np = (dot_f32_as_f64(&p[..256], &p[..256])
            + w_u * w_u * dot_f32_as_f64(&p[256..384], &p[256..384])
            + w_l * w_l * dot_f32_as_f64(&p[384..512], &p[384..512]))
        .sqrt();
        let denom = nq * np;
        if denom <= 1e-12 {
            return 0.0;
        }
        return ((g + w_u * w_u * u + w_l * w_l * l) / denom).clamp(-1.0, 1.0);
    }

    let mid = q.len() / 2;
    if mid == 0 {
        return full_dot.clamp(-1.0, 1.0);
    }

    let q_top = &q[..mid];
    let p_top = &p[..mid];
    let q_bot = &q[mid..];
    let p_bot = &p[mid..];

    let nt_q = dot_f32_as_f64(q_top, q_top).sqrt();
    let nt_p = dot_f32_as_f64(p_top, p_top).sqrt();
    let sim_top = if nt_q > 1e-6 && nt_p > 1e-6 {
        dot_f32_as_f64(q_top, p_top) / (nt_q * nt_p)
    } else {
        0.0
    };

    let nb_q = dot_f32_as_f64(q_bot, q_bot).sqrt();
    let nb_p = dot_f32_as_f64(p_bot, p_bot).sqrt();
    let sim_bot = if nb_q > 1e-6 && nb_p > 1e-6 {
        dot_f32_as_f64(q_bot, p_bot) / (nb_q * nb_p)
    } else {
        0.0
    };

    let raw_top = part_vis_q.0.min(part_vis_p.0).max(0.0);
    let raw_bot = part_vis_q.1.min(part_vis_p.1).max(0.0);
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
        return full_dot.clamp(-1.0, 1.0);
    }
    ((w_top * sim_top + w_bot * sim_bot) / denom).clamp(-1.0, 1.0)
}

pub struct RustVectorGallery {
    dim: usize,
    max_entries: Option<usize>,
    tri_part: bool,
    next_seq: u64,
    entries: HashMap<String, GalleryEntry>,
    lru_order: BTreeMap<u64, String>,
    exact_index: HashMap<String, BTreeSet<String>>,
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
        Ok(Self {
            dim,
            max_entries,
            tri_part,
            next_seq: 1,
            entries: HashMap::new(),
            lru_order: BTreeMap::new(),
            exact_index: HashMap::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn remove_entry(&mut self, uid: &str) -> bool {
        let Some(old) = self.entries.remove(uid) else {
            return false;
        };
        self.lru_order.remove(&old.seq);
        if let Some(ref ek) = old.exact_key {
            if let Some(bucket) = self.exact_index.get_mut(ek) {
                bucket.remove(uid);
                if bucket.is_empty() {
                    self.exact_index.remove(ek);
                }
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
        let norm_emb = validate_and_normalize(&emb, self.dim, "emb")?;
        let norm_alt = match alt_emb {
            Some(ref a) => Some(validate_and_normalize(a, self.dim, "alt_emb")?),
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
        self.lru_order.insert(seq, uid.clone());
        self.entries.insert(
            uid.clone(),
            GalleryEntry {
                uid,
                global_id,
                camera_id,
                class_label,
                t_start_ms,
                t_end_ms,
                exact_key,
                emb: norm_emb,
                alt_emb: norm_alt,
                part_vis,
                seq,
            },
        );

        if let Some(max_n) = self.max_entries {
            while self.entries.len() > max_n {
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
        let mut out = Vec::new();
        for uid in uids {
            if let Some(entry) = self.entries.get(uid) {
                if let Some(cls) = class_label {
                    if entry.class_label != cls {
                        continue;
                    }
                }
                out.push(GalleryHitRecord {
                    uid: entry.uid.clone(),
                    global_id: entry.global_id.clone(),
                    camera_id: entry.camera_id.clone(),
                    class_label: entry.class_label.clone(),
                    t_start_ms: entry.t_start_ms,
                    t_end_ms: entry.t_end_ms,
                    exact_key: entry.exact_key.clone(),
                    sim: 1.0,
                    part_vis: entry.part_vis,
                    emb: if include_embeddings {
                        Some(entry.emb.clone())
                    } else {
                        None
                    },
                    alt_emb: if include_embeddings {
                        entry.alt_emb.clone()
                    } else {
                        None
                    },
                });
            }
        }
        out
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
    ) -> Result<Vec<GalleryHitRecord>, String> {
        let q_norm = validate_and_normalize(&query_emb, self.dim, "query_emb")?;
        if top_k == 0 || self.entries.is_empty() {
            return Ok(Vec::new());
        }

        let allowed_set: Option<BTreeSet<&str>> =
            allowed_classes.map(|xs| xs.iter().map(|s| s.as_str()).collect());
        let allowed_cam_set: Option<BTreeSet<&str>> =
            allowed_camera_ids.map(|xs| xs.iter().map(|s| s.as_str()).collect());
        let excluded_uid_set: BTreeSet<&str> = exclude_uids
            .map(|xs| xs.iter().map(|s| s.as_str()).collect())
            .unwrap_or_default();

        let mut candidates: Vec<(f64, &GalleryEntry)> = Vec::new();
        for entry in self.entries.values() {
            if excluded_uid_set.contains(entry.uid.as_str()) {
                continue;
            }
            if let Some(ref allowed_cams) = allowed_cam_set {
                if !allowed_cams.contains(entry.camera_id.as_str()) {
                    continue;
                }
            }
            if let Some(ex_cam) = exclude_camera_id {
                if entry.camera_id == ex_cam {
                    continue;
                }
            }
            if let Some(cls) = class_label {
                if entry.class_label != cls {
                    continue;
                }
            }
            if let Some(ref allowed) = allowed_set {
                if !allowed.contains(entry.class_label.as_str()) {
                    continue;
                }
            }
            if let Some(min_t) = min_t_ms {
                if entry.t_end_ms < min_t {
                    continue;
                }
            }
            if let Some(max_t) = max_t_ms {
                if entry.t_start_ms > max_t {
                    continue;
                }
            }

            let mut sim = part_aware_cosine_sim(
                &q_norm,
                &entry.emb,
                part_vis_q,
                entry.part_vis,
                0.40,
                self.tri_part,
            );
            if let Some(ref alt) = entry.alt_emb {
                let alt_sim = part_aware_cosine_sim(
                    &q_norm,
                    alt,
                    part_vis_q,
                    entry.part_vis,
                    0.40,
                    self.tri_part,
                );
                if alt_sim > sim {
                    sim = alt_sim;
                }
            }
            if sim < min_sim {
                continue;
            }
            candidates.push((sim, entry));
        }

        let cmp = |a: &(f64, &GalleryEntry), b: &(f64, &GalleryEntry)| match b.0.total_cmp(&a.0) {
            Ordering::Equal => a.1.uid.cmp(&b.1.uid),
            ord => ord,
        };
        if candidates.len() > top_k {
            candidates.select_nth_unstable_by(top_k - 1, cmp);
            candidates.truncate(top_k);
        }
        candidates.sort_by(cmp);

        let hits = candidates
            .into_iter()
            .map(|(sim, entry)| GalleryHitRecord {
                uid: entry.uid.clone(),
                global_id: entry.global_id.clone(),
                camera_id: entry.camera_id.clone(),
                class_label: entry.class_label.clone(),
                t_start_ms: entry.t_start_ms,
                t_end_ms: entry.t_end_ms,
                exact_key: entry.exact_key.clone(),
                sim,
                part_vis: entry.part_vis,
                emb: None,
                alt_emb: None,
            })
            .collect();
        Ok(hits)
    }

    pub fn rebind_global_id(&mut self, old_global_id: &str, new_global_id: &str) -> usize {
        let mut changed = 0;
        for entry in self.entries.values_mut() {
            if entry.global_id == old_global_id {
                entry.global_id = new_global_id.to_string();
                changed += 1;
            }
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
        let victims: Vec<String> = self
            .entries
            .values()
            .filter(|e| e.t_end_ms < cutoff_ms)
            .map(|e| e.uid.clone())
            .collect();
        for uid in &victims {
            self.remove_entry(uid);
        }
        victims.len()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru_order.clear();
        self.exact_index.clear();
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
            None,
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
            None,
            (1.0, 1.0),
            None,
        )
        .unwrap();
        assert_eq!(g.len(), 2);
        assert!(g.lookup_exact_key("PLATE-1", None, false).is_empty());
        assert_eq!(g.lookup_exact_key("PLATE-2", None, false).len(), 1);
    }
}
