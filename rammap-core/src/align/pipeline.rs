//! Top-level alignment pipeline orchestration.
//!
//! `process_query` is the main entry point for each read: it drives the full
//! map -> align -> filter -> MAPQ -> format pipeline. `align_single_mapping`
//! handles one chain: extracts the target region from the packed index,
//! adjusts coordinates, and invokes the DP kernel. Key types are
//! `ProcessedQuery` (per-read output bundle) and `AlnResult` (one alignment's
//! score, CIGAR, coordinates, and optional tags). Final output is emitted as
//! PAF or SAM via `format_output`.

use crate::align::map::{MapOptions, map_query, map_query_multi, MapContext, Mapping, AlignFlags, compute_bounds_from_squeezed};
use crate::align::pair::{PeReg, pair_alignments};
use crate::align::sketch::Minimizer;
use crate::align::index::Index;
use crate::align::extend::{AlignmentContext, AlignAnchorContext, align_anchors, build_scoring_matrix_full, convert_cigar_to_eqx_pub, fix_cigar_pub, fmt_cigar, fmt_cs, fmt_ds, fmt_md, CigarOp};
use crate::align::filter::{FilterParams, ParentState, FilterableItem, check_secondary_filter, scale_alt_score};
use crate::align::sort::radix_sort_128x_pair;
use crate::align::extend::{rev_comp, rev_comp_nt4, encode_nt4_rc};
use std::borrow::Cow;
use std::fmt::Write;
use crate::align::stats::AlignmentStats;
use crate::align::junc::JunctionDb;
use crate::align::jump::JumpDb;
use serde::{Serialize, Deserialize};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

/// Encode ASCII base to 0-4 (A=0,C=1,G=2,T=3,N=4)
#[inline]
fn encode_nt4(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

#[inline]
fn fast_log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let log_2 = ((bits >> 23) & 255) as f32 - 128.0;
    let mut z_bits = bits;
    z_bits &= !(255 << 23);
    z_bits += 127 << 23;
    let z = f32::from_bits(z_bits);
    log_2 + ((-0.34484843 * z + 2.024_665_8) * z - 0.674_877_6)
}

// Compute dp_max (maximum segment alignment score) with log-gap scoring
/// Compute dp_max by walking the CIGAR base-by-base.
/// Uses the full scoring matrix for per-base scoring (important for transition scoring).
/// qseq/tseq are the aligned regions (0-indexed, encoded as 0=A,1=C,2=G,3=T,4=N).
fn compute_alignment_score_max(ops: &[CigarOp], mat: &[i8; 25], q: i32, e: i32, qseq: &[u8], tseq: &[u8], log_gap: bool) -> i32 {
    let mut s: f64 = 0.0;
    let mut max: f64 = 0.0;
    let mut qoff: usize = 0;
    let mut toff: usize = 0;
    for op in ops {
        let len = op.len as usize;
        match op.op {
            '=' | 'X' | 'M' => {
                // Walk base-by-base, look up score from matrix
                for l in 0..len {
                    let cq = if qoff + l < qseq.len() { qseq[qoff + l] as usize } else { 4 };
                    let ct = if toff + l < tseq.len() { tseq[toff + l] as usize } else { 4 };
                    s += mat[ct * 5 + cq] as f64;
                    if s < 0.0 { s = 0.0; }
                    else if s > max { max = s; }
                }
                qoff += len;
                toff += len;
            }
            'I' => {
                // log_gap uses logarithmic penalty, else flat q+e
                if log_gap {
                    s -= (q as f64) + (e as f64) * fast_log2(1.0 + len as f32) as f64;
                } else {
                    s -= (q + e) as f64;
                }
                if s < 0.0 { s = 0.0; }
                qoff += len;
            }
            'D' => {
                // same log_gap vs flat distinction
                if log_gap {
                    s -= (q as f64) + (e as f64) * fast_log2(1.0 + len as f32) as f64;
                } else {
                    s -= (q + e) as f64;
                }
                if s < 0.0 { s = 0.0; }
                toff += len;
            }
            'N' => {
                toff += len;
            }
            _ => {}
        }
    }
    (max + 0.499) as i32
}

/// CIGAR-derived alignment statistics: matches, edit distance, divergence, etc.
/// Shared by align_single_mapping and try_align_inversion to avoid code duplication.
pub struct CigarStats {
    pub matches: usize,
    pub edit_distance: u32,
    pub block_len: usize,
    pub num_ambiguous: usize,
    pub divergence: f64,
    pub has_n_skip: bool,
    pub gap_opens: u32,
}

/// Output format configuration: controls which tags/features to generate.
#[derive(Debug, Clone)]
pub struct OutputConfig {
    pub do_cigar: bool,
    pub do_cs: bool,
    pub cs_long: bool,
    pub do_md: bool,
    pub do_ds: bool,
    pub eqx: bool,
    pub output_sam: bool,
    pub rg_id: Option<String>,
    pub split_mode: bool,
}

/// Per-read metadata for output formatting.
pub struct ReadInfo<'a> {
    pub qname: &'a str,
    pub qseq: &'a [u8],
    pub qual: Option<&'a str>,
    pub comment: Option<&'a str>,
    pub n_seg: usize,
    pub seg_idx: usize,
}

/// Intermediate mapping results passed to process_query_core.
pub(crate) struct MapResult {
    pub regs: Vec<Mapping>,
    pub rep_len: usize,
    pub stats: AlignmentStats,
    pub squeezed: Vec<Minimizer>,
}

impl CigarStats {
    /// Compute alignment statistics by walking CIGAR ops and aligned sequences.
    ///
    /// `aln_qseq` and `aln_tseq` are nt4-encoded aligned regions (0=A,1=C,2=G,3=T,4+=N).
    pub fn from_cigar(ops: &[CigarOp], aln_qseq: &[u8], aln_tseq: &[u8]) -> Self {
        // Phase 1: Count CIGAR operations
        let mut m_cnt: u32 = 0;
        let mut x_cnt: u32 = 0;
        let mut i_cnt: u32 = 0;
        let mut d_cnt: u32 = 0;
        let mut n_gapo: u32 = 0;
        let mut has_n_skip = false;
        for op in ops {
            match op.op {
                '=' => m_cnt += op.len,
                'X' => x_cnt += op.len,
                'I' => { i_cnt += op.len; n_gapo += 1; }
                'D' => { d_cnt += op.len; n_gapo += 1; }
                'M' => m_cnt += op.len,
                'N' => { has_n_skip = true; }
                _ => {}
            }
        }

        // Phase 2: Count ambiguous bases (N) by walking CIGAR + sequences
        let mut n_ambi: u32 = 0;
        let mut n_ambi_match: u32 = 0;
        {
            let mut qi: usize = 0;
            let mut ti: usize = 0;
            for op in ops {
                let len = op.len as usize;
                match op.op {
                    '=' | 'X' | 'M' => {
                        for l in 0..len {
                            if (qi + l < aln_qseq.len() && aln_qseq[qi + l] > 3)
                                || (ti + l < aln_tseq.len() && aln_tseq[ti + l] > 3)
                            {
                                n_ambi += 1;
                                if op.op == '=' || op.op == 'M' {
                                    n_ambi_match += 1;
                                }
                            }
                        }
                        qi += len;
                        ti += len;
                    }
                    'I' => {
                        for l in 0..len {
                            if qi + l < aln_qseq.len() && aln_qseq[qi + l] > 3 {
                                n_ambi += 1;
                            }
                        }
                        qi += len;
                    }
                    'D' => {
                        for l in 0..len {
                            if ti + l < aln_tseq.len() && aln_tseq[ti + l] > 3 {
                                n_ambi += 1;
                            }
                        }
                        ti += len;
                    }
                    'N' => { ti += len; }
                    _ => {}
                }
            }
        }

        // Phase 3: Compute derived statistics
        let matches = (m_cnt - n_ambi_match) as usize;
        let edit_distance = x_cnt + i_cnt + d_cnt + n_ambi_match;
        let block_len = (m_cnt + x_cnt + i_cnt + d_cnt - n_ambi) as usize;
        let nn = n_ambi as usize;

        let n_gap = i_cnt + d_cnt;
        let event_denom = block_len as f64 + nn as f64 - n_gap as f64 + n_gapo as f64;
        let divergence = if event_denom > 0.0 {
            1.0 - matches as f64 / event_denom
        } else {
            0.0
        };

        CigarStats { matches, edit_distance, block_len, num_ambiguous: nn, divergence, has_n_skip, gap_opens: n_gapo }
    }
}

// Stats needed for dp_max recalculation
pub struct DpRecalcInfo {
    pub match_len: i32,
    pub block_len: i32,
    pub num_ambiguous: i32,
    pub gap_bases: i32,
    pub gap_opens: i32,
    pub sum_log_gap: f64,
}

impl DpRecalcInfo {
    fn from_ops(ops: &[CigarOp]) -> Self {
        let mut mlen = 0i32;
        let mut blen = 0i32;
        let mut n_gap = 0i32;
        let mut n_gapo = 0i32;
        let mut sum_log_gap = 0.0f64;
        for op in ops {
            match op.op {
                '=' | 'M' => { mlen += op.len as i32; blen += op.len as i32; }
                'X' => { blen += op.len as i32; }
                'I' | 'D' => {
                    blen += op.len as i32;
                    n_gapo += 1;
                    n_gap += op.len as i32;
                    sum_log_gap += fast_log2(1.0 + op.len as f32) as f64;
                }
                _ => {}
            }
        }
        DpRecalcInfo { match_len: mlen, block_len: blen, num_ambiguous: 0, gap_bases: n_gap, gap_opens: n_gapo, sum_log_gap }
    }

    /// Reconstruct DpRecalcInfo from a CIGAR string (e.g. "10M2I5M3D8M").
    pub fn from_cigar_str(cigar: &str) -> Self {
        let mut mlen = 0i32;
        let mut blen = 0i32;
        let mut n_gap = 0i32;
        let mut n_gapo = 0i32;
        let mut sum_log_gap = 0.0f64;
        let mut num = 0u32;
        for c in cigar.chars() {
            if c.is_ascii_digit() {
                num = num * 10 + (c as u32 - '0' as u32);
            } else {
                let len = num;
                num = 0;
                match c {
                    '=' | 'M' => { mlen += len as i32; blen += len as i32; }
                    'X' => { blen += len as i32; }
                    'I' | 'D' => {
                        blen += len as i32;
                        n_gapo += 1;
                        n_gap += len as i32;
                        sum_log_gap += fast_log2(1.0 + len as f32) as f64;
                    }
                    _ => {} // N, S, H, etc.
                }
            }
        }
        DpRecalcInfo { match_len: mlen, block_len: blen, num_ambiguous: 0, gap_bases: n_gap, gap_opens: n_gapo, sum_log_gap }
    }

    fn event_identity(&self) -> f64 {
        let denom = self.block_len + self.num_ambiguous - self.gap_bases + self.gap_opens;
        if denom <= 0 { return 0.0; }
        self.match_len as f64 / denom as f64
    }

    fn recalc_dp_max(&self, b2: f64, match_sc: i32) -> i32 {
        let n_mis = self.block_len + self.num_ambiguous - self.match_len - self.gap_bases;
        let gap_cost = self.gap_opens as f64 * b2 + self.sum_log_gap;
        let result = match_sc as f64 * (self.match_len as f64 - b2 * n_mis as f64 - gap_cost) + 0.499;
        if result < 0.0 { 0 } else { result as i32 }
    }
}

// Recompute dp_max values using divergence-scaled scoring
pub fn update_dp_max(
    dp_max_vals: &mut [i32],
    recalc_infos: &[DpRecalcInfo],
    qs_vals: &[usize],
    qe_vals: &[usize],
    qlen: usize,
    rank_frac: f32,
    a: i32,
    b: i32,
) {
    if dp_max_vals.len() < 2 { return; }

    let mut max = -1i32;
    let mut max2 = -1i32;
    let mut max_i: Option<usize> = None;

    for (i, &val) in dp_max_vals.iter().enumerate() {
        if val > max {
            max2 = max;
            max = val;
            max_i = Some(i);
        } else if val > max2 {
            max2 = val;
        }
    }

    let max_i = match max_i {
        Some(i) => i,
        None => return,
    };
    if max < 0 || max2 < 0 { return; }

    let qcov = qe_vals[max_i].saturating_sub(qs_vals[max_i]);
    if (qcov as f64) < (qlen as f64 * rank_frac as f64) { return; }
    if (max2 as f64) < (max as f64 * rank_frac as f64) { return; }

    let mut div = 1.0 - recalc_infos[max_i].event_identity();
    if div < 0.02 { div = 0.02; }
    let mut b2 = 0.5 / div;
    if b2 * (a as f64) < b as f64 { b2 = a as f64 / b as f64; }


    for i in 0..dp_max_vals.len() {
        dp_max_vals[i] = recalc_infos[i].recalc_dp_max(b2, a);
    }
}

// Alignment result struct - replaces the unwieldy 18-field tuple
#[derive(Clone, Serialize, Deserialize)]
pub struct AlnResult {
    // Mapping metadata (owned, so splits don't need references)
    pub ref_id: usize,
    pub is_reverse: bool,
    pub chain_score: i32,    // s1 tag (may be reduced after z-drop split)
    pub initial_chain_score: i32,         // initial chain score before splitting
    pub anchor_count: usize, // cm tag (anchor count)
    pub s2_score: Option<i32>,
    pub hash: u32,
    // Alignment results
    pub align_score: i32,
    pub matches: usize,
    pub block_len: usize,
    pub cigar_str: String,
    pub cs_str: String,
    pub ds_str: String,
    pub md_str: String,
    pub query_start: usize,
    pub query_end: usize,
    pub ref_start: usize,
    pub ref_end: usize,
    pub edit_distance: u32,
    pub num_ambiguous: usize,
    pub divergence: f64,
    pub is_secondary: bool,
    pub split: u8,           // z-drop split flag: 1=left part, 2=right part
    pub split_depth: u8,     // 0=original chain, 1=direct split-child, 2+=nested split-of-split
    pub dp_score: i32,       // for sorting (may be recalculated)
    pub dp_score_original: i32, // for ms:i: tag (original)
    pub effective_cnt: i32,  // for post-alignment filtering
    // Pre-alignment n_sub (from first parent assignment call, persists for r[0])
    pub pre_num_suboptimal: i32,
    pub is_spliced: bool,    // true if alignment contains N_SKIP operations (introns)
    pub trans_strand: u8,    // 0=unknown, 1=+strand, 2=-strand, 3=ambiguous
    // Post-alignment parent assignment results (for MAPQ, set during secondary selection)
    pub dp_score_secondary: i32, // best dp_max among children
    pub secondary_chain_score: i32, // best chain_score among children
    pub num_suboptimal: i32, // count of children with similar dp_max
    pub split_inv: bool,     // true if this split part should trigger inversion alignment
    pub inv: bool,           // true if this is an inversion alignment result
    pub proper_frag: bool,   // true if this alignment is part of a concordant PE pair
    pub seg_split: bool,     // true if from seg_gen splitting (post-alignment filter skips cnt check)
    pub div: f32,            // estimated divergence (for dv:f: tag in non-CIGAR PAF)
    pub is_alt: bool,        // true if mapped to an ALT contig
    pub is_root_chain: bool, // true if from a root chain (parent==id), for align1_inv parent check
}

/// Compute fuzzy mlen/blen from anchor array.
fn estimate_match_block_lengths(anchors: &[Minimizer]) -> (usize, usize) {
    if anchors.is_empty() { return (0, 0); }
    let first_span = anchors[0].query_span();
    let mut mlen = first_span;
    let mut blen = first_span;
    for i in 1..anchors.len() {
        let span = anchors[i].query_span();
        let tl = anchors[i].ref_pos().wrapping_sub(anchors[i-1].ref_pos());
        let ql = anchors[i].query_pos().wrapping_sub(anchors[i-1].query_pos());
        blen += if tl > ql { tl } else { ql };
        mlen += if tl > span && ql > span { span } else if tl < ql { tl } else { ql };
    }
    (mlen.max(0) as usize, blen.max(0) as usize)
}

// Helper: align a mapping and produce an AlnResult + DpRecalcInfo + optional split
fn align_single_mapping(
    mapping: &mut Mapping,
    opt: &MapOptions,
    mi: &Index,
    _qseq: &[u8],
    qseq_fwd_nt4: &[u8],
    qseq_rc_nt4: &[u8],
    qlen: usize,
    ctx: &mut AlignmentContext,
    _map_ctx: &mut MapContext,
    out: &OutputConfig,
    squeezed: &[Minimizer],
    splice_flag: AlignFlags,
    junc_db: Option<&JunctionDb>,
) -> (AlnResult, DpRecalcInfo, Option<Mapping>) {
    let mut align_score = mapping.score;
    let mut dp_max = mapping.score;
    let mut recalc_info = DpRecalcInfo { match_len: 0, block_len: 0, num_ambiguous: 0, gap_bases: 0, gap_opens: 0, sum_log_gap: 0.0 };
    let (fuzzy_mlen, fuzzy_blen) = estimate_match_block_lengths(&mapping.anchors);
    let mut matches = fuzzy_mlen;
    let mut block_len = fuzzy_blen;
    let mut cigar_str = String::new();
    let mut cs_str = String::new();
    let mut ds_str = String::new();
    let mut md_str = String::new();
    let mut nm: u32 = 0;
    let mut nn: usize = 0;
    let mut de: f64 = 0.0;
    let mut has_n_skip = false;
    let mut qs = mapping.query_start;
    let mut qe = mapping.query_end;
    let mut rs = mapping.ref_start;
    let mut re = mapping.ref_end;
    let mut effective_cnt = mapping.anchor_count;
    let mut chain_score_adj = mapping.score; // may be reduced after z-drop split
    let mut new_split: Option<Mapping> = None;

    if out.do_cigar {
        let is_qstrand = opt.flags.contains(AlignFlags::QSTRAND);
        let rid = mapping.ref_id;

        let tlen = mi.seqs[rid].len;

        // Compute the [rs0, re0] target-sequence extraction window so the
        // downstream extension-alignment sees the same bytes as a reference
        // bandwidth-bounded extension would. Three coordinate adjustments
        // apply:
        //
        // 1. Bad-diagonal anchors at chain ends are trimmed first; the window
        //    derives from POST-trim chain extents. NO_END_FLT and splice mode
        //    skip the trim and use pre-trim coords.
        //
        // 2. Chain qs/qe are in alignment-space (strand-flipped on the "-"
        //    strand). `mapping.query_start/end` is alignment-space on "+" and
        //    forward-space on "-"; convert before use.
        //
        // 3. Shift chain start/end coords from "start/end+1 of kmer" to
        //    "center of kmer" (non-HPC: subtract `k/2`). HPC uses a
        //    sequence-dependent shift handled inside `align_anchors`.
        let max_gap = opt.chaining.max_gap;
        let a = opt.scoring.match_score;
        let q = opt.scoring.gap_open;
        let e = opt.scoring.gap_extend;
        let end_bonus = opt.alignment.end_bonus;
        let is_sr_mode = opt.flags.contains(AlignFlags::SHORT_READ);
        let is_splice = opt.filtering.is_splice;
        let no_end_flt = opt.flags.contains(AlignFlags::NO_END_FLT);
        let is_hpc = mi.homopolymer_compressed;
        let qlen_i32 = qlen as i32;
        let tlen_i32 = tlen as i32;
        let k_half = (mi.kmer_size as i32) >> 1;

        // The region formula uses two coord conventions:
        //
        //   - rs0_init / re0_init: PRE-trim chain extents in "start-of-kmer"
        //     / "end+1-of-kmer" convention. Used as the initial extraction
        //     bound, then shrunk against the max_gap-bounded window.
        //
        //   - chain_rs / chain_re / chain_qs / chain_qe: POST-trim chain
        //     extents in "center-of-kmer" convention. Used in the
        //     max_gap-bounded computation below.
        //
        // `mapping.{ref,query}_{start,end}` already store PRE-trim
        // start-of-kmer / end+1-of-kmer. On "-" strand, `mapping.query_*`
        // is forward-space; convert to alignment-space before use.
        let rs0_init = mapping.ref_start as i32;
        let re0_init = mapping.ref_end as i32;

        // Compute POST-trim chain extents. The trim depends on mode:
        //   - SR non-HPC: max-stretch trim, result in start-of-kmer /
        //     end+1-of-kmer convention (no center shift).
        //   - Splice: DP-scoring-based trim — fall back to pre-trim extents
        //     here; the wider region is safe.
        //   - Otherwise: bad-end trim, then shift to center-of-kmer.
        //
        // `align_anchors` re-runs the same trim on the same input (position
        // differences are invariant to the constant rgn_off rebase applied
        // below), so the trim is identical.
        let (chain_rs, chain_qs, chain_re, chain_qe) = if mapping.anchors.is_empty() {
            // No anchors (e.g. inversion placeholder). Apply the
            // center-of-kmer shift to PRE-trim chain extents.
            let start_shift = (mi.kmer_size as i32 - 1) - k_half;
            let end_shift = 1 + k_half;
            let (qs0_pre, qe0_pre) = if mapping.is_reverse && !is_qstrand {
                (qlen_i32 - mapping.query_end as i32,
                 qlen_i32 - mapping.query_start as i32)
            } else {
                (mapping.query_start as i32, mapping.query_end as i32)
            };
            (
                rs0_init + start_shift,
                qs0_pre + start_shift,
                re0_init - end_shift,
                qe0_pre - end_shift,
            )
        } else if is_sr_mode {
            // SR: max-stretch trim, start-of-kmer convention (no center shift).
            let (off, cnt) = crate::align::extend::max_stretch(&mapping.anchors);
            let (trim_first_idx, trim_last_idx) = if cnt == 0 {
                (0usize, mapping.anchors.len() - 1)
            } else {
                (off, off + cnt - 1)
            };
            let trim_first = &mapping.anchors[trim_first_idx];
            let trim_last = &mapping.anchors[trim_last_idx];
            let first_q_span = trim_first.query_span();
            (
                trim_first.ref_pos() + 1 - first_q_span,
                trim_first.query_pos() + 1 - first_q_span,
                trim_last.ref_pos() + 1,
                trim_last.query_pos() + 1,
            )
        } else {
            let (trim_first_idx, trim_last_idx) = if !is_splice && !no_end_flt {
                let (off, cnt) = crate::align::extend::fix_bad_ends(
                    &mapping.anchors,
                    opt.chaining.bandwidth,
                    opt.chaining.min_chain_score * 2,
                );
                if cnt == 0 {
                    (0usize, mapping.anchors.len() - 1)
                } else {
                    (off, off + cnt - 1)
                }
            } else {
                (0usize, mapping.anchors.len() - 1)
            };
            let trim_first = &mapping.anchors[trim_first_idx];
            let trim_last = &mapping.anchors[trim_last_idx];
            // Center-of-kmer shift (non-HPC): r = a.x - k/2, q = a.y - k/2.
            (
                trim_first.ref_pos() - k_half,
                trim_first.query_pos() - k_half,
                trim_last.ref_pos() - k_half,
                trim_last.query_pos() - k_half,
            )
        };

        let (rs0, re0) = if is_hpc {
            // HPC mode: the center-of-kmer shift is sequence-dependent
            // (depends on homopolymer runs in qseq/tseq) and can't be
            // computed here without those sequences. The shift is bounded
            // by the kmer span, and the underlying region formula caps the
            // bandwidth contribution at `max_gap` per side; `pad = max_gap *
            // 2` (twice that algorithmic bound) safely contains the exact
            // region. `align_anchors` does its own HPC-aware boundary calc
            // and converges to the precise window.
            let pad = max_gap as usize * 2;
            (
                std::cmp::max(0, mapping.ref_start as i32 - pad as i32),
                std::cmp::min(tlen_i32, mapping.ref_end as i32 + pad as i32),
            )
        } else if is_sr_mode {
            // SR-mode region: post-trim chain (max-stretch).
            let mut l = chain_qs;
            l += if l * a + end_bonus > q { (l * a + end_bonus - q) / e } else { 0 };
            let rs0 = std::cmp::max(0, chain_rs - l);
            let mut l = qlen_i32 - chain_qe;
            l += if l * a + end_bonus > q { (l * a + end_bonus - q) / e } else { 0 };
            let re0 = std::cmp::min(tlen_i32, chain_re + l);
            (rs0, re0)
        } else {
            // Non-SR region. Initial rs0/re0 use PRE-trim chain extents;
            // the max_gap-bounded branch uses POST-trim chain coords.
            let mut rs0 = rs0_init;
            if chain_qs > 0 && chain_rs > 0 {
                let mut l = std::cmp::min(chain_qs, max_gap);
                l += if l * a > q { (l * a - q) / e } else { 0 };
                l = std::cmp::min(l, max_gap);
                l = std::cmp::min(l, chain_rs);
                let rs1 = std::cmp::max(mapping.left_bound_rs1, chain_rs - l);
                rs0 = std::cmp::min(rs0, rs1);
                rs0 = std::cmp::min(rs0, chain_rs);
            }
            let mut re0 = re0_init;
            if chain_qe < qlen_i32 && chain_re < tlen_i32 {
                let mut l = std::cmp::min(qlen_i32 - chain_qe, max_gap);
                l += if l * a > q { (l * a - q) / e } else { 0 };
                l = std::cmp::min(l, max_gap);
                l = std::cmp::min(l, tlen_i32 - chain_re);
                let re1 = std::cmp::min(mapping.right_bound_re1, chain_re + l);
                re0 = std::cmp::max(re0, re1);
            }
            (rs0, re0)
        };

        // SEED_SELF clamp. For diagonal self-mapping chains, restrict the
        // extracted region to within `|chain_qs - chain_rs|` of the chain
        // extents. Uses PRE-trim `mapping.{ref,query}_*`. SEED_SELF chains
        // are always on the "+" strand.
        let (rs0, re0) = if !mapping.anchors.is_empty()
            && (mapping.anchors[0].y & crate::align::map::SEED_SELF) != 0 {
            let r_qs = mapping.query_start as i32;
            let r_rs = mapping.ref_start as i32;
            let r_qe = mapping.query_end as i32;
            let r_re = mapping.ref_end as i32;
            let max_ext_left = (r_qs - r_rs).abs();
            let max_ext_right = (r_qe - r_re).abs();
            let mut rs0 = rs0;
            let mut re0 = re0;
            if r_rs - rs0 > max_ext_left { rs0 = r_rs - max_ext_left; }
            if re0 - r_re > max_ext_right { re0 = r_re + max_ext_right; }
            (rs0, re0)
        } else {
            (rs0, re0)
        };

        let rgn_start = std::cmp::max(0, rs0) as usize;
        let rgn_end = std::cmp::min(tlen_i32, re0) as usize;

        // Extract target region from packed index.
        //
        // Common case (forward strand or non-qstrand): use a thread-local
        // reusable buffer (`ctx.target_buf`), growing with `resize` only
        // when too small. The buffer is left UNINITIALIZED here;
        // `align_anchors` lazy-extracts each DP segment from the index on
        // demand, keeping the active working set in cache rather than
        // streaming a megabyte-scale region through memory upfront. This
        // avoids both the per-mapping malloc/free and the redundant memset
        // that `vec![0u8; N]` would do — the two biggest costs on
        // chromosome-scale chains where region sizes hit megabytes.
        //
        // The rare qstrand+reverse path needs a full-chromosome rev-comp,
        // which doesn't fit the reusable-buffer pattern; eager-fill there
        // and signal `align_anchors` to skip its lazy fills.
        let mut qstrand_owned: Vec<u8> = Vec::new();
        let rgn_start_final: usize;
        let use_qstrand_rev = is_qstrand && mapping.is_reverse;
        if use_qstrand_rev {
            let mut full = vec![0u8; tlen];
            mi.extract_nt4_into(rid, 0, tlen, &mut full);
            qstrand_owned = rev_comp_nt4(&full);
            rgn_start_final = 0; // full chromosome
        } else {
            let size = rgn_end - rgn_start;
            if ctx.target_buf.len() < size {
                ctx.target_buf.resize(size, 0);
            }
            // Note: NO `extract_nt4_into` here. `align_anchors` fills tseq
            // lazily per DP segment + once for the alignment range before
            // CIGAR finalization.
            rgn_start_final = rgn_start;
        };

        // Use the caller-provided nt4-encoded query (forward or reverse-
        // complement). Previously this re-encoded `qseq` on every chain;
        // for chromosome-scale qlens with many chains that was the
        // dominant cost. The caller (`align_and_format`) encodes once per
        // outer call and passes references in.
        let query_seq_for_aln: &[u8] = if mapping.is_reverse && !is_qstrand {
            qseq_rc_nt4
        } else {
            qseq_fwd_nt4
        };

        // Adjust anchor ref positions to region-relative coordinates
        let rgn_off = rgn_start_final as i32;
        for anchor in mapping.anchors.iter_mut() {
            anchor.set_ref_pos(anchor.ref_pos() - rgn_off);
        }

        // Adjust seed_bounds to region-relative. The target slice we'll pass
        // to align_anchors is either the rev-comp'd qstrand buffer or a
        // slice of `ctx.target_buf[..rgn_size]`. Either way the length is
        // `rgn_end - rgn_start` for non-qstrand and `tlen` for qstrand+rev.
        let target_len_for_bounds: i32 = if use_qstrand_rev {
            qstrand_owned.len() as i32
        } else {
            (rgn_end - rgn_start) as i32
        };
        let adj_seed_bounds = (
            (mapping.left_bound_rs1 - rgn_off).max(0),
            mapping.left_bound_qs1,
            (mapping.right_bound_re1 - rgn_off).min(target_len_for_bounds),
            mapping.right_bound_qe1,
        );

        let call_ctx = AlignAnchorContext {
            seed_bounds: adj_seed_bounds,
            rev: mapping.is_reverse,
            rid: mapping.ref_id,
            splice_flag,
            split_inv: mapping.split_inv,
            is_hpc: mi.homopolymer_compressed,
            k: mi.kmer_size,
            junc_db,
            ref_offset: rgn_start_final,
        };
        // Pick the target buffer and the lazy-extract context. For
        // qstrand+reverse the buffer is pre-filled with rev-comp'd full
        // chromosome bytes, so `lazy_extract = None` (skip per-segment
        // fills). For the common path, the buffer is uninitialized and
        // `align_anchors` fills segments on demand.
        let region_size = if use_qstrand_rev { qstrand_owned.len() } else { rgn_end - rgn_start };
        let aln_result = if use_qstrand_rev {
            align_anchors(
                &mut mapping.anchors,
                query_seq_for_aln,
                &mut qstrand_owned,
                None,
                opt,
                &call_ctx,
            )
        } else {
            align_anchors(
                &mut mapping.anchors,
                query_seq_for_aln,
                &mut ctx.target_buf[..region_size],
                Some((mi, rid, rgn_start)),
                opt,
                &call_ctx,
            )
        };

        // After align_anchors, the alignment range [rs1..final_re) of the
        // active buffer has been filled (the lazy-fill pass before
        // finalize_cigar) — safe for downstream tag generation.
        let target_region: &[u8] = if use_qstrand_rev {
            &qstrand_owned
        } else {
            &ctx.target_buf[..region_size]
        };

        // Restore anchor ref positions to absolute (for split mapping reuse)
        for anchor in mapping.anchors.iter_mut() {
            anchor.set_ref_pos(anchor.ref_pos() + rgn_off);
        }

        let ops = aln_result.cigar_ops;
        let new_qs = aln_result.query_start;
        let new_qe = aln_result.query_end;
        // Convert region-relative results back to absolute chromosome coords
        let new_rs = aln_result.ref_start + rgn_start_final;
        let new_re = aln_result.ref_end + rgn_start_final;

        // Handle split: if z-drop triggered, save right part for later alignment
        if let Some(mut split_anchors) = aln_result.split_right_anchors {
            // Restore split anchor ref positions to absolute chromosome coords
            for a in split_anchors.iter_mut() {
                a.set_ref_pos(a.ref_pos() + rgn_off);
            }
            let split_cnt = split_anchors.len() as i32;
            let orig_cnt = mapping.anchors.len() as i32;
            effective_cnt = orig_cnt - split_cnt; // r->cnt -= r2->cnt
            let split_score = ((mapping.score as f32 * (split_cnt as f32 / orig_cnt as f32)) as f64 + 0.499) as i32;
            chain_score_adj = mapping.score - split_score; // r->score -= r2->score

            // Compute split's position in the squeezed array for nearby-seed bounds
            let split_sq_start = mapping.sq_start + aln_result.split_offset_in_orig.unwrap_or(0);
            let split_sq_cnt = split_cnt as usize;
            let tlen_i32 = mi.seqs[mapping.ref_id].len as i32;
            let qlen_i32 = qlen as i32;
            let (split_rs1, split_qs1, split_re1, split_qe1) =
                compute_bounds_from_squeezed(squeezed, split_sq_start, split_sq_cnt, tlen_i32, qlen_i32, opt.chaining.min_cnt);

            let mut split_mapping = Mapping {
                ref_id: mapping.ref_id,
                query_start: 0, query_end: 0, ref_start: 0, ref_end: 0,
                score: split_score,
                initial_chain_score: mapping.initial_chain_score, // split inherits initial_chain_score
                anchor_count: split_cnt,
                anchors: split_anchors,
                is_reverse: mapping.is_reverse,
                s2_score: mapping.s2_score, // split inherits subsc
                is_secondary: mapping.is_secondary,
                hash: mapping.hash,
                pre_num_suboptimal: mapping.pre_num_suboptimal, // split inherits n_sub
                left_bound_rs1: split_rs1,
                left_bound_qs1: split_qs1,
                right_bound_re1: split_re1,
                right_bound_qe1: split_qe1,
                original_as: mapping.original_as, // split inherits from parent
                sq_start: split_sq_start,
                div: mapping.div,
                strand_retained: mapping.strand_retained,
                compact_parent: mapping.compact_parent,
                split_inv: aln_result.split_inv,
                seg_split: mapping.seg_split,
                seg_id: mapping.seg_id,
                is_alt: mapping.is_alt,
            };
            // Set coordinates from anchors
            if !split_mapping.anchors.is_empty() {
                let first = &split_mapping.anchors[0];
                let last = &split_mapping.anchors[split_mapping.anchors.len() - 1];
                let q_span = first.query_span() as usize;
                let first_r_end = first.ref_pos() as usize;
                let first_q_end = first.query_pos() as usize;
                let last_r_end = last.ref_pos() as usize;
                let last_q_end = last.query_pos() as usize;
                split_mapping.ref_start = first_r_end + 1 - q_span;
                split_mapping.ref_end = last_r_end + 1;
                if !mapping.is_reverse {
                    split_mapping.query_start = first_q_end + 1 - q_span;
                    split_mapping.query_end = last_q_end + 1;
                } else {
                    split_mapping.query_start = qlen.saturating_sub(last_q_end + 1);
                    split_mapping.query_end = qlen.saturating_sub(first_q_end + 1 - q_span);
                }
            }
            new_split = Some(split_mapping);
        }

        // Use raw dp_score from DP segments (for AS tag)
        align_score = aln_result.dp_score;
        // Build scoring matrix — use region-relative coords for sequence access
        let mat = crate::align::extend::build_scoring_matrix_full(opt.scoring.match_score, opt.scoring.mismatch_penalty, opt.scoring.transition, opt.scoring.ambig_penalty);
        let rgn_rs = aln_result.ref_start; // region-relative
        let rgn_re = aln_result.ref_end;   // region-relative
        let aln_qseq = &query_seq_for_aln[new_qs..new_qe];
        let aln_tseq = &target_region[rgn_rs..rgn_re];
        // SR uses flat q+e penalty; non-SR uses logarithmic gap penalty
        let log_gap = !opt.flags.intersects(AlignFlags::SHORT_READ | AlignFlags::SR_RNA);
        dp_max = compute_alignment_score_max(&ops, &mat, opt.scoring.gap_open, opt.scoring.gap_extend, aln_qseq, aln_tseq, log_gap);
        recalc_info = DpRecalcInfo::from_ops(&ops);

        if mapping.is_reverse && !is_qstrand {
            qs = qlen - new_qe;
            qe = qlen - new_qs;
        } else {
            qs = new_qs;
            qe = new_qe;
        }
        rs = new_rs;
        re = new_re;

        let stats = CigarStats::from_cigar(&ops, aln_qseq, aln_tseq);
        matches = stats.matches;
        nm = stats.edit_distance;
        block_len = stats.block_len;
        nn = stats.num_ambiguous;
        de = stats.divergence;
        has_n_skip = stats.has_n_skip;

        cigar_str = fmt_cigar(&ops, out.eqx);
        if out.do_cs {
            cs_str = fmt_cs(&ops, query_seq_for_aln, target_region, new_qs, rgn_rs, out.cs_long);
        }
        if out.do_md {
            md_str = fmt_md(&ops, target_region, rgn_rs);
        }
        if out.do_ds {
            ds_str = fmt_ds(&ops, query_seq_for_aln, target_region, new_qs, rgn_rs);
        }
    }

    let is_spliced = has_n_skip;

    let result = AlnResult {
        ref_id: mapping.ref_id,
        is_reverse: mapping.is_reverse,
        chain_score: chain_score_adj,  // reduced after z-drop split
        initial_chain_score: mapping.initial_chain_score,       // never modified
        anchor_count: effective_cnt as usize,   // reduced after z-drop split
        s2_score: mapping.s2_score,
        hash: mapping.hash,
        align_score,
        matches,
        block_len,
        cigar_str,
        cs_str,
        ds_str,
        md_str,
        query_start: qs, query_end: qe, ref_start: rs, ref_end: re,
        edit_distance: nm, num_ambiguous: nn, divergence: de,
        is_secondary: mapping.is_secondary,
        split: 0,
        split_depth: 0,
        dp_score: dp_max,
        dp_score_original: dp_max,
        effective_cnt,
        pre_num_suboptimal: mapping.pre_num_suboptimal,
        is_spliced,
        trans_strand: 0,
        dp_score_secondary: 0,
        secondary_chain_score: 0,
        num_suboptimal: 0,
        split_inv: false,
        inv: false,
        proper_frag: false,
        seg_split: mapping.seg_split,
        div: mapping.div,
        is_alt: false,
        is_root_chain: !mapping.is_secondary,
    };

    (result, recalc_info, new_split)
}


/// Attempt inversion alignment from z-drop split positions.
/// Returns Some(AlnResult) if an inversion alignment was produced.
fn try_align_inversion(
    opt: &MapOptions,
    mi: &Index,
    qlen: usize,
    qseq_fwd_nt4: &[u8],   // forward query, nt4-encoded
    qseq_rc_nt4: &[u8],    // reverse-complement query, nt4-encoded
    r1: &AlnResult,         // left split part (split & 1)
    r2: &AlnResult,         // right split part (split & 2)
    out: &OutputConfig,
) -> Option<AlnResult> {
    // Preconditions
    if (r1.split & 1) == 0 || (r2.split & 2) == 0 { return None; }
    // Parent gate. In ALL_CHAINS mode parent assignment is skipped, so
    // "primary" reduces to "this chain is itself a split-child".
    if opt.flags.contains(AlignFlags::ALL_CHAINS) {
        if (r1.split & 2) == 0 || (r2.split & 2) == 0 { return None; }
    } else if !r1.is_root_chain || !r2.is_root_chain {
        return None;
    }
    if r1.ref_id != r2.ref_id || r1.is_reverse != r2.is_reverse { return None; }

    let ql = if r1.is_reverse {
        if r1.query_start < r2.query_end { return None; }
        (r1.query_start - r2.query_end) as i32
    } else {
        if r2.query_start < r1.query_end { return None; }
        (r2.query_start - r1.query_end) as i32
    };
    let tl = if r2.ref_start < r1.ref_end { return None; } else { (r2.ref_start - r1.ref_end) as i32 };

    if ql < opt.chaining.min_chain_score || ql > opt.chaining.max_gap { return None; }
    if tl < opt.chaining.min_chain_score || tl > opt.chaining.max_gap { return None; }

    let mat = build_scoring_matrix_full(opt.scoring.match_score, opt.scoring.mismatch_penalty, opt.scoring.transition, opt.scoring.ambig_penalty);

    // Get target sequence
    let mut tseq: Vec<u8> = mi.get_region_nt4(r1.ref_id, r1.ref_end, r2.ref_start);

    // Get query sequence (forward or RC, nt4-encoded)
    let mut qseq: Vec<u8> = if r1.is_reverse {
        // qseq = &qseq0[0][r2->qe]  (length = ql)
        qseq_fwd_nt4[r2.query_end..r2.query_end + ql as usize].to_vec()
    } else {
        // qseq = &qseq0[1][qlen - r2->qs]  (length = ql)
        let start = qlen - r2.query_start;
        qseq_rc_nt4[start..start + ql as usize].to_vec()
    };

    // Reverse both for lightweight alignment
    qseq.reverse();
    tseq.reverse();

    // Lightweight alignment
    let mut qp = crate::align::dp::lightweight_profile_init(ql, &qseq, 5, &mat);
    let (score, mut q_off, mut t_off) = crate::align::dp::lightweight_align_i16(&mut qp, tl, &tseq, opt.scoring.gap_open, opt.scoring.gap_extend);

    // Reverse back
    qseq.reverse();
    tseq.reverse();

    if score < opt.alignment.min_dp_max { return None; }
    if q_off < 0 || t_off < 0 { return None; }

    // Adjust offsets. Lightweight guarantees in-bounds positions, so post-transform
    // q_off in [0, ql-1] and t_off in [0, tl-1].
    q_off = ql - (q_off + 1);
    t_off = tl - (t_off + 1);


    // Full alignment
    let bw = (opt.chaining.bandwidth as f64 * 1.5) as i32;
    let q_sub = &qseq[q_off as usize..];
    let t_sub = &tseq[t_off as usize..];

    let mut ez = crate::align::dp::DpResult::default();
    let mut dp_flag = crate::align::dp::EXTENSION_ONLY;
    // Add GENERIC_SC when transition scoring is active
    if opt.scoring.transition != 0 && opt.scoring.mismatch_penalty != opt.scoring.transition {
        dp_flag |= crate::align::dp::GENERIC_SCORING;
    }
    if opt.scoring.gap_open == opt.scoring.gap_open2 && opt.scoring.gap_extend == opt.scoring.gap_extend2 {
        crate::align::dp::extend_single_affine(q_sub, t_sub, 5, &mat, opt.scoring.gap_open as i8, opt.scoring.gap_extend as i8, bw, opt.alignment.zdrop, -1, dp_flag, &mut ez);
    } else {
        crate::align::dp::extend_dual_affine(q_sub, t_sub, 5, &mat, opt.scoring.gap_open as i8, opt.scoring.gap_extend as i8, opt.scoring.gap_open2 as i8, opt.scoring.gap_extend2 as i8, bw, opt.alignment.zdrop, -1, dp_flag, &mut ez);
    }
    if ez.cigar.is_empty() { return None; }

    // Normalize CIGAR (left-align indels, merge ops, strip leading I/D). Returns
    // (qshift, tshift) — bases removed from the alignment start. The alignment END
    // position is unchanged; only the START moves forward by the shift.
    let (qshift, tshift) = fix_cigar_pub(&mut ez.cigar, &qseq, &tseq, q_off, t_off);

    // Build inversion result. End coords use the original (pre-shift) offsets
    // because ez.max_score_*_pos is relative to the DP's original starting point.
    let inv_rev = !r1.is_reverse;
    let rid = r1.ref_id;

    let (inv_qs, inv_qe) = if !inv_rev {
        let qs = r2.query_end + (q_off + qshift) as usize;
        let qe = r2.query_end + q_off as usize + ez.max_score_query_pos as usize + 1;
        (qs, qe)
    } else {
        let qe = r2.query_start - (q_off + qshift) as usize;
        let qs = (r2.query_start - q_off as usize) - (ez.max_score_query_pos as usize + 1);
        (qs, qe)
    };
    let inv_rs = r1.ref_end + (t_off + tshift) as usize;
    let inv_re = r1.ref_end + t_off as usize + ez.max_score_target_pos as usize + 1;

    // CIGAR processing below uses post-shift offsets (the leading op was stripped,
    // so the remaining CIGAR aligns starting at q_off+qshift / t_off+tshift).
    q_off += qshift;
    t_off += tshift;

    // Convert CIGAR to =/X ops
    let raw_cigar = &ez.cigar;
    let ops = convert_cigar_to_eqx_pub(raw_cigar, &qseq, &tseq, q_off as usize, t_off as usize);
    let mut condensed: Vec<CigarOp> = Vec::new();
    for op in &ops {
        if let Some(last) = condensed.last_mut() && last.op == op.op {
            last.len += op.len;
            continue;
        }
        condensed.push(op.clone());
    }

    // Compute stats
    let log_gap = !opt.flags.intersects(AlignFlags::SHORT_READ | AlignFlags::SR_RNA);
    let dp_max = compute_alignment_score_max(&condensed, &mat, opt.scoring.gap_open, opt.scoring.gap_extend, &qseq[q_off as usize..], &tseq[t_off as usize..], log_gap);
    // Add back the cost of the stripped leading gap
    let stripped_gap_len = qshift + tshift; // exactly one of qshift/tshift is non-zero
    let align_score = if stripped_gap_len > 0 {
        ez.max + opt.scoring.gap_open + opt.scoring.gap_extend * stripped_gap_len
    } else {
        ez.max
    };

    let cigar_str = fmt_cigar(&condensed, out.eqx);
    // fmt_cs/md/ds now accept nt4-encoded sequences directly
    let cs_str = if out.do_cs {
        fmt_cs(&condensed, &qseq, &tseq, q_off as usize, t_off as usize, out.cs_long)
    } else {
        String::new()
    };
    let md_str = if out.do_md {
        fmt_md(&condensed, &tseq, t_off as usize)
    } else {
        String::new()
    };
    let ds_str = if out.do_ds {
        fmt_ds(&condensed, &qseq, &tseq, q_off as usize, t_off as usize)
    } else {
        String::new()
    };

    let aln_qseq = &qseq[q_off as usize..];
    let aln_tseq = &tseq[t_off as usize..];
    let stats = CigarStats::from_cigar(&condensed, aln_qseq, aln_tseq);
    let matches = stats.matches;
    let nm = stats.edit_distance;
    let block_len = stats.block_len;
    let nn = stats.num_ambiguous;
    let de = stats.divergence;

    Some(AlnResult {
        ref_id: rid,
        is_reverse: inv_rev,
        chain_score: 0,    // s1:i:0 for inversions (cm:i:0 too)
        initial_chain_score: 0,
        anchor_count: 0,
        s2_score: None,
        hash: 0,
        align_score,
        matches,
        block_len,
        cigar_str,
        cs_str,
        ds_str,
        md_str,
        query_start: inv_qs,
        query_end: inv_qe,
        ref_start: inv_rs,
        ref_end: inv_re,
        edit_distance: nm,
        num_ambiguous: nn,
        divergence: de,
        is_secondary: false,
        split: 0,
        split_depth: 0,
        dp_score: dp_max,
        dp_score_original: dp_max,
        effective_cnt: 0,
        pre_num_suboptimal: 0,
        is_spliced: false,
        trans_strand: 0,
        dp_score_secondary: 0,
        secondary_chain_score: 0,
        num_suboptimal: 0,
        split_inv: false,
        inv: true,
        proper_frag: false,
        seg_split: false,
        div: -1.0,  // inversions don't have estimated divergence
        is_alt: false,
        is_root_chain: true, // inversions only produced from root chains (checked in preconditions)
    })
}

/// Results from processing a single query through the alignment pipeline.
/// Contains everything needed for SAM/PAF output.
pub struct ProcessedQuery {
    pub results: Vec<AlnResult>,
    pub mapqs: Vec<i32>,
    pub sam_pri: Vec<bool>,
    pub parent_indices: Vec<usize>, // parent index in results array (self for primaries)
    pub rep_len: i32,
    pub stats: AlignmentStats,
}

/// Core alignment pipeline: map → align → filter → MAPQ.
/// Returns ProcessedQuery suitable for output formatting.
pub fn process_query(
    opt: &MapOptions,
    mi: &Index,
    qname: &str,
    qseq: &[u8],
    ctx: &mut AlignmentContext,
    map_ctx: &mut MapContext,
    junc_db: Option<&JunctionDb>,
    out: &OutputConfig,
) -> ProcessedQuery {
    // max_qlen check: skip mapping if query length exceeds limit
    if opt.filtering.max_qlen > 0 && qseq.len() > opt.filtering.max_qlen as usize {
        return ProcessedQuery {
            results: vec![], mapqs: vec![], sam_pri: vec![], parent_indices: vec![],
            rep_len: 0, stats: AlignmentStats::default(),
        };
    }
    let (regs, rep_len, stats, squeezed) = map_query(opt, mi, qname, qseq, map_ctx);
    let map_result = MapResult { regs, rep_len, stats, squeezed };
    process_query_core(opt, mi, qseq, ctx, map_ctx, junc_db, out, map_result)
}

/// Process pre-built registrations from seg_gen (strong pairing path).
/// Builds the squeezed array from regs' anchors and runs the alignment/MAPQ pipeline.
pub fn process_query_from_regs(
    opt: &MapOptions,
    mi: &Index,
    qseq: &[u8],
    ctx: &mut AlignmentContext,
    map_ctx: &mut MapContext,
    junc_db: Option<&JunctionDb>,
    out: &OutputConfig,
    mut regs: Vec<Mapping>,
    rep_len: usize,
) -> ProcessedQuery {
    let stats = AlignmentStats::default();

    // Build squeezed array from regs' anchors (same logic as end of map_query)
    let mut pos_order: Vec<usize> = (0..regs.len()).collect();
    pos_order.sort_by_key(|&i| regs[i].original_as);
    let mut squeezed: Vec<Minimizer> = Vec::new();
    for &pi in &pos_order {
        let start = squeezed.len();
        squeezed.extend_from_slice(&regs[pi].anchors);
        regs[pi].sq_start = start;

        // Compute bounds
        let sq_cnt = regs[pi].anchors.len();
        if sq_cnt > 0 {
            let rid = regs[pi].ref_id;
            let tlen_i32 = mi.seqs[rid].len as i32;
            let qlen_i32 = qseq.len() as i32;
            let (left_rs1, left_qs1, right_re1, right_qe1) =
                compute_bounds_from_squeezed(&squeezed, start, sq_cnt, tlen_i32, qlen_i32, opt.chaining.min_cnt);
            regs[pi].left_bound_rs1 = left_rs1;
            regs[pi].left_bound_qs1 = left_qs1;
            regs[pi].right_bound_re1 = right_re1;
            regs[pi].right_bound_qe1 = right_qe1;
        }
    }

    // process_query_from_regs is only called from the strong pairing path, never in split mode
    let map_result = MapResult { regs, rep_len, stats, squeezed };
    process_query_core(opt, mi, qseq, ctx, map_ctx, junc_db, out, map_result)
}

/// Compute per-read MAPQs from alignment results.
/// Runs AFTER pair assignment so parent assignments reflect any PE promotions.
fn compute_mapping_qualities(
    results: &[AlnResult],
    parent_indices: &[usize],
    opt: &MapOptions,
    rep_len: f32,
) -> Vec<i32> {
    let is_sr_mapq = opt.flags.intersects(AlignFlags::SHORT_READ | AlignFlags::SR_RNA);
    let is_splice_mapq = opt.flags.contains(AlignFlags::SPLICE);

    // uniq_ratio = sum_sc / (sum_sc + rep_len)
    let mut uniq_ratio = 1.0f32;
    if !results.is_empty() {
        let sum_sc: i64 = results.iter().enumerate()
            .filter(|(i, _)| parent_indices[*i] == *i)
            .map(|(_, x)| x.chain_score as i64)
            .sum();
        if sum_sc > 0 {
            uniq_ratio = sum_sc as f32 / (sum_sc as f32 + rep_len);
        }
    }

    // Count non-root spliced alignments
    let n_2nd_splice: i32 = results.iter().enumerate()
        .filter(|(i, r)| parent_indices[*i] != *i && r.is_spliced)
        .count() as i32;

    // Compute MAPQ for each root (parent==id), children get 0
    // Inversions always get mapq=0, then inv_mapq updates them
    let mut mapqs: Vec<i32> = results.iter().enumerate().map(|(idx, r)| {
        let is_root = parent_indices[idx] == idx;
        if r.inv {
            0
        } else if is_root {
            let initial_chain_score = r.initial_chain_score as f32;
            let score = r.chain_score as f32;
            let dp_max = r.dp_score as f32;
            let dp_max2 = r.dp_score_secondary as f32;
            let identity = if r.block_len > 0 { r.matches as f32 / r.block_len as f32 } else { 1.0 };
            let pen_s1 = (if r.chain_score > 100 { 1.0f32 } else { 0.01 * score }) * uniq_ratio;
            let pen_cm = if r.anchor_count > 10 { 1.0f32 } else { 0.1 * r.anchor_count as f32 };
            let pen_cm = pen_s1.min(pen_cm);
            let match_sc = opt.scoring.match_score as f32;
            let q_coef = 40.0f32;
            let subsc = (r.secondary_chain_score.max(opt.chaining.min_chain_score)) as f32;

            // cigar_str is empty when no alignment was done (non-CIGAR PAF mode).
            let has_p = !r.cigar_str.is_empty();

            let mut mapq;
            if has_p && r.dp_score_secondary > 0 && r.dp_score > 0 {
                let x = if is_sr_mapq && is_splice_mapq {
                    dp_max2 / dp_max
                } else {
                    dp_max2 * subsc / dp_max / initial_chain_score
                };
                mapq = (identity * pen_cm * q_coef * (1.0 - x * x) * (dp_max / match_sc).ln()) as i32;
                if !is_sr_mapq {
                    let mapq_alt = (6.02f32 * identity * identity * (dp_max - dp_max2) / match_sc + 0.499) as i32;
                    mapq = mapq.min(mapq_alt);
                }
                if is_splice_mapq && is_sr_mapq && r.is_spliced && n_2nd_splice == 0 {
                    mapq += 10;
                }
            } else {
                let x = subsc / initial_chain_score;
                if has_p {
                    mapq = (identity * pen_cm * q_coef * (1.0 - x) * (dp_max / match_sc).ln()) as i32;
                } else {
                    mapq = (pen_cm * q_coef * (1.0 - x) * score.ln()) as i32;
                }
            }

            let n_sub_penalty = (4.343f32 * (r.num_suboptimal as f32 + 1.0).ln() + 0.499) as i32;
            mapq -= n_sub_penalty;
            mapq = mapq.clamp(0, 60);
            if has_p && r.dp_score > r.dp_score_secondary && mapq == 0 {
                mapq = 1;
            }
            mapq
        } else {
            0
        }
    }).collect();

    // Set inversion MAPQ from flanking alignments. ALL_CHAINS mode includes
    // every chain in the aux pool; other modes exclude secondaries.
    if mapqs.len() >= 3 {
        let all_chains_mode = opt.flags.contains(AlignFlags::ALL_CHAINS);
        let mut aux: Vec<(u64, u64)> = Vec::new();
        for (i, r) in results.iter().enumerate() {
            let include = if all_chains_mode { true } else { !r.is_secondary };
            if include {
                aux.push((((r.ref_id as u64) << 32) | r.ref_start as u64, i as u64));
            }
        }
        crate::align::sort::radix_sort_128x_pair(&mut aux);
        for k in 1..aux.len().saturating_sub(1) {
            let idx = aux[k].1 as usize;
            if results[idx].inv {
                let left_mapq = mapqs[aux[k - 1].1 as usize];
                let right_mapq = mapqs[aux[k + 1].1 as usize];
                mapqs[idx] = left_mapq.min(right_mapq);
            }
        }
    }

    mapqs
}

/// Post-alignment filtering.
/// Removes results that fail min_cnt, min_chain_score, min_dp_max, or max_clip_ratio thresholds.
/// When `recalc_infos` is Some, filters both results and recalc_infos in parallel.
fn filter_alignment_results(
    results: &mut Vec<AlnResult>,
    recalc_infos: Option<&mut Vec<DpRecalcInfo>>,
    min_cnt: i32,
    min_chain_score: i32,
    min_dp_max: i32,
    max_clip_ratio: f32,
    qlen: usize,
) {
    let clip_thresh = qlen as f32 * max_clip_ratio;
    if let Some(recalc) = recalc_infos {
        // Filter both results and recalc_infos together
        let mut keep = vec![true; results.len()];
        for (i, r) in results.iter().enumerate() {
            if !r.inv && !r.seg_split && r.effective_cnt < min_cnt {
                keep[i] = false;
            }
            if (r.matches as i32) < min_chain_score {
                keep[i] = false;
            }
            if r.dp_score < min_dp_max {
                keep[i] = false;
            }
            if (r.query_start as f32) > clip_thresh
                && ((qlen.saturating_sub(r.query_end)) as f32) > clip_thresh
            {
                keep[i] = false;
            }
        }
        let mut new_results = Vec::with_capacity(results.len());
        let mut new_recalc = Vec::with_capacity(recalc.len());
        let old_results = std::mem::take(results);
        let old_recalc = std::mem::take(recalc);
        for (i, (r, rc)) in old_results.into_iter().zip(old_recalc.into_iter()).enumerate() {
            if keep[i] {
                new_results.push(r);
                new_recalc.push(rc);
            }
        }
        *results = new_results;
        *recalc = new_recalc;
    } else {
        // Filter results only (retain path)
        results.retain(|r| {
            let flt = (!r.inv && !r.seg_split && r.effective_cnt < min_cnt)
                || (r.matches as i32) < min_chain_score
                || r.dp_score < min_dp_max
                || ((r.query_start as f32) > clip_thresh
                    && ((qlen.saturating_sub(r.query_end)) as f32) > clip_thresh);
            !flt
        });
    }
}

/// Post-alignment parent assignment, secondary selection, and dp_max2 tracking.
/// Sorts results, assigns parents, selects secondaries, and counts suboptimal hits.
/// Handles ALL_CHAINS bypass, CIGAR vs non-CIGAR modes.
/// Returns (filtered results, parent_indices).
fn assign_parents_and_select(
    mut results: Vec<AlnResult>,
    recalc_infos: &[DpRecalcInfo],
    opt: &MapOptions,
    mi: &Index,
    out: &OutputConfig,
    split_mode: bool,
    qlen: usize,
) -> (Vec<AlnResult>, Vec<usize>) {
    let mut parent_indices: Vec<usize> = (0..results.len()).collect();

    // ALL_CHAINS mode (ava-ont, ava-pb): only direct (depth==1) split-children
    // and inversion alignments count as primaries; originals and deeper splits
    // are secondary.
    if !results.is_empty() && opt.flags.contains(AlignFlags::ALL_CHAINS) {
        for r in results.iter_mut() {
            r.is_secondary = !(r.split_depth == 1 || r.inv);
        }
        parent_indices = results.iter().enumerate()
            .map(|(i, r)| if r.is_secondary { usize::MAX } else { i })
            .collect();
    }

    // Non-CIGAR mode: preserve pre-alignment parent structure from chain_post.
    // Parent assignment and secondary selection run during chain_post, then
    // MAPQ computation uses that parent structure. We need parent_indices to reflect
    // roots (is_sec=false) vs children (is_sec=true) for correct MAPQ and s2 output.
    if !results.is_empty() && !out.do_cigar && !opt.flags.contains(AlignFlags::ALL_CHAINS) {
        // Set parent_indices: roots (is_sec=false) point to self, secondaries point elsewhere
        // Find first root for secondaries to reference
        let first_root = results.iter().position(|r| !r.is_secondary).unwrap_or(0);
        for (i, r) in results.iter().enumerate() {
            if r.is_secondary {
                parent_indices[i] = first_root;
            }
        }
        // Preserve pre-alignment subsc (s2) and n_sub from chain_post
        // Parent assignment sets both subsc and n_sub during chain_post,
        // and MAPQ computation uses them directly (no recomputation in non-CIGAR mode)
        for r in results.iter_mut() {
            r.secondary_chain_score = r.s2_score.unwrap_or(0);
            r.num_suboptimal = r.pre_num_suboptimal;
        }
    }

    if !results.is_empty() && out.do_cigar {
        // Skip update_dp_max for SR, SR_RNA, ALL_CHAINS, split_prefix; require qlen >= rank_min_len (500)
        let do_update_dp = !split_mode && !opt.flags.intersects(AlignFlags::SHORT_READ | AlignFlags::SR_RNA | AlignFlags::ALL_CHAINS) && qlen >= 500;
        if do_update_dp {
            let mut dp_max_vals: Vec<i32> = results.iter().map(|r| r.dp_score).collect();
            let qs_vals: Vec<usize> = results.iter().map(|r| r.query_start).collect();
            let qe_vals: Vec<usize> = results.iter().map(|r| r.query_end).collect();
            update_dp_max(&mut dp_max_vals, recalc_infos, &qs_vals, &qe_vals, qlen, 0.9, opt.scoring.match_score, opt.scoring.mismatch_penalty);
            for (i, r) in results.iter_mut().enumerate() {
                r.dp_score = dp_max_vals[i];
            }
        }

        if out.do_cigar {
            filter_alignment_results(&mut results, None, opt.chaining.min_cnt, opt.chaining.min_chain_score, opt.alignment.min_dp_max, opt.alignment.max_clip_ratio, qlen);
        }

        // Propagate is_alt from index sequences to results
        for r in results.iter_mut() {
            if mi.seqs[r.ref_id].is_alt {
                r.is_alt = true;
            }
        }

        if opt.flags.contains(AlignFlags::ALL_CHAINS) {
            // Parent assignment was done above. Still re-sort by (dp_max, hash)
            // descending so the inv-mapq aux ordering uses the same regs order
            // as if parent_select had run.
            let alt_drop = opt.filtering.alt_drop;
            let mut aux: Vec<(u64, u64)> = results.iter().enumerate().map(|(i, r)| {
                let score = if r.is_alt { scale_alt_score(r.dp_score, alt_drop) } else { r.dp_score };
                let key = ((score as u64) << 32) | (r.hash as u64);
                (key, i as u64)
            }).collect();
            radix_sort_128x_pair(&mut aux);
            let mut opt_results: Vec<Option<AlnResult>> = results.into_iter().map(Some).collect();
            results = aux.iter().rev().map(|&(_, i)| opt_results[i as usize].take().unwrap()).collect();
            // Recompute parent_indices to track new positions of primaries.
            parent_indices = results.iter().enumerate()
                .map(|(i, r)| if r.is_secondary { usize::MAX } else { i })
                .collect();
        } else {

        // Sort by (dp_max, hash) descending with unstable but deterministic paired radix sort
        {
            let alt_drop = opt.filtering.alt_drop;
            let mut aux: Vec<(u64, u64)> = results.iter().enumerate().map(|(i, r)| {
                let score = if r.is_alt { scale_alt_score(r.dp_score, alt_drop) } else { r.dp_score };
                let key = ((score as u64) << 32) | (r.hash as u64);
                (key, i as u64)
            }).collect();
            radix_sort_128x_pair(&mut aux);
            let mut opt_results: Vec<Option<AlnResult>> = results.into_iter().map(Some).collect();
            results = aux.iter().rev().map(|&(_, i)| opt_results[i as usize].take().unwrap()).collect();
        }

        let filter_items: Vec<FilterableItem> = results
            .iter()
            .map(|r| FilterableItem {
                query_start: r.query_start,
                query_end: r.query_end,
                score: r.chain_score,
                is_reverse: r.is_reverse,
                is_alt: r.is_alt,
            })
            .collect();

        let filter_params = FilterParams::new(opt, mi);
        let mut parent_state = ParentState::new(filter_items.len(), filter_params.mask_level, filter_params.mask_len, filter_params.hard_mask_level);
        parent_state.init_from_items(&filter_items);
        parent_state.assign_parents(&filter_items);

        let sub_diff = opt.scoring.match_score * 2 + opt.scoring.mismatch_penalty;
        let mut dp_max2 = vec![0i32; results.len()];
        let mut subsc_vec: Vec<i32> = results.iter()
            .map(|r| r.s2_score.unwrap_or(0))
            .collect();
        let mut n_sub_post = vec![0i32; results.len()];
        if !results.is_empty() {
            n_sub_post[0] = results[0].pre_num_suboptimal;
        }
        let alt_drop = opt.filtering.alt_drop;
        for i in 0..results.len() {
            let pi = parent_state.parent[i];
            if pi != i {
                // ALT penalty for subsc (chain score comparison)
                let sci = if !results[pi].is_alt && results[i].is_alt {
                    scale_alt_score(results[i].chain_score, alt_drop)
                } else {
                    results[i].chain_score
                };
                if sci > subsc_vec[pi] {
                    subsc_vec[pi] = sci;
                }
                let mut cnt_sub = false;
                if results[i].anchor_count >= results[pi].anchor_count {
                    cnt_sub = true;
                }
                let (si, ei) = (results[i].query_start, results[i].query_end);
                let (sj, ej) = (results[pi].query_start, results[pi].query_end);
                let ol = {
                    let start = si.max(sj);
                    let end = ei.min(ej);
                    end.saturating_sub(start)
                };
                let min_len = (ei - si).min(ej - sj);
                let not_identical = results[i].ref_id != results[pi].ref_id
                    || results[i].ref_start != results[pi].ref_start
                    || results[i].ref_end != results[pi].ref_end
                    || ol != min_len;
                if not_identical {
                    // ALT penalty for dp_max2 comparison
                    let dp_sci = if !results[pi].is_alt && results[i].is_alt {
                        scale_alt_score(results[i].dp_score, alt_drop)
                    } else {
                        results[i].dp_score
                    };
                    if dp_sci > dp_max2[pi] {
                        dp_max2[pi] = dp_sci;
                    }
                    if results[pi].dp_score - results[i].dp_score <= sub_diff {
                        cnt_sub = true;
                    }
                }
                if cnt_sub {
                    n_sub_post[pi] += 1;
                }
            }
        }

        for i in 0..results.len() {
            results[i].dp_score_secondary = dp_max2[i];
            results[i].secondary_chain_score = subsc_vec[i];
            results[i].num_suboptimal = n_sub_post[i];
        }

        // Select secondaries
        let n = results.len();
        let score_at: Vec<(i32, bool)> = results.iter().map(|r| (r.chain_score, r.is_reverse)).collect();
        let mut keep = vec![false; n];
        let mut is_sec = vec![false; n];
        let mut k = 0usize;
        let mut n_second = 0i32;

        // Two-pass: mark `keep[i]` using ORIGINAL parent scores. Compaction in the
        // second pass (via filtered_results below) so parent lookups never read a
        // slot that was overwritten by earlier iterations.
        for i in 0..n {
            let p = parent_state.parent[i];
            if p == i || results[i].inv {
                k += 1;
                keep[i] = true;
                if results[i].inv && p != i {
                    is_sec[i] = true;
                }
            } else {
                let (p_score, p_rev) = score_at[p];
                let filter_result = check_secondary_filter(
                    results[i].chain_score,
                    results[i].is_reverse,
                    p_score,
                    p_rev,
                    &filter_params,
                    false,
                );

                if filter_result.passes && n_second < opt.filtering.best_n {
                    let identical = results[i].query_start == results[p].query_start && results[i].query_end == results[p].query_end
                        && results[i].ref_id == results[p].ref_id && results[i].ref_start == results[p].ref_start && results[i].ref_end == results[p].ref_end;
                    if !identical {
                        k += 1;
                        n_second += 1;
                        keep[i] = true;
                        is_sec[i] = true;
                    }
                }
            }
        }

        // Build old-to-new index mapping for parent tracking
        let mut old_to_new: Vec<usize> = vec![0; n];
        {
            let mut new_idx = 0usize;
            for i in 0..n {
                if keep[i] {
                    old_to_new[i] = new_idx;
                    new_idx += 1;
                }
            }
        }
        parent_indices = Vec::with_capacity(k);
        for i in 0..n {
            if keep[i] {
                let old_parent = parent_state.parent[i];
                if keep[old_parent] {
                    parent_indices.push(old_to_new[old_parent]);
                } else {
                    parent_indices.push(old_to_new[i]); // self
                }
            }
        }

        let mut filtered_results = Vec::with_capacity(k);
        for (i, mut res) in results.into_iter().enumerate() {
            if keep[i] {
                res.is_secondary = is_sec[i];
                filtered_results.push(res);
            }
        }
        results = filtered_results;
        } // end else (non-ALL_CHAINS path)
    }

    (results, parent_indices)
}

/// Shared core of alignment pipeline: sort → align → filter → MAPQ.
fn process_query_core(
    opt: &MapOptions,
    mi: &Index,
    qseq: &[u8],
    ctx: &mut AlignmentContext,
    map_ctx: &mut MapContext,
    junc_db: Option<&JunctionDb>,
    out: &OutputConfig,
    map_result: MapResult,
) -> ProcessedQuery {
    let mut regs = map_result.regs;
    let rep_len = map_result.rep_len;
    let mut stats = map_result.stats;
    let squeezed = map_result.squeezed;
    let split_mode = out.split_mode;
    // Mark ALT contigs on chains before sorting
    let n_alt = mi.seqs.iter().filter(|s| s.is_alt).count();
    if n_alt > 0 {
        for r in regs.iter_mut() {
            if mi.seqs[r.ref_id].is_alt { r.is_alt = true; }
        }
    }

    // Sort by (score, hash) descending
    // When ALT contigs present, sort by alt-penalized scores
    // Regs arrive already sorted (map_query / per-segment), so this must be a
    // stable no-op: re-running the radix sort would flip ties again.
    if !regs.is_empty() {
        let alt_drop = opt.filtering.alt_drop;
        regs.sort_by_cached_key(|r| {
            let sc = if n_alt > 0 && r.is_alt { scale_alt_score(r.score, alt_drop) } else { r.score };
            std::cmp::Reverse(((sc as u64) << 32) | r.hash as u64)
        });
    }

    let qlen = qseq.len();

    let mut results: Vec<AlnResult> = Vec::with_capacity(regs.len());
    let mut recalc_infos: Vec<DpRecalcInfo> = Vec::with_capacity(regs.len());

    // 1. Perform Extension and Calculation for all candidates.
    // Process splits inline to maintain adjacency.
    // Each reg is processed, its split is inserted right after it, then the loop
    // naturally processes the split next. After each right-split, inversion detection
    // checks the adjacent pair (left part at i-1, right part at i).
    let t_aln_start = Instant::now();
    let is_splice = opt.flags.contains(AlignFlags::SPLICE);
    let is_dual_splice = is_splice && opt.flags.contains(AlignFlags::SPLICE_FOR) && opt.flags.contains(AlignFlags::SPLICE_REV);

    // Build work queue: original regs first, splits get inserted at front.
    // The u8 is split-depth: 0 = original chain, 1 = direct child of an original,
    // 2+ = deeper-nested split-of-a-split. Used downstream to distinguish
    // primary split-children from secondary deep splits.
    let mut work_queue: std::collections::VecDeque<(Mapping, u8)> = std::collections::VecDeque::new();
    for r in regs.into_iter() {
        work_queue.push_back((r, 0));
    }

    // Encode the query once per outer call (forward + reverse-complement)
    // and pass references into `align_single_mapping`. Previously each
    // chain re-encoded the query inside `align_single_mapping` — catastrophic
    // at chromosome-scale qlens (a 248 Mb chr1 query × 679k chains ≈ 170 TB
    // of encoding work).
    let qseq_fwd_nt4: Vec<u8> = qseq.iter().map(|&b| encode_nt4(b)).collect();
    let qseq_rc_nt4: Vec<u8> = encode_nt4_rc(qseq);

    while let Some((mut r, parent_depth)) = work_queue.pop_front() {
        let is_split_part = parent_depth > 0;
        let (mut result, recalc_info, new_split) = if is_dual_splice {
            let base_flags = opt.flags & !(AlignFlags::SPLICE_FOR | AlignFlags::SPLICE_REV);
            let mut r_for = r.clone();
            let (result_for, recalc_for, split_for) = align_single_mapping(
                &mut r_for, opt, mi, qseq, &qseq_fwd_nt4, &qseq_rc_nt4, qlen, ctx, map_ctx, out, &squeezed, base_flags | AlignFlags::SPLICE_FOR, junc_db,
            );

            let is_sr_rna = opt.flags.contains(AlignFlags::SR_RNA);
            let sr_shortcut = is_sr_rna
                && (r.query_end - r.query_start) == (r.ref_end - r.ref_start)
                && (result_for.query_end - result_for.query_start) == (result_for.ref_end - result_for.ref_start)
                && result_for.query_start == 0 && result_for.query_end == qlen;
            if sr_shortcut {
                let mut res = result_for;
                res.trans_strand = 0;
                r = r_for;
                (res, recalc_for, split_for)
            } else {
                let mut r_rev = r.clone();
                let (result_rev, recalc_rev, split_rev) = align_single_mapping(
                    &mut r_rev, opt, mi, qseq, &qseq_fwd_nt4, &qseq_rc_nt4, qlen, ctx, map_ctx, out, &squeezed, base_flags | AlignFlags::SPLICE_REV, junc_db,
                );

                let (mut chosen_result, chosen_recalc, chosen_split, trans_strand) =
                    if result_for.align_score > result_rev.align_score {
                        (result_for, recalc_for, split_for, 1u8)
                    } else if result_for.align_score < result_rev.align_score {
                        (result_rev, recalc_rev, split_rev, 2u8)
                    } else {
                        let which = (qlen as i32 + result_for.align_score) & 1;
                        if which == 0 {
                            (result_for, recalc_for, split_for, 3u8)
                        } else {
                            (result_rev, recalc_rev, split_rev, 3u8)
                        }
                    };

                chosen_result.trans_strand = trans_strand;

                if chosen_result.is_spliced {
                    let bonus = opt.scoring.match_score + opt.scoring.mismatch_penalty;
                    if trans_strand == 1 || trans_strand == 2 {
                        chosen_result.dp_score += bonus + (bonus >> 1);
                    } else if trans_strand == 3 {
                        chosen_result.dp_score -= bonus;
                    }
                }

                r = if trans_strand == 2 || (trans_strand == 3 && (qlen as i32 + chosen_result.align_score) & 1 != 0) {
                    r_rev
                } else {
                    r_for
                };

                (chosen_result, chosen_recalc, chosen_split)
            }
        } else {
            let splice_f = opt.flags;
            let (mut res, rec, spl) = align_single_mapping(
                &mut r, opt, mi, qseq, &qseq_fwd_nt4, &qseq_rc_nt4, qlen, ctx, map_ctx, out, &squeezed, splice_f, junc_db,
            );
            if is_splice {
                res.trans_strand = if opt.flags.contains(AlignFlags::SPLICE_FOR) { 1 } else { 2 };
            }
            (res, rec, spl)
        };

        // Mark split parts; split_depth carries the chain's nesting level.
        if is_split_part {
            result.split |= 2;
            result.split_inv = r.split_inv;
        }
        result.split_depth = parent_depth;

        // If this result has a new split, mark it as left part and queue the split.
        // The new split's depth is parent_depth + 1 (one level deeper).
        if let Some(split) = new_split {
            result.split |= 1;
            let child_depth = parent_depth.saturating_add(1);
            work_queue.push_front((split, child_depth));
        }

        results.push(result);
        recalc_infos.push(recalc_info);

        // Inline inversion detection:
        // After inserting a right-split result, check if it and its predecessor
        // form a valid inversion pair. Parent check is inside try_align_inversion() itself,
        // not at the call site.
        if results.len() >= 2 && out.do_cigar && !opt.flags.contains(AlignFlags::NO_INV) {
            let idx = results.len() - 1;
            if results[idx].split_inv && let Some(inv_result) = try_align_inversion(opt, mi, qlen, &qseq_fwd_nt4, &qseq_rc_nt4, &results[idx - 1], &results[idx], out) {
                // Build recalc_info from the inversion alignment stats (mlen/blen/n_ambi come from per-base comparison in CigarStats; gap stats come from CIGAR ops)
                let mut inv_recalc = DpRecalcInfo::from_cigar_str(&inv_result.cigar_str);
                inv_recalc.match_len = inv_result.matches as i32;
                inv_recalc.block_len = inv_result.block_len as i32;
                inv_recalc.num_ambiguous = inv_result.num_ambiguous as i32;
                results.push(inv_result);
                recalc_infos.push(inv_recalc);
            }
        }
    }

    stats.t_align = t_aln_start.elapsed();

    // Post-alignment filtering
    if out.do_cigar {
        filter_alignment_results(&mut results, Some(&mut recalc_infos), opt.chaining.min_cnt, opt.chaining.min_chain_score, opt.alignment.min_dp_max, opt.alignment.max_clip_ratio, qlen);
    }

    // Parent assignment, secondary selection, dp_max ranking
    let (results, parent_indices) = assign_parents_and_select(results, &recalc_infos, opt, mi, out, split_mode, qlen);

    // Set SAM primary flag (first non-secondary result)
    let mut sam_pri = vec![false; results.len()];
    {
        let mut n_pri = 0;
        for (i, r) in results.iter().enumerate() {
            if !r.is_secondary {
                n_pri += 1;
                sam_pri[i] = n_pri == 1;
            }
        }
    }

    let mapqs = compute_mapping_qualities(&results, &parent_indices, opt, rep_len as f32);

    ProcessedQuery { results, mapqs, sam_pri, parent_indices, rep_len: rep_len as i32, stats }
}

/// Re-run post-alignment filtering and MAPQ on merged results from split index.
/// Pipeline: update_dp_max -> reset dp_max2/subsc/n_sub -> sort -> assign parents ->
/// select secondaries -> set SAM primary -> compute MAPQ.
pub fn refilter_merged_results(
    mut results: Vec<AlnResult>,
    opt: &MapOptions,
    k: usize,
    qlen: usize,
    rep_len: i32,
    do_cigar: bool,
) -> ProcessedQuery {
    let stats = AlignmentStats::default();

    if results.is_empty() {
        return ProcessedQuery { results, mapqs: vec![], sam_pri: vec![], parent_indices: vec![], rep_len, stats };
    }

    // 1. update_dp_max
    let is_sr = opt.flags.intersects(AlignFlags::SHORT_READ | AlignFlags::SR_RNA);
    if do_cigar && !is_sr && qlen >= 500 {
        // Gap stats from the CIGAR; mlen/blen/n_ambi from the stored alignment stats, since
        // an M-only CIGAR can't tell matches from mismatches.
        let recalc_infos: Vec<DpRecalcInfo> = results.iter()
            .map(|r| {
                let mut ri = DpRecalcInfo::from_cigar_str(&r.cigar_str);
                ri.match_len = r.matches as i32;
                ri.block_len = r.block_len as i32;
                ri.num_ambiguous = r.num_ambiguous as i32;
                ri
            })
            .collect();
        let mut dp_max_vals: Vec<i32> = results.iter().map(|r| r.dp_score).collect();
        let qs_vals: Vec<usize> = results.iter().map(|r| r.query_start).collect();
        let qe_vals: Vec<usize> = results.iter().map(|r| r.query_end).collect();
        update_dp_max(&mut dp_max_vals, &recalc_infos, &qs_vals, &qe_vals, qlen, 0.9, opt.scoring.match_score, opt.scoring.mismatch_penalty);
        for (i, r) in results.iter_mut().enumerate() {
            r.dp_score = dp_max_vals[i];
        }
    }

    // 2. Reset dp_max2/subsc/n_sub
    for r in results.iter_mut() {
        r.dp_score_secondary = 0;
        r.secondary_chain_score = 0;
        r.num_suboptimal = 0;
    }

    // 3. Sort by (dp_max, hash) descending
    // Note: merge does NOT re-run post-alignment filtering. The per-part
    // filtering already ran during alignment. Sort only filters cnt==0.
    // Our per-part results already survived filtering, so no cnt==0 filter needed.
    let mut parent_indices: Vec<usize> = (0..results.len()).collect();

    if !results.is_empty() {
        if opt.flags.contains(AlignFlags::ALL_CHAINS) {
            for r in results.iter_mut() {
                r.is_secondary = true;
            }
            parent_indices = vec![usize::MAX; results.len()];
        } else {
            // Sort by (dp_score, hash) descending — same hit-sort routine as
            // the earlier site. See comment there for the unstable-tie behavior.
            {
                let alt_drop = opt.filtering.alt_drop;
                let mut aux: Vec<(u64, u64)> = results.iter().enumerate().map(|(i, r)| {
                    let score = if r.is_alt { scale_alt_score(r.dp_score, alt_drop) } else { r.dp_score };
                    let key = ((score as u64) << 32) | (r.hash as u64);
                    (key, i as u64)
                }).collect();
                radix_sort_128x_pair(&mut aux);
                let mut opt_results: Vec<Option<AlnResult>> = results.into_iter().map(Some).collect();
                results = aux.iter().rev().map(|&(_, i)| opt_results[i as usize].take().unwrap()).collect();
            }

            // 5. Assign parents
            let filter_items: Vec<FilterableItem> = results.iter()
                .map(|r| FilterableItem {
                    query_start: r.query_start,
                    query_end: r.query_end,
                    score: r.chain_score,
                    is_reverse: r.is_reverse,
                    is_alt: r.is_alt,
                })
                .collect();

            let filter_params = FilterParams::new(opt, &Index::header_only(k, 0, false, vec![]));
            let mut parent_state = ParentState::new(filter_items.len(), filter_params.mask_level, filter_params.mask_len, filter_params.hard_mask_level);
            parent_state.init_from_items(&filter_items);
            parent_state.assign_parents(&filter_items);

            let sub_diff = opt.scoring.match_score * 2 + opt.scoring.mismatch_penalty;
            let mut dp_max2 = vec![0i32; results.len()];
            // Sub-scores restart at 0, so only the merged hits contribute
            let mut subsc_vec = vec![0i32; results.len()];
            let mut n_sub_post = vec![0i32; results.len()];
            // In merge, n_sub_post[0] starts at 0 (reset above), NOT pre_num_suboptimal
            let alt_drop = opt.filtering.alt_drop;
            for i in 0..results.len() {
                let pi = parent_state.parent[i];
                if pi != i {
                    // ALT penalty for subsc
                    let sci = if !results[pi].is_alt && results[i].is_alt {
                        scale_alt_score(results[i].chain_score, alt_drop)
                    } else {
                        results[i].chain_score
                    };
                    if sci > subsc_vec[pi] {
                        subsc_vec[pi] = sci;
                    }
                    let mut cnt_sub = false;
                    if results[i].anchor_count >= results[pi].anchor_count {
                        cnt_sub = true;
                    }
                    let (si, ei) = (results[i].query_start, results[i].query_end);
                    let (sj, ej) = (results[pi].query_start, results[pi].query_end);
                    let ol = {
                        let start = si.max(sj);
                        let end = ei.min(ej);
                        end.saturating_sub(start)
                    };
                    let min_len = (ei - si).min(ej - sj);
                    let not_identical = results[i].ref_id != results[pi].ref_id
                        || results[i].ref_start != results[pi].ref_start
                        || results[i].ref_end != results[pi].ref_end
                        || ol != min_len;
                    if not_identical {
                        // ALT penalty for dp_max2
                        let dp_sci = if !results[pi].is_alt && results[i].is_alt {
                            scale_alt_score(results[i].dp_score, alt_drop)
                        } else {
                            results[i].dp_score
                        };
                        if dp_sci > dp_max2[pi] {
                            dp_max2[pi] = dp_sci;
                        }
                        if results[pi].dp_score - results[i].dp_score <= sub_diff {
                            cnt_sub = true;
                        }
                    }
                    if cnt_sub {
                        n_sub_post[pi] += 1;
                    }
                }
            }

            for i in 0..results.len() {
                results[i].dp_score_secondary = dp_max2[i];
                results[i].secondary_chain_score = subsc_vec[i];
                results[i].num_suboptimal = n_sub_post[i];
            }

            // 6. Select secondaries
            let n = results.len();
            let mut keep = vec![false; n];
            let mut is_sec = vec![false; n];
            let mut k = 0usize;
            let mut n_second = 0i32;

            for i in 0..n {
                let p = parent_state.parent[i];
                if p == i || results[i].inv {
                    // Primary or inversion: always keep
                    k += 1;
                    keep[i] = true;
                    if results[i].inv && p != i {
                        is_sec[i] = true;
                    }
                } else {
                    let p_score = results[p].chain_score;
                    let p_rev = results[p].is_reverse;
                    let filter_result = check_secondary_filter(
                        results[i].chain_score,
                        results[i].is_reverse,
                        p_score,
                        p_rev,
                        &filter_params,
                        false,
                    );
                    if filter_result.passes && n_second < opt.filtering.best_n {
                        let identical = results[i].query_start == results[p].query_start && results[i].query_end == results[p].query_end
                            && results[i].ref_id == results[p].ref_id && results[i].ref_start == results[p].ref_start && results[i].ref_end == results[p].ref_end;
                        if !identical {
                            k += 1;
                            n_second += 1;
                            keep[i] = true;
                            is_sec[i] = true;
                        }
                    }
                }
            }

            // Build old-to-new index mapping
            let mut old_to_new: Vec<usize> = vec![0; n];
            {
                let mut new_idx = 0usize;
                for i in 0..n {
                    if keep[i] {
                        old_to_new[i] = new_idx;
                        new_idx += 1;
                    }
                }
            }
            parent_indices = Vec::with_capacity(k);
            for i in 0..n {
                if keep[i] {
                    let old_parent = parent_state.parent[i];
                    if keep[old_parent] {
                        parent_indices.push(old_to_new[old_parent]);
                    } else {
                        parent_indices.push(old_to_new[i]);
                    }
                }
            }

            let mut filtered_results = Vec::with_capacity(k);
            for (i, mut res) in results.into_iter().enumerate() {
                if keep[i] {
                    res.is_secondary = is_sec[i];
                    filtered_results.push(res);
                }
            }
            results = filtered_results;
        }
    }

    // 7. Set SAM primary flag
    let mut sam_pri = vec![false; results.len()];
    {
        let mut n_pri = 0;
        for (i, r) in results.iter().enumerate() {
            if !r.is_secondary {
                n_pri += 1;
                sam_pri[i] = n_pri == 1;
            }
        }
    }

    // 8. Compute MAPQ
    let mapqs = compute_mapping_qualities(&results, &parent_indices, opt, rep_len as f32);

    ProcessedQuery { results, mapqs, sam_pri, parent_indices, rep_len, stats }
}

/// Align one read: `process_query`, then the jump splice extension. The typed half of
/// `align_and_format_query`.
pub fn align_query(
    opt: &MapOptions,
    mi: &Index,
    read: &ReadInfo,
    ctx: &mut AlignmentContext,
    map_ctx: &mut MapContext,
    junc_db: Option<&JunctionDb>,
    jump_db: Option<&JumpDb>,
    out: &OutputConfig,
) -> ProcessedQuery {
    let qname = read.qname;
    let qseq = read.qseq;
    let mut pq = process_query(opt, mi, qname, qseq, ctx, map_ctx, junc_db, out);

    // Jump splice extension: after alignment, for single-segment splice mode
    if let Some(jdb) = jump_db {
        let is_splice = opt.flags.contains(AlignFlags::SPLICE);
        if is_splice {
            let qlen = qseq.len();
            for r in pq.results.iter_mut() {
                crate::align::jump::jump_split(mi, opt, out, qlen, qseq, r, jdb);
            }
        }
    }

    pq
}

pub fn align_and_format_query(
    opt: &MapOptions,
    mi: &Index,
    read: &ReadInfo,
    ctx: &mut AlignmentContext,
    map_ctx: &mut MapContext,
    junc_db: Option<&JunctionDb>,
    jump_db: Option<&JumpDb>,
    out: &OutputConfig,
) -> (String, AlignmentStats) {
    let pq = align_query(opt, mi, read, ctx, map_ctx, junc_db, jump_db, out);
    let mut output_buffer = String::new();
    format_output(&mut output_buffer, opt, mi, read, &pq, out, None);
    (output_buffer, pq.stats)
}

/// Mate info for PE SAM output.
pub struct MateInfo {
    pub ref_id: Option<usize>,  // None if mate unmapped
    pub ref_start: usize,
    pub ref_end: usize,
    pub is_reverse: bool,
}

/// Trim /1 or /2 suffix from QNAME.
fn trim_read_name_suffix(name: &str) -> &str {
    let b = name.as_bytes();
    let l = b.len();
    if l >= 3 && b[l - 1].is_ascii_digit() && b[l - 2] == b'/' {
        &name[..l - 2]
    } else {
        name
    }
}

/// Compare read names ignoring /1 /2 suffix.
pub fn qname_same(s1: &str, s2: &str) -> bool {
    let t1 = trim_read_name_suffix(s1);
    let t2 = trim_read_name_suffix(s2);
    t1 == t2
}

/// Write junction BED output for a single alignment result.
/// Outputs one line per N_SKIP (intron) in the CIGAR: chr\tstart\tend\tqname\tscore\tstrand
fn write_junction_bed(output_buffer: &mut String, mi: &Index, qname: &str, r: &AlnResult) {
    if !r.is_spliced || r.cigar_str.is_empty() { return; }
    if r.trans_strand != 1 && r.trans_strand != 2 { return; }
    // Parse CIGAR string for N_SKIP operations
    let mut t_off = r.ref_start;
    let rid = r.ref_id;
    let tname = &mi.seqs[rid].name;
    let mut first = true;
    let cigar_bytes = r.cigar_str.as_bytes();
    let mut num_start = 0;
    for (i, &b) in cigar_bytes.iter().enumerate() {
        if b.is_ascii_digit() { continue; }
        let len: usize = std::str::from_utf8(&cigar_bytes[num_start..i]).unwrap_or("0").parse().unwrap_or(0);
        num_start = i + 1;
        match b {
            b'M' | b'=' | b'X' | b'D' => { t_off += len; }
            b'N' => {
                // Intron: score donor/acceptor splice sites
                if len < 2 { t_off += len; continue; }
                let rev = (r.trans_strand == 2) ^ r.is_reverse;
                let (d0, d1, a0, a1) = if !rev {
                    // Forward: donor = start, acceptor = end
                    let d0 = mi.get_nt4(rid, t_off);
                    let d1 = mi.get_nt4(rid, t_off + 1);
                    let a0 = mi.get_nt4(rid, t_off + len - 2);
                    let a1 = mi.get_nt4(rid, t_off + len - 1);
                    (d0, d1, a0, a1)
                } else {
                    // Reverse: swap + revcomp
                    let ra0 = mi.get_nt4(rid, t_off);
                    let ra1 = mi.get_nt4(rid, t_off + 1);
                    let rd0 = mi.get_nt4(rid, t_off + len - 2);
                    let rd1 = mi.get_nt4(rid, t_off + len - 1);
                    // revcomp_splice: swap + complement
                    let d0 = if rd1 < 4 { 3 - rd1 } else { 4 };
                    let d1 = if rd0 < 4 { 3 - rd0 } else { 4 };
                    let a0 = if ra1 < 4 { 3 - ra1 } else { 4 };
                    let a1 = if ra0 < 4 { 3 - ra0 } else { 4 };
                    (d0, d1, a0, a1)
                };
                let mut score1 = 0i32;
                let mut score2 = 0i32;
                // GT=3, GC=2, AT=1 for donor
                if d0 == 2 && d1 == 3 { score1 = 3; }
                else if d0 == 2 && d1 == 1 { score1 = 2; }
                else if d0 == 0 && d1 == 3 { score1 = 1; }
                // AG=3, AC=1 for acceptor
                if a0 == 0 && a1 == 2 { score2 = 3; }
                else if a0 == 0 && a1 == 1 { score2 = 1; }
                if !first { output_buffer.push('\n'); } else { first = false; }
                use std::fmt::Write;
                write!(output_buffer, "{}\t{}\t{}\t{}\t{}\t{}", tname, t_off, t_off + len, qname, score1 + score2, if rev { '-' } else { '+' }).ok();
                t_off += len;
            }
            b'I' | b'S' | b'H' => { /* query-consuming or hard clip, no ref movement */ }
            _ => {}
        }
    }
    if !first { output_buffer.push('\n'); }
}

/// Format an unmapped record (SAM unmapped or PAF no-hit) when results are empty.
fn format_unmapped_record(
    output_buffer: &mut String,
    opt: &MapOptions,
    mi: &Index,
    out: &OutputConfig,
    read: &ReadInfo,
    rep_len: i32,
    mate_info: Option<&MateInfo>,
) {
    let qname = read.qname;
    let qseq = read.qseq;
    let qlen = qseq.len();
    let n_seg = read.n_seg;
    let seg_idx = read.seg_idx;
    // Derive display names from read info (same logic as format_output)
    let out_qname: &str = if n_seg > 1 { trim_read_name_suffix(qname) } else { qname };
    let paf_qname_buf: String = if n_seg >= 2 && opt.flags.contains(AlignFlags::FRAG_MODE) {
        format!("{}/{}", qname, seg_idx + 1)
    } else {
        String::new()
    };
    let paf_qname: &str = if !paf_qname_buf.is_empty() { &paf_qname_buf } else { qname };
    if out.output_sam && !opt.flags.contains(AlignFlags::SAM_HIT_ONLY) {
        let mut rec = [unmapped_sam_record(opt, read, out_qname, rep_len)];
        if n_seg > 1 { set_mate_fields(&mut rec, mate_info); }
        write_sam_record(output_buffer, &rec[0], mi, opt);
    } else if !out.output_sam && opt.flags.contains(AlignFlags::PAF_NO_HIT) {
        writeln!(output_buffer, "{}\t{}\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0", paf_qname, qlen).ok();
    }
}

/// Map a CIGAR op letter to its BAM op code.
#[inline]
fn bam_op_code(op: u8) -> u32 {
    match op {
        b'M' => 0, b'I' => 1, b'D' => 2, b'N' => 3,
        b'S' => 4, b'H' => 5, b'P' => 6, b'=' => 7, b'X' => 8,
        _ => 0,
    }
}

/// How a record's clips and SEQ/QUAL are written, following minimap2's `-Y` (`SOFTCLIP`) and
/// `--secondary-seq` (`SECONDARY_SEQ`) rules. The clip character and the SEQ/QUAL choice are
/// always made together, so a hard-clipped CIGAR is never paired with the full read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeqStyle {
    /// SEQ/QUAL are the whole read; clips are soft (`S`). Primary records, and supplementary
    /// ones when `SOFTCLIP` is set.
    FullRead,
    /// SEQ/QUAL are `*`; clips are soft (`S`). Secondary records without `SECONDARY_SEQ`.
    NoSeq,
    /// SEQ/QUAL are only the aligned span; clips are hard (`H`). Supplementary records without
    /// `SOFTCLIP`, and secondary records with `SECONDARY_SEQ`.
    AlignedOnly,
}

impl SeqStyle {
    pub fn clip_char(self) -> char {
        if self == Self::AlignedOnly { 'H' } else { 'S' }
    }

    pub fn seq_range(self, qlen: usize, query_start: usize, query_end: usize) -> Option<std::ops::Range<usize>> {
        match self {
            Self::FullRead => Some(0..qlen),
            Self::AlignedOnly => Some(query_start..query_end),
            Self::NoSeq => None,
        }
    }
}

/// `is_sam_primary` is the `sam_pri` entry for this record (the first non-secondary mapping of a
/// read); a non-secondary record that is not SAM-primary is supplementary.
pub(crate) fn seq_style(is_secondary: bool, is_sam_primary: bool, opt: &MapOptions) -> SeqStyle {
    let soft_clip = opt.flags.contains(AlignFlags::SOFTCLIP);
    let secondary_seq = opt.flags.contains(AlignFlags::SECONDARY_SEQ);
    // -Y prints the full read for secondaries too
    if (!is_secondary && is_sam_primary) || soft_clip {
        SeqStyle::FullRead
    } else if is_secondary && !secondary_seq {
        SeqStyle::NoSeq
    } else {
        SeqStyle::AlignedOnly
    }
}

/// Number of unaligned query bases before (`head`) and after (`tail`) the aligned block, in
/// CIGAR (reference-forward) order: the lengths of the leading and trailing clip operations.
pub(crate) fn clip_lengths(r: &AlnResult, qlen: usize) -> (usize, usize) {
    if r.is_reverse {
        (qlen.saturating_sub(r.query_end), r.query_start)
    } else {
        (r.query_start, qlen.saturating_sub(r.query_end))
    }
}

/// Build the `SA:Z:...` tag value for the non-secondary result at `results[idx]`, listing every
/// other non-secondary result that has a computed CIGAR. Returns `None` if there are no such
/// siblings (including when `results[idx]` is itself secondary, or out of range).
///
/// Each sibling's CIGAR here is a lossy single-block approximation derived only from its
/// `query_start`/`query_end`/`ref_start`/`ref_end` span -- matched length capped at
/// `min(qspan, rspan)`, plus at most one trailing `I` (qspan > rspan) or `D` (qspan < rspan) to
/// reconcile the difference -- not a copy of that sibling's own printed CIGAR. This matches
/// minimap2's own SA-tag formatting exactly; it deliberately discards interior indel structure.
pub(crate) fn build_sa_tag(idx: usize, results: &[AlnResult], mapqs: &[i32], mi: &Index, qlen: usize) -> Option<String> {
    let r = results.get(idx)?;
    if r.is_secondary || results.len() <= 1 {
        return None;
    }
    let mut sa = String::new();
    for (j, rj) in results.iter().enumerate() {
        if j == idx || rj.is_secondary || rj.cigar_str.is_empty() { continue; }
        let qspan = rj.query_end - rj.query_start;
        let rspan = rj.ref_end - rj.ref_start;
        let clip5 = if rj.is_reverse { qlen - rj.query_end } else { rj.query_start };
        let clip3 = if rj.is_reverse { rj.query_start } else { qlen - rj.query_end };
        write_sa_entry(&mut sa, &mi.seqs[rj.ref_id].name, rj.ref_start, rj.is_reverse, clip5, qspan, rspan, clip3, mapqs[j], rj.edit_distance);
    }
    if sa.is_empty() { None } else { Some(sa) }
}

/// One SAM record as typed values: everything `write_sam_record` prints on one line.
///
/// `sam_records` and `pair_sam_records` build the records of a read or a read pair in the order
/// rammap prints them; a record can be changed before it is printed. Text fields borrow from the
/// read and the alignment results where they can (`'a`).
#[derive(Debug, Clone)]
pub struct SamRecord<'a> {
    pub qname: &'a str,
    pub flag: u16,
    /// RNAME as an index into the reference sequences; `None` prints `*` (an unplaced record).
    pub ref_id: Option<usize>,
    /// 0-based leftmost reference position. POS prints `pos + 1`, or 0 when `ref_id` is `None`.
    pub pos: usize,
    pub mapq: i32,
    /// CIGAR operations, clips included. Empty prints `*` on an unmapped record (flag 0x4).
    pub cigar: Vec<CigarOp>,
    /// RNEXT: `None` prints `*`, the record's own `ref_id` prints `=`.
    pub next_ref_id: Option<usize>,
    /// 0-based mate position. PNEXT prints `next_pos + 1`, or 0 when `next_ref_id` is `None`.
    pub next_pos: usize,
    pub tlen: i64,
    /// SEQ, in the record's orientation; `None` prints `*`.
    pub seq: Option<Cow<'a, [u8]>>,
    /// QUAL, in the record's orientation; `None` prints `*`.
    pub qual: Option<Cow<'a, str>>,
    pub tags: SamTags<'a>,
    /// Further complete optional fields (such as `XX:i:1`), printed in order after `tags`.
    pub extra_tags: Vec<String>,
    /// Printed verbatim after the tags: the read's FASTQ comment (`-y`).
    pub comment: Option<&'a str>,
}

/// The optional fields of a `SamRecord`, in the order they are printed. `None` is not printed.
/// An unmapped record carries only `rl`.
#[derive(Debug, Clone, Default)]
pub struct SamTags<'a> {
    /// `NM:i`, edit distance.
    pub nm: Option<u32>,
    /// `ms:i`, DP score of the max-scoring segment.
    pub ms: Option<i32>,
    /// `AS:i`, alignment score.
    pub score: Option<i32>,
    /// `nn:i`, ambiguous bases in the alignment.
    pub nn: Option<usize>,
    /// `ts:A`, transcript strand (`+` or `-`).
    pub ts: Option<char>,
    /// `tp:A`, type: `P` primary, `S` secondary, `I`/`i` inversion.
    pub tp: Option<char>,
    /// `cm:i`, minimizers on the chain.
    pub cm: Option<usize>,
    /// `s1:i`, chaining score.
    pub s1: Option<i32>,
    /// `s2:i`, best secondary chaining score (not on secondary records).
    pub s2: Option<i32>,
    /// `de:f`, gap-compressed divergence; printed `0` or with four decimals.
    pub de: Option<f64>,
    /// `zd:i`, z-drop split part.
    pub zd: Option<u8>,
    /// `SA:Z`, the read's other non-secondary records (`sa_tag`).
    pub sa: Option<String>,
    /// `RG:Z`, read group.
    pub rg: Option<&'a str>,
    /// At most one of `MD:Z`, `ds:Z`, `cs:Z`: (tag name, value).
    pub diff: Option<(&'static str, Cow<'a, str>)>,
    /// `rl:i`, length of repetitive seeds in the read.
    pub rl: Option<i32>,
}

/// Append the CIGAR string `s` (as in `AlnResult::cigar_str`) to `out` as operations.
fn push_cigar_ops(out: &mut Vec<CigarOp>, s: &str) {
    let mut len = 0u32;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            len = len * 10 + (b - b'0') as u32;
        } else {
            out.push(CigarOp { op: b as char, len });
            len = 0;
        }
    }
}

fn is_clip(op: &CigarOp) -> bool { op.op == 'S' || op.op == 'H' }

/// Reference bases covered by `cigar` (M, D, N, =, X).
pub fn cigar_ref_len(cigar: &[CigarOp]) -> usize {
    cigar.iter().filter(|o| matches!(o.op, 'M' | 'D' | 'N' | '=' | 'X')).map(|o| o.len as usize).sum()
}

/// The unmapped record of a read without alignments, as `format_output` prints it (mate fields
/// unset; see `set_mate_fields`).
pub fn unmapped_sam_record<'a>(opt: &MapOptions, read: &ReadInfo<'a>, qname: &'a str, rep_len: i32) -> SamRecord<'a> {
    let mut flag: u16 = 0x4;
    if read.n_seg > 1 {
        flag |= 0x1;
        if read.seg_idx == 0 { flag |= 0x40; } else if read.seg_idx == read.n_seg - 1 { flag |= 0x80; }
    }
    let qual = if opt.flags.contains(AlignFlags::NO_QUAL) { None } else { read.qual.map(Cow::Borrowed) };
    SamRecord {
        qname, flag, ref_id: None, pos: 0, mapq: 0, cigar: Vec::new(), next_ref_id: None, next_pos: 0, tlen: 0,
        seq: Some(Cow::Borrowed(read.qseq)), qual,
        tags: SamTags { rl: Some(rep_len), ..SamTags::default() }, extra_tags: Vec::new(),
        comment: read.comment,
    }
}

/// The record of `pq.results[i]` (mate fields and `SA` unset; see `set_mate_fields`, `set_sa_tags`).
fn mapped_sam_record<'a>(
    opt: &MapOptions,
    out: &'a OutputConfig,
    read: &ReadInfo<'a>,
    qname: &'a str,
    pq: &'a ProcessedQuery,
    i: usize,
) -> SamRecord<'a> {
    let r = &pq.results[i];
    let sam_pri_i = pq.sam_pri[i];
    let (n_seg, seg_idx, qseq) = (read.n_seg, read.seg_idx, read.qseq);
    let qlen = qseq.len();

    let mut flag: u16 = if r.is_reverse { 0x10 } else { 0 };
    if r.is_secondary {
        flag |= 0x100; // secondary
    } else if !sam_pri_i {
        flag |= 0x800; // supplementary
    }
    if n_seg > 1 {
        flag |= 0x1; // paired
        if r.proper_frag { flag |= 0x2; } // proper pair
        if seg_idx == 0 { flag |= 0x40; } // first in pair
        else if seg_idx == n_seg - 1 { flag |= 0x80; } // last in pair
    }

    let (clip_head, clip_tail) = clip_lengths(r, qlen);
    let style = seq_style(r.is_secondary, sam_pri_i, opt);
    let clip_char = style.clip_char();
    let mut cigar = Vec::new();
    if clip_head > 0 { cigar.push(CigarOp { op: clip_char, len: clip_head as u32 }); }
    push_cigar_ops(&mut cigar, &r.cigar_str);
    if clip_tail > 0 { cigar.push(CigarOp { op: clip_char, len: clip_tail as u32 }); }

    // SEQ/QUAL: the whole read, the aligned span or none, reverse-complemented on the reverse strand
    let (seq, qual) = match style.seq_range(qlen, r.query_start, r.query_end) {
        None => (None, None),
        Some(range) => {
            let s = &qseq[range.clone()];
            let seq = if r.is_reverse { Cow::Owned(rev_comp(s)) } else { Cow::Borrowed(s) };
            let qual = if opt.flags.contains(AlignFlags::NO_QUAL) { None } else {
                read.qual.map(|qs| {
                    let q = if style == SeqStyle::FullRead { qs } else { &qs[range] };
                    if r.is_reverse { Cow::Owned(q.chars().rev().collect::<String>()) } else { Cow::Borrowed(q) }
                })
            };
            (Some(seq), qual)
        }
    };

    let tp = if r.inv {
        if !r.is_secondary { 'I' } else { 'i' }
    } else if !r.is_secondary { 'P' } else { 'S' };
    // MD takes priority over CS/DS
    let diff = if out.do_md { Some(("MD", Cow::Borrowed(r.md_str.as_str()))) }
        else if out.do_ds { Some(("ds", Cow::Borrowed(r.ds_str.as_str()))) }
        else if out.do_cs { Some(("cs", Cow::Borrowed(r.cs_str.as_str()))) }
        else { None };
    let tags = SamTags {
        nm: Some(r.edit_distance),
        ms: Some(r.dp_score_original),
        score: Some(r.align_score),
        nn: Some(r.num_ambiguous),
        ts: match r.trans_strand { 1 => Some('+'), 2 => Some('-'), _ => None },
        tp: Some(tp),
        cm: Some(r.anchor_count),
        s1: Some(r.chain_score),
        s2: if r.is_secondary { None } else { Some(r.secondary_chain_score) },
        de: Some(r.divergence),
        zd: if r.split > 0 { Some(r.split) } else { None },
        sa: None,
        rg: out.rg_id.as_deref(),
        diff,
        rl: Some(pq.rep_len),
    };
    SamRecord {
        qname, flag, ref_id: Some(r.ref_id), pos: r.ref_start, mapq: pq.mapqs[i], cigar,
        next_ref_id: None, next_pos: 0, tlen: 0, seq, qual, tags, extra_tags: Vec::new(), comment: read.comment,
    }
}

/// The SAM records of one read (one mate of a pair when `read.n_seg > 1`), in the order
/// `format_output` prints them: one per result, secondaries omitted under `NO_PRINT_2ND`, or the
/// unmapped record (none under `SAM_HIT_ONLY`). `SA` is set (`set_sa_tags`) and, for a mate,
/// the mate fields from `mate`, the SAM primary of the other mate (`set_mate_fields`).
// Out of line: run once per read; inlined into the aligner's callers they cost ~3% run time
// (fat LTO) by changing code generation there.
#[inline(never)]
pub fn sam_records<'a>(
    opt: &MapOptions,
    mi: &Index,
    read: &ReadInfo<'a>,
    pq: &'a ProcessedQuery,
    out: &'a OutputConfig,
    mate: Option<&MateInfo>,
) -> Vec<SamRecord<'a>> {
    // trim /1 /2 suffix of a mate
    let qname: &'a str = if read.n_seg > 1 { trim_read_name_suffix(read.qname) } else { read.qname };
    let mut recs = Vec::new();
    if pq.results.is_empty() {
        if !opt.flags.contains(AlignFlags::SAM_HIT_ONLY) {
            recs.push(unmapped_sam_record(opt, read, qname, pq.rep_len));
        }
    } else {
        let skip_sec = opt.flags.contains(AlignFlags::NO_PRINT_2ND);
        for (i, r) in pq.results.iter().enumerate() {
            if skip_sec && r.is_secondary { continue; }
            recs.push(mapped_sam_record(opt, out, read, qname, pq, i));
        }
        set_sa_tags(&mut recs, mi);
    }
    if read.n_seg > 1 { set_mate_fields(&mut recs, mate); }
    recs
}

/// The SAM records of a read pair aligned by `align_pair`, in the order `format_pair` prints them:
/// mate 1's, then mate 2's. Each mate's mate fields come from the other's records
/// (`sam_mate_info`). With `pa.paired == false` the two reads are independent single-end reads.
#[inline(never)] // as sam_records
pub fn pair_sam_records<'a>(
    opt: &MapOptions,
    mi: &Index,
    read1: &ReadInfo<'a>,
    read2: &ReadInfo<'a>,
    pa: &'a PairAlignment,
    out: &'a OutputConfig,
) -> Vec<SamRecord<'a>> {
    let (n_seg, seg_idx2) = if pa.paired { (2, 1) } else { (1, 0) };
    let r1 = ReadInfo { n_seg, seg_idx: 0, ..*read1 };
    let r2 = ReadInfo { n_seg, seg_idx: seg_idx2, ..*read2 };
    let mut recs1 = sam_records(opt, mi, &r1, &pa.pq1, out, None);
    let mut recs2 = sam_records(opt, mi, &r2, &pa.pq2, out, None);
    if pa.paired {
        let (mate1, mate2) = (sam_mate_info(&recs1), sam_mate_info(&recs2));
        set_mate_fields(&mut recs1, mate2.as_ref());
        set_mate_fields(&mut recs2, mate1.as_ref());
    }
    recs1.append(&mut recs2);
    recs1
}

/// The mate information that the records of one mate give the other: from its SAM primary record
/// (neither unmapped, secondary nor supplementary); `None` when it has none.
pub fn sam_mate_info(recs: &[SamRecord]) -> Option<MateInfo> {
    recs.iter().find(|r| r.flag & 0x904 == 0).map(|r| MateInfo {
        ref_id: r.ref_id,
        ref_start: r.pos,
        ref_end: r.pos + cigar_ref_len(&r.cigar),
        is_reverse: r.flag & 0x10 != 0,
    })
}

/// Set the mate fields of the records of one mate from `mate` (`sam_mate_info` of the other's
/// records): RNEXT, PNEXT, TLEN and flags 0x8 and 0x20, and RNAME/POS of an unmapped record, which
/// is placed at its mate. Flags 0x1, 0x2, 0x40 and 0x80 are left as they are.
pub fn set_mate_fields(recs: &mut [SamRecord], mate: Option<&MateInfo>) {
    for rec in recs {
        rec.flag &= !0x28;
        rec.tlen = 0;
        if rec.flag & 0x4 != 0 {
            // unmapped: at the mate's position when the mate is mapped
            rec.ref_id = None;
            rec.pos = 0;
            rec.next_ref_id = None;
            rec.next_pos = 0;
            match mate {
                Some(m) => {
                    if m.is_reverse { rec.flag |= 0x20; }
                    if let Some(mate_rid) = m.ref_id {
                        rec.ref_id = Some(mate_rid);
                        rec.pos = m.ref_start;
                        rec.next_ref_id = Some(mate_rid);
                        rec.next_pos = m.ref_start;
                    } else {
                        rec.flag |= 0x8;
                    }
                }
                None => rec.flag |= 0x8,
            }
            continue;
        }
        // mapped, mate unmapped: RNEXT/PNEXT are the record's own position
        rec.next_ref_id = rec.ref_id;
        rec.next_pos = rec.pos;
        match mate {
            Some(m) => {
                if m.ref_id.is_none() { rec.flag |= 0x8; } // mate unmapped
                if m.is_reverse { rec.flag |= 0x20; } // mate reverse strand
                if let Some(mate_rid) = m.ref_id {
                    if rec.ref_id == Some(mate_rid) {
                        // same reference: TLEN from the 5' ends
                        let this_pos5 = if rec.flag & 0x10 != 0 { (rec.pos + cigar_ref_len(&rec.cigar)) as i64 - 1 } else { rec.pos as i64 };
                        let next_pos5 = if m.is_reverse { m.ref_end as i64 - 1 } else { m.ref_start as i64 };
                        let tlen = next_pos5 - this_pos5;
                        rec.tlen = if tlen > 0 { tlen + 1 } else if tlen < 0 { tlen - 1 } else { 0 };
                    }
                    rec.next_ref_id = Some(mate_rid);
                    rec.next_pos = m.ref_start;
                }
            }
            None => rec.flag |= 0x8, // no mate = mate unmapped
        }
    }
}

/// Write one `SA:Z` entry: `rname,pos,strand,CIGAR,mapq,NM;` with minimap2's collapsed CIGAR
/// (`clip5`S, the matched length, one `I` or `D` for the span difference, `clip3`S).
#[allow(clippy::too_many_arguments)]
fn write_sa_entry(sa: &mut String, rname: &str, ref_start: usize, is_reverse: bool, clip5: usize, qspan: usize, rspan: usize, clip3: usize, mapq: i32, nm: u32) {
    let (l_m, l_i, l_d) = if qspan < rspan { (qspan, 0, rspan - qspan) } else { (rspan, qspan - rspan, 0) };
    let strand = if is_reverse { '-' } else { '+' };
    write!(sa, "{},{},{},", rname, ref_start + 1, strand).ok();
    if clip5 > 0 { write!(sa, "{}S", clip5).ok(); }
    if l_m > 0 { write!(sa, "{}M", l_m).ok(); }
    if l_i > 0 { write!(sa, "{}I", l_i).ok(); }
    if l_d > 0 { write!(sa, "{}D", l_d).ok(); }
    if clip3 > 0 { write!(sa, "{}S", clip3).ok(); }
    write!(sa, ",{},{};", mapq, nm).ok();
}

/// The `SA:Z` value of `recs[idx]`, as `build_sa_tag` computes it from the alignment results:
/// every other mapped, non-secondary record of `recs` (the records of one read or mate) that has
/// an aligned CIGAR. `None` for a secondary or unmapped record, or one without such siblings.
pub fn sa_tag(recs: &[SamRecord], idx: usize, mi: &Index) -> Option<String> {
    let r = recs.get(idx)?;
    if r.flag & 0x104 != 0 { return None; }
    let mut sa = String::new();
    for (j, rj) in recs.iter().enumerate() {
        if j == idx || rj.flag & 0x104 != 0 || rj.cigar.iter().all(is_clip) { continue; }
        let clip5 = rj.cigar.iter().take_while(|o| is_clip(o)).map(|o| o.len as usize).sum();
        let clip3 = rj.cigar.iter().rev().take_while(|o| is_clip(o)).map(|o| o.len as usize).sum();
        let qspan = rj.cigar.iter().filter(|o| matches!(o.op, 'M' | 'I' | '=' | 'X')).map(|o| o.len as usize).sum();
        let Some(rid) = rj.ref_id else { continue };
        write_sa_entry(&mut sa, &mi.seqs[rid].name, rj.pos, rj.flag & 0x10 != 0, clip5, qspan, cigar_ref_len(&rj.cigar), clip3, rj.mapq, rj.tags.nm.unwrap_or(0));
    }
    if sa.is_empty() { None } else { Some(sa) }
}

/// Set `SA` of each of `recs`, the records of one read or mate, with `sa_tag`.
pub fn set_sa_tags(recs: &mut [SamRecord], mi: &Index) {
    for i in 0..recs.len() {
        let sa = sa_tag(recs, i, mi);
        recs[i].tags.sa = sa;
    }
}

/// Print one SAM record as a line ending in '\n'. Under `-L` (`LONG_CIGAR`) a CIGAR of more than
/// 65535 operations goes into a `CG:B:I` tag, with `<SEQ length>S<reference length>N` in its place.
pub fn write_sam_record(output_buffer: &mut String, rec: &SamRecord, mi: &Index, opt: &MapOptions) {
    let rname = |id: Option<usize>| id.map_or("*", |i| mi.seqs[i].name.as_str());
    let pos1 = |id: Option<usize>, pos: usize| if id.is_some() { pos + 1 } else { 0 };
    // Write QNAME, FLAG, RNAME, POS, MAPQ, CIGAR
    write!(output_buffer, "{}\t{}\t{}\t{}\t{}\t", rec.qname, rec.flag, rname(rec.ref_id), pos1(rec.ref_id, rec.pos), rec.mapq).ok();
    // BAM n_cigar_op is a uint16. When -L (LONG_CIGAR) is set and the CIGAR would
    // exceed 65535 ops, move it into a CG:B:I tag and emit a placeholder <slen>S<rlen>N
    // in the CIGAR column so samtools view/convert can round-trip.
    const MAX_BAM_CIGAR_OP: usize = 65535;
    let cigar_in_tag = opt.flags.contains(AlignFlags::LONG_CIGAR) && rec.cigar.len() > MAX_BAM_CIGAR_OP;
    if cigar_in_tag {
        let slen = rec.seq.as_ref().map_or(0, |s| s.len());
        write!(output_buffer, "{}S{}N", slen, cigar_ref_len(&rec.cigar)).ok();
    } else if rec.cigar.is_empty() && rec.flag & 0x4 != 0 {
        output_buffer.push('*');
    } else {
        for op in &rec.cigar { write!(output_buffer, "{}{}", op.len, op.op).ok(); }
    }
    // Write RNEXT/PNEXT/TLEN
    let rnext = match rec.next_ref_id {
        Some(id) if rec.ref_id == Some(id) => "=",
        id => rname(id),
    };
    write!(output_buffer, "\t{}\t{}\t{}\t", rnext, pos1(rec.next_ref_id, rec.next_pos), rec.tlen).ok();
    // Write SEQ/QUAL
    match &rec.seq {
        Some(s) => output_buffer.push_str(&String::from_utf8_lossy(s)),
        None => output_buffer.push('*'),
    }
    output_buffer.push('\t');
    output_buffer.push_str(rec.qual.as_deref().unwrap_or("*"));

    let t = &rec.tags;
    if let Some(v) = t.nm { write!(output_buffer, "\tNM:i:{}", v).ok(); }
    if let Some(v) = t.ms { write!(output_buffer, "\tms:i:{}", v).ok(); }
    if let Some(v) = t.score { write!(output_buffer, "\tAS:i:{}", v).ok(); }
    if let Some(v) = t.nn { write!(output_buffer, "\tnn:i:{}", v).ok(); }
    if let Some(v) = t.ts { write!(output_buffer, "\tts:A:{}", v).ok(); }
    if let Some(v) = t.tp { write!(output_buffer, "\ttp:A:{}", v).ok(); }
    if let Some(v) = t.cm { write!(output_buffer, "\tcm:i:{}", v).ok(); }
    if let Some(v) = t.s1 { write!(output_buffer, "\ts1:i:{}", v).ok(); }
    if let Some(v) = t.s2 { write!(output_buffer, "\ts2:i:{}", v).ok(); }
    if let Some(v) = t.de {
        if v == 0.0 {
            write!(output_buffer, "\tde:f:0").ok();
        } else {
            write!(output_buffer, "\tde:f:{:.4}", v).ok();
        }
    }
    if let Some(v) = t.zd { write!(output_buffer, "\tzd:i:{}", v).ok(); }
    if let Some(v) = &t.sa { write!(output_buffer, "\tSA:Z:{}", v).ok(); }
    if let Some(v) = t.rg { write!(output_buffer, "\tRG:Z:{}", v).ok(); }
    if let Some((tag, v)) = &t.diff { write!(output_buffer, "\t{}:Z:{}", tag, v).ok(); }
    if cigar_in_tag {
        write!(output_buffer, "\tCG:B:I").ok();
        for op in &rec.cigar {
            write!(output_buffer, ",{}", (op.len << 4) | bam_op_code(op.op as u8)).ok();
        }
    }
    if let Some(v) = t.rl { write!(output_buffer, "\trl:i:{}", v).ok(); }
    for v in &rec.extra_tags { output_buffer.push('\t'); output_buffer.push_str(v); }
    if let Some(c) = rec.comment { write!(output_buffer, "\t{}", c).ok(); }
    output_buffer.push('\n');
}

/// Format a single mapped PAF record.
fn format_paf_record(
    output_buffer: &mut String,
    r: &AlnResult,
    mapq: i32,
    tp_tag: char,
    s1_val: i32,
    cm_val: usize,
    opt: &MapOptions,
    mi: &Index,
    out: &OutputConfig,
    paf_qname: &str,
    qlen: usize,
    rep_len: i32,
    comment: Option<&str>,
) {
    let tname = &mi.seqs[r.ref_id].name;
    let tlen = mi.seqs[r.ref_id].len;
    let strand_char = if r.is_reverse { '-' } else { '+' };
    // qstrand mode: flip ref coords for rev-strand
    let (paf_rs, paf_re) = if opt.flags.contains(AlignFlags::QSTRAND) && r.is_reverse {
        (tlen - r.ref_end, tlen - r.ref_start)
    } else {
        (r.ref_start, r.ref_end)
    };
    write!(output_buffer, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        paf_qname, qlen, r.query_start, r.query_end, strand_char,
        tname, tlen, paf_rs, paf_re,
        r.matches, r.block_len, mapq).ok();

    if out.do_cigar {
        write!(output_buffer, "\tNM:i:{}", r.edit_distance).ok();
        write!(output_buffer, "\tms:i:{}", r.dp_score_original).ok();
        write!(output_buffer, "\tAS:i:{}", r.align_score).ok();
        write!(output_buffer, "\tnn:i:{}", r.num_ambiguous).ok();
        if r.trans_strand == 1 {
            write!(output_buffer, "\tts:A:+").ok();
        } else if r.trans_strand == 2 {
            write!(output_buffer, "\tts:A:-").ok();
        }
    }
    write!(output_buffer, "\ttp:A:{}", tp_tag).ok();
    write!(output_buffer, "\tcm:i:{}", cm_val).ok();
    write!(output_buffer, "\ts1:i:{}", s1_val).ok();
    if !r.is_secondary {
        write!(output_buffer, "\ts2:i:{}", r.secondary_chain_score).ok();
    }
    if out.do_cigar {
        if r.divergence == 0.0 {
            write!(output_buffer, "\tde:f:0").ok();
        } else {
            write!(output_buffer, "\tde:f:{:.4}", r.divergence).ok();
        }
    } else if r.div >= 0.0 && r.div <= 1.0 {
        if r.div == 0.0 {
            write!(output_buffer, "\tdv:f:0").ok();
        } else {
            write!(output_buffer, "\tdv:f:{:.4}", r.div).ok();
        }
    }
    if r.split > 0 {
        write!(output_buffer, "\tzd:i:{}", r.split).ok();
    }

    write!(output_buffer, "\trl:i:{}", rep_len).ok();
    if opt.flags.contains(AlignFlags::OUT_CIGAR) && !r.cigar_str.is_empty() {
        write!(output_buffer, "\tcg:Z:{}", r.cigar_str).ok();
    }
    // MD takes priority over CS/DS
    if out.do_md { write!(output_buffer, "\tMD:Z:{}", r.md_str).ok(); }
    else if out.do_ds { write!(output_buffer, "\tds:Z:{}", r.ds_str).ok(); }
    else if out.do_cs { write!(output_buffer, "\tcs:Z:{}", r.cs_str).ok(); }
    if let Some(c) = comment { write!(output_buffer, "\t{}", c).ok(); }
    writeln!(output_buffer).ok();
}

/// Format SAM/PAF output for a single segment.
/// n_seg=1 for single-read, n_seg=2 for PE. seg_idx=0/1 for PE read1/read2.
/// mate_info is the SAM primary of the other segment (if n_seg > 1).
pub fn format_output(
    output_buffer: &mut String,
    opt: &MapOptions,
    mi: &Index,
    read: &ReadInfo,
    pq: &ProcessedQuery,
    out: &OutputConfig,
    mate_info: Option<&MateInfo>,
) {
    if out.output_sam && !opt.flags.contains(AlignFlags::OUT_JUNC) {
        for rec in &sam_records(opt, mi, read, pq, out, mate_info) {
            write_sam_record(output_buffer, rec, mi, opt);
        }
        return;
    }
    let qname = read.qname;
    let qseq = read.qseq;
    let comment = read.comment;
    let n_seg = read.n_seg;
    let seg_idx = read.seg_idx;
    let results = &pq.results;
    let mapqs = &pq.mapqs;
    let rep_len = pq.rep_len;
    let qlen = qseq.len();
    // PAF: keep original name + append /{seg_idx+1} for PE.
    let paf_qname_buf: String = if n_seg >= 2 && opt.flags.contains(AlignFlags::FRAG_MODE) {
        format!("{}/{}", qname, seg_idx + 1)
    } else {
        String::new()
    };
    let paf_qname: &str = if !paf_qname_buf.is_empty() { &paf_qname_buf } else { qname };

    // Output unmapped record if no results
    if results.is_empty() {
        format_unmapped_record(output_buffer, opt, mi, out, read, rep_len, mate_info);
    }
    // --write-junc mode: output junction BED instead of SAM/PAF
    if opt.flags.contains(AlignFlags::OUT_JUNC) {
        let parent_indices = &pq.parent_indices;
        for (i, r) in results.iter().enumerate() {
            // Only root alignments (parent == self) with mapq >= 10
            if parent_indices[i] != i || mapqs[i] < 10 { continue; }
            write_junction_bed(output_buffer, mi, paf_qname, r);
        }
        return;
    }

    let skip_sec = opt.flags.contains(AlignFlags::NO_PRINT_2ND);

    for (i, r) in results.iter().enumerate() {
        if skip_sec && r.is_secondary { continue; }
        let tp_tag = if r.inv {
            if !r.is_secondary { 'I' } else { 'i' }
        } else if !r.is_secondary { 'P' } else { 'S' };
        let s1_val = r.chain_score;
        let cm_val = r.anchor_count;

        format_paf_record(
            output_buffer, r, mapqs[i],
            tp_tag, s1_val, cm_val,
            opt, mi, out, paf_qname, qlen, rep_len, comment,
        );
    }
}

/// The typed results of a read pair, before formatting.
pub struct PairAlignment {
    pub pq1: ProcessedQuery,
    pub pq2: ProcessedQuery,
    /// false: the read names differ and the two reads were aligned as independent single-end reads.
    pub paired: bool,
    pub stats: AlignmentStats,
}

/// Align and format a paired-end read pair: `align_pair`, then `format_pair`.
pub fn align_and_format_pair(
    opt: &MapOptions,
    mi: &Index,
    read1: &ReadInfo,
    read2: &ReadInfo,
    ctx: &mut AlignmentContext,
    map_ctx: &mut MapContext,
    junc_db: Option<&JunctionDb>,
    jump_db: Option<&JumpDb>,
    out: &OutputConfig,
) -> (String, AlignmentStats) {
    let pa = align_pair(opt, mi, read1, read2, ctx, map_ctx, junc_db, jump_db, out);
    let mut buf = String::new();
    format_pair(&mut buf, opt, mi, read1, read2, &pa, out);
    (buf, pa.stats)
}

/// Format the SAM/PAF records of a read pair aligned by `align_pair`, mate 1 first. With
/// `pa.paired == false` the two reads are formatted as independent single-end reads.
pub fn format_pair(
    buf: &mut String,
    opt: &MapOptions,
    mi: &Index,
    read1: &ReadInfo,
    read2: &ReadInfo,
    pa: &PairAlignment,
    out: &OutputConfig,
) {
    if out.output_sam && !opt.flags.contains(AlignFlags::OUT_JUNC) {
        for rec in &pair_sam_records(opt, mi, read1, read2, pa, out) {
            write_sam_record(buf, rec, mi, opt);
        }
        return;
    }
    if !pa.paired {
        let s1 = ReadInfo { n_seg: 1, seg_idx: 0, ..*read1 };
        let s2 = ReadInfo { n_seg: 1, seg_idx: 0, ..*read2 };
        format_output(buf, opt, mi, &s1, &pa.pq1, out, None);
        format_output(buf, opt, mi, &s2, &pa.pq2, out, None);
        return;
    }
    // Build mate info from SAM primary of each segment
    let mate1 = get_mate_info(&pa.pq1);
    let mate2 = get_mate_info(&pa.pq2);

    // Format output for both segments (using original sequences, not flipped)
    let out_read1 = ReadInfo { n_seg: 2, seg_idx: 0, ..*read1 };
    let out_read2 = ReadInfo { n_seg: 2, seg_idx: 1, ..*read2 };
    format_output(buf, opt, mi, &out_read1, &pa.pq1, out, mate2.as_ref());
    format_output(buf, opt, mi, &out_read2, &pa.pq2, out, mate1.as_ref());
}

/// Align a read pair (weak pairing path by default): pre-flips read2 per pe_ori, maps each
/// read (or both jointly), runs pair assignment and post-flips the results. A "pair" whose read
/// names differ is two independent single-end reads (`paired == false`).
pub fn align_pair(
    opt: &MapOptions,
    mi: &Index,
    read1: &ReadInfo,
    read2: &ReadInfo,
    ctx: &mut AlignmentContext,
    map_ctx: &mut MapContext,
    junc_db: Option<&JunctionDb>,
    jump_db: Option<&JumpDb>,
    out: &OutputConfig,
) -> PairAlignment {
    // Jump splice extension per single segment, as minimap2 does inside mm_map_frag_core when n_segs==1
    // (weak pairing / independent segments / unpaired names), before pairing.
    let apply_jump = |pq: &mut ProcessedQuery, qseq: &[u8]| {
        if let Some(jdb) = jump_db {
            if opt.flags.contains(AlignFlags::SPLICE) {
                for r in pq.results.iter_mut() {
                    crate::align::jump::jump_split(mi, opt, out, qseq.len(), qseq, r, jdb);
                }
            }
        }
    };
    // Group consecutive reads by base name (qname).
    // If names differ, each read is an independent n_seg=1 fragment.
    if !qname_same(read1.qname, read2.qname) {
        let s1 = ReadInfo { n_seg: 1, seg_idx: 0, ..*read1 };
        let s2 = ReadInfo { n_seg: 1, seg_idx: 0, ..*read2 };
        let mut pq1 = process_query(opt, mi, s1.qname, s1.qseq, ctx, map_ctx, junc_db, out);
        let mut pq2 = process_query(opt, mi, s2.qname, s2.qseq, ctx, map_ctx, junc_db, out);
        apply_jump(&mut pq1, s1.qseq); apply_jump(&mut pq2, s2.qseq);
        let stats = pq1.stats + pq2.stats;
        return PairAlignment { pq1, pq2, paired: false, stats };
    }

    let qname1 = read1.qname;
    let qseq1 = read1.qseq;
    let qname2 = read2.qname;
    let qseq2 = read2.qseq;
    let pe_ori = opt.pairing.pe_ori;

    // pe_ori flipping: rev-comp read2 before alignment
    // For FR (pe_ori=1): read2 (j=1) is rev-comped. pe_ori&1 = 1 for j==1.
    // For read1: j==0, pe_ori>>1&1 = 0 for pe_ori=1, so read1 is NOT flipped.
    let flip_r1 = (pe_ori >> 1) & 1 != 0;
    let flip_r2 = pe_ori & 1 != 0;

    // Flip sequence for alignment; qual is only used in output (original orientation)
    let qseq1_work = if flip_r1 { rev_comp(qseq1) } else { qseq1.to_vec() };
    let qseq2_work = if flip_r2 { rev_comp(qseq2) } else { qseq2.to_vec() };

    // Weak pairing per-segment chaining is only activated when CIGAR is requested;
    // without CIGAR it decays into joint (strong) chaining.
    let is_weak = opt.flags.contains(AlignFlags::WEAK_PAIRING) && out.do_cigar;
    let is_independ = opt.flags.contains(AlignFlags::INDEPEND_SEG);

    // frag_gap: gap parameter for pair assignment (strong path uses computed max_chain_gap_ref,
    // weak path uses opt.chaining.max_gap_ref)
    let (mut pq1, mut pq2, frag_gap, multi_stats) = if is_independ {
        // Fully independent mapping: each segment treated as a standalone single-end read.
        // No joint chaining, no pair rescoring — each read keeps its own rep_len and hash seed.
        let mut pq1 = process_query(opt, mi, qname1, &qseq1_work, ctx, map_ctx, junc_db, out);
        let mut pq2 = process_query(opt, mi, qname2, &qseq2_work, ctx, map_ctx, junc_db, out);
        apply_jump(&mut pq1, &qseq1_work); apply_jump(&mut pq2, &qseq2_work);
        (pq1, pq2, opt.chaining.max_gap_ref, AlignmentStats::default())
    } else if is_weak {
        // Weak pairing: map each read independently
        // The FIRST segment's qname is used for ALL segments. This affects read_hash
        // (via compute_read_hash), which propagates to chain hashes and pair tiebreaking.
        // Use qname1 for both to match.
        let mut pq1 = process_query(opt, mi, qname1, &qseq1_work, ctx, map_ctx, junc_db, out);
        let mut pq2 = process_query(opt, mi, qname1, &qseq2_work, ctx, map_ctx, junc_db, out);
        apply_jump(&mut pq1, &qseq1_work); apply_jump(&mut pq2, &qseq2_work);
        // Quirk: the mapping wrapper processes segments sequentially. rep_len is overwritten
        // each time, so after it returns, rep_len = seg1's (R2's) rep_len. The caller then
        // copies this value to ALL segments. MAPQ is already computed with per-read rep_len,
        // so this only affects the rl:i output tag.
        pq1.rep_len = pq2.rep_len;
        (pq1, pq2, opt.chaining.max_gap_ref, AlignmentStats::default())
    } else {
        // Strong pairing: combined minimizers, chaining, seg_gen, per-segment alignment
        let seqs: Vec<&[u8]> = vec![&qseq1_work, &qseq2_work];
        let qlens = vec![qseq1_work.len(), qseq2_work.len()];

        let multi = map_query_multi(opt, mi, qname1, &seqs, &qlens, map_ctx);
        let multi_stats = multi.stats;
        let shared_rep_len = multi.rep_len;
        let frag_gap = multi.frag_gap;

        let mut per_seg = multi.per_seg;
        let (regs2, _anchors2) = if per_seg.len() > 1 { per_seg.remove(1) } else { (Vec::new(), Vec::new()) };
        let (regs1, _anchors1) = if !per_seg.is_empty() { per_seg.remove(0) } else { (Vec::new(), Vec::new()) };

        let pq1 = process_query_from_regs(opt, mi, &qseq1_work, ctx, map_ctx, junc_db, out, regs1, shared_rep_len);
        let pq2 = process_query_from_regs(opt, mi, &qseq2_work, ctx, map_ctx, junc_db, out, regs2, shared_rep_len);
        (pq1, pq2, frag_gap, multi_stats)
    };

    // Call pair assignment when PE with CIGAR enabled
    // Always call pair for n_segs==2 && pe_ori>=0 && CIGAR mode.
    // Skipped under INDEPEND_SEG (--pairing no): reads are treated as unrelated.
    if out.do_cigar && opt.pairing.pe_ori >= 0 && !is_independ {
        let qlens = [qseq1_work.len() as i32, qseq2_work.len() as i32];
        let sub_diff = opt.scoring.match_score * 2 + opt.scoring.mismatch_penalty;

        // Convert results to PeReg arrays
        let mut pe_regs: [Vec<PeReg>; 2] = [Vec::new(), Vec::new()];
        for (s, pq) in [&pq1, &pq2].iter().enumerate() {
            for (i, r) in pq.results.iter().enumerate() {
                pe_regs[s].push(PeReg {
                    dp_score: r.dp_score,
                    ref_id: r.ref_id,
                    ref_start: r.ref_start,
                    ref_end: r.ref_end,
                    is_reverse: r.is_reverse,
                    hash: r.hash,
                    mapq: pq.mapqs[i],
                    id: i,
                    parent: pq.parent_indices[i],
                    sam_pri: pq.sam_pri[i],
                    proper_frag: r.proper_frag,
                });
            }
        }

        pair_alignments(frag_gap, opt.pairing.pe_bonus, sub_diff, opt.scoring.match_score, &qlens, &mut pe_regs);

        // Write back changes from pair assignment
        for (s, pq) in [&mut pq1, &mut pq2].iter_mut().enumerate() {
            for pr in &pe_regs[s] {
                let i = pr.id;
                if i < pq.results.len() {
                    pq.results[i].proper_frag = pr.proper_frag;
                    pq.mapqs[i] = pr.mapq;
                    pq.sam_pri[i] = pr.sam_pri;
                    // Update is_sec based on pair assignment's parent reassignment
                    pq.results[i].is_secondary = pr.parent != pr.id;
                }
            }
        }
    }

    // Post-flip: reverse coordinates back for flipped reads
    if flip_r1 {
        let qlen1 = qseq1.len();
        for r in pq1.results.iter_mut() {
            let t = r.query_start;
            r.query_start = qlen1 - r.query_end;
            r.query_end = qlen1 - t;
            r.is_reverse = !r.is_reverse;
            if r.trans_strand == 1 { r.trans_strand = 2; }
            else if r.trans_strand == 2 { r.trans_strand = 1; }
        }
    }
    if flip_r2 {
        let qlen2 = qseq2.len();
        for r in pq2.results.iter_mut() {
            let t = r.query_start;
            r.query_start = qlen2 - r.query_end;
            r.query_end = qlen2 - t;
            r.is_reverse = !r.is_reverse;
            if r.trans_strand == 1 { r.trans_strand = 2; }
            else if r.trans_strand == 2 { r.trans_strand = 1; }
        }
    }

    let stats = multi_stats + pq1.stats + pq2.stats;
    PairAlignment { pq1, pq2, paired: true, stats }
}

/// Extract mate info from the SAM primary of a processed query.
pub fn get_mate_info(pq: &ProcessedQuery) -> Option<MateInfo> {
    for (i, sp) in pq.sam_pri.iter().enumerate() {
        if *sp {
            return Some(MateInfo {
                ref_id: Some(pq.results[i].ref_id),
                ref_start: pq.results[i].ref_start,
                ref_end: pq.results[i].ref_end,
                is_reverse: pq.results[i].is_reverse,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::index::Index;
    use crate::align::extend::AlignmentContext;

    #[test]
    fn test_seq_style_follows_sam_flag_and_clip_options() {
        let mut opt = MapOptions::default();
        // Defaults: no -Y, no --secondary-seq.
        assert_eq!(seq_style(false, true, &opt), SeqStyle::FullRead, "primary");
        assert_eq!(seq_style(false, false, &opt), SeqStyle::AlignedOnly, "supplementary");
        assert_eq!(seq_style(true, false, &opt), SeqStyle::NoSeq, "secondary");
        // -Y keeps the whole read on supplementary and secondary records.
        opt.flags.insert(AlignFlags::SOFTCLIP);
        assert_eq!(seq_style(false, false, &opt), SeqStyle::FullRead, "supplementary with -Y");
        assert_eq!(seq_style(true, false, &opt), SeqStyle::FullRead, "secondary with -Y");
        opt.flags.insert(AlignFlags::SECONDARY_SEQ);
        assert_eq!(seq_style(true, false, &opt), SeqStyle::FullRead, "secondary with -Y --secondary-seq");
        // --secondary-seq alone gives secondary records their aligned span, hard-clipped.
        opt.flags.remove(AlignFlags::SOFTCLIP);
        assert_eq!(seq_style(true, false, &opt), SeqStyle::AlignedOnly, "secondary with --secondary-seq");
    }

    #[test]
    fn test_align_and_format_simple() {
        let seq = "ACGTACGT";
        let idx = Index::build(vec![("ref1".to_string(), seq.as_bytes().to_vec())], 4, 3, false, 50000);

        let mut opt = MapOptions::default();
        opt.chaining.min_cnt = 1;
        opt.chaining.min_chain_score = 0;
        opt.alignment.min_dp_max = 0;
        let mut map_ctx = MapContext::new();
        let mut aln_ctx = AlignmentContext::new();

        let out_cfg = OutputConfig {
            do_cigar: true,
            do_cs: false,
            cs_long: false,
            do_md: false,
            do_ds: false,
            eqx: false,
            output_sam: true,
            rg_id: None,
            split_mode: false,
        };
        let read = ReadInfo {
            qname: "read1",
            qseq: seq.as_bytes(),
            qual: Some("ABCDEFGH"),
            comment: None,
            n_seg: 1,
            seg_idx: 0,
        };
        let (output, stats) = align_and_format_query(
            &opt,
            &idx,
            &read,
            &mut aln_ctx,
            &mut map_ctx,
            None, // junc_db
            None, // jump_db
            &out_cfg,
        );

        if !output.contains("ref1") {
            eprintln!("Stats: seeds={}, anchors={}, chains={}", stats.n_seeds, stats.n_anchors, stats.n_chains);
            eprintln!("Time: sketch={:?}, seed={:?}, chain={:?}", stats.t_sketch, stats.t_seed, stats.t_chain);
        }
        assert!(output.contains("read1"), "Output should contain qname: {}", output);
        assert!(output.contains("ref1"), "Output should contain rname: {}", output);
    }

    fn sam_test_index() -> Index {
        let seq = |n: usize| (0..n).map(|i| b"ACGT"[(i * 7 + i / 3) % 4]).collect::<Vec<u8>>();
        Index::build(vec![("chr1".to_string(), seq(1000)), ("chr2".to_string(), seq(1000))], 4, 3, false, 50000)
    }

    fn sam_test_out() -> OutputConfig {
        OutputConfig { do_cigar: true, do_cs: false, cs_long: false, do_md: false, do_ds: false, eqx: false, output_sam: true, rg_id: None, split_mode: false }
    }

    #[allow(clippy::too_many_arguments)]
    fn sam_test_aln(ref_id: usize, is_reverse: bool, qs: usize, qe: usize, rs: usize, re: usize, cigar: &str, is_secondary: bool) -> AlnResult {
        AlnResult {
            ref_id, is_reverse, chain_score: 40, initial_chain_score: 40, anchor_count: 5, s2_score: None, hash: 0,
            align_score: 12, matches: qe - qs, block_len: qe - qs, cigar_str: cigar.to_string(), cs_str: String::new(), ds_str: String::new(),
            md_str: String::new(), query_start: qs, query_end: qe, ref_start: rs, ref_end: re, edit_distance: 1, num_ambiguous: 0, divergence: 0.0125,
            is_secondary, split: 0, split_depth: 0, dp_score: 12, dp_score_original: 14, effective_cnt: 0, pre_num_suboptimal: 0,
            is_spliced: false, trans_strand: 0, dp_score_secondary: 0, secondary_chain_score: 7, num_suboptimal: 0, split_inv: false,
            inv: false, proper_frag: false, seg_split: false, div: 0.0, is_alt: false, is_root_chain: false,
        }
    }

    fn sam_test_pq(results: Vec<AlnResult>, mapqs: Vec<i32>) -> ProcessedQuery {
        let mut seen = false;
        let sam_pri = results.iter().map(|r| { let p = !r.is_secondary && !seen; seen |= p; p }).collect();
        let parent_indices = (0..results.len()).collect();
        ProcessedQuery { results, mapqs, sam_pri, parent_indices, rep_len: 3, stats: AlignmentStats::default() }
    }

    fn print_all(recs: &[SamRecord], mi: &Index, opt: &MapOptions) -> String {
        let mut s = String::new();
        for r in recs { write_sam_record(&mut s, r, mi, opt); }
        s
    }

    /// A forward primary, a reverse hard-clipped supplementary and a secondary without SEQ: the
    /// records built from the results print as expected, and SA from the records equals SA from
    /// the results.
    #[test]
    fn test_sam_records_single_end() {
        let mi = sam_test_index();
        let mut opt = MapOptions::default();
        opt.flags.remove(AlignFlags::NO_PRINT_2ND);
        let out = sam_test_out();
        let read = ReadInfo { qname: "r1", qseq: b"AACCGGTTAC", qual: Some("ABCDEFGHIJ"), comment: None, n_seg: 1, seg_idx: 0 };
        let mut sup = sam_test_aln(1, true, 6, 10, 200, 204, "4M", false);
        sup.trans_strand = 2;
        sup.split = 1;
        let pq = sam_test_pq(vec![
            sam_test_aln(0, false, 0, 6, 100, 106, "6M", false),
            sup,
            sam_test_aln(0, false, 0, 6, 500, 507, "3M1D3M", true),
        ], vec![60, 17, 0]);
        let recs = sam_records(&opt, &mi, &read, &pq, &out, None);
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[1].cigar.iter().map(|o| o.to_string()).collect::<String>(), "4M6H");
        assert_eq!(print_all(&recs, &mi, &opt), "\
r1\t0\tchr1\t101\t60\t6M4S\t*\t0\t0\tAACCGGTTAC\tABCDEFGHIJ\tNM:i:1\tms:i:14\tAS:i:12\tnn:i:0\ttp:A:P\tcm:i:5\ts1:i:40\ts2:i:7\tde:f:0.0125\tSA:Z:chr2,201,-,4M6S,17,1;\trl:i:3
r1\t2064\tchr2\t201\t17\t4M6H\t*\t0\t0\tGTAA\tJIHG\tNM:i:1\tms:i:14\tAS:i:12\tnn:i:0\tts:A:-\ttp:A:P\tcm:i:5\ts1:i:40\ts2:i:7\tde:f:0.0125\tzd:i:1\tSA:Z:chr1,101,+,6M4S,60,1;\trl:i:3
r1\t256\tchr1\t501\t0\t3M1D3M4S\t*\t0\t0\t*\t*\tNM:i:1\tms:i:14\tAS:i:12\tnn:i:0\ttp:A:S\tcm:i:5\ts1:i:40\tde:f:0.0125\trl:i:3
");
        for i in 0..3 {
            assert_eq!(sa_tag(&recs, i, &mi), build_sa_tag(i, &pq.results, &pq.mapqs, &mi, read.qseq.len()), "record {i}");
        }
        // format_output prints exactly these records
        let mut s = String::new();
        format_output(&mut s, &opt, &mi, &read, &pq, &out, None);
        assert_eq!(s, print_all(&recs, &mi, &opt));
        // secondaries are not built under NO_PRINT_2ND
        opt.flags.insert(AlignFlags::NO_PRINT_2ND);
        assert_eq!(sam_records(&opt, &mi, &read, &pq, &out, None).len(), 2);
    }

    /// An edited record: SA of the other records follows it after `set_sa_tags`.
    #[test]
    fn test_sam_records_sa_follows_edit() {
        let mi = sam_test_index();
        let opt = MapOptions::default();
        let out = sam_test_out();
        let read = ReadInfo { qname: "r1", qseq: b"AACCGGTTAC", qual: None, comment: None, n_seg: 1, seg_idx: 0 };
        let pq = sam_test_pq(vec![
            sam_test_aln(0, false, 0, 6, 100, 106, "6M", false),
            sam_test_aln(1, true, 6, 10, 200, 204, "4M", false),
        ], vec![60, 17]);
        let mut recs = sam_records(&opt, &mi, &read, &pq, &out, None);
        // move the supplementary one base right on chr2 and give it an intron
        recs[1].pos = 201;
        recs[1].cigar = vec![CigarOp { op: 'M', len: 2 }, CigarOp { op: 'N', len: 10 }, CigarOp { op: 'M', len: 2 }, CigarOp { op: 'H', len: 6 }];
        recs[1].tags.nm = Some(0);
        set_sa_tags(&mut recs, &mi);
        assert_eq!(recs[0].tags.sa.as_deref(), Some("chr2,202,-,4M10D6S,17,0;"));
        assert_eq!(recs[1].tags.sa.as_deref(), Some("chr1,101,+,6M4S,60,1;"));
    }

    /// Unmapped single-end read, with and without QUAL, and its comment.
    #[test]
    fn test_sam_records_unmapped() {
        let mi = sam_test_index();
        let mut opt = MapOptions::default();
        let out = sam_test_out();
        let read = ReadInfo { qname: "u", qseq: b"ACGT", qual: Some("IIII"), comment: Some("BC:Z:x"), n_seg: 1, seg_idx: 0 };
        let pq = sam_test_pq(Vec::new(), Vec::new());
        let recs = sam_records(&opt, &mi, &read, &pq, &out, None);
        assert_eq!(print_all(&recs, &mi, &opt), "u\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\tIIII\trl:i:3\tBC:Z:x\n");
        opt.flags.insert(AlignFlags::NO_QUAL);
        let recs = sam_records(&opt, &mi, &read, &pq, &out, None);
        assert_eq!(print_all(&recs, &mi, &opt), "u\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\t*\trl:i:3\tBC:Z:x\n");
        // further optional fields go after rammap's own and before the comment
        let mut recs = recs;
        recs[0].extra_tags = vec!["XX:i:1".to_string(), "YY:Z:a b".to_string()];
        assert_eq!(print_all(&recs, &mi, &opt), "u\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\t*\trl:i:3\tXX:i:1\tYY:Z:a b\tBC:Z:x\n");
        opt.flags.insert(AlignFlags::SAM_HIT_ONLY);
        assert!(sam_records(&opt, &mi, &read, &pq, &out, None).is_empty());
    }

    /// Pairs: a proper pair (TLEN, 0x2, 0x20) and a pair whose second mate is unmapped (placed at
    /// its mate); mate fields follow an edited record after `set_mate_fields`.
    #[test]
    fn test_pair_sam_records() {
        let mi = sam_test_index();
        let opt = MapOptions::default();
        let out = sam_test_out();
        let r1 = ReadInfo { qname: "p/1", qseq: b"AACCGGTTAC", qual: None, comment: None, n_seg: 2, seg_idx: 0 };
        let r2 = ReadInfo { qname: "p/2", qseq: b"GGGTTTAACC", qual: None, comment: None, n_seg: 2, seg_idx: 1 };
        let mut a1 = sam_test_aln(0, false, 0, 10, 100, 110, "10M", false);
        let mut a2 = sam_test_aln(0, true, 0, 10, 150, 160, "10M", false);
        a1.proper_frag = true;
        a2.proper_frag = true;
        let pa = PairAlignment {
            pq1: sam_test_pq(vec![a1.clone()], vec![60]),
            pq2: sam_test_pq(vec![a2], vec![50]),
            paired: true,
            stats: AlignmentStats::default(),
        };
        let mut recs = pair_sam_records(&opt, &mi, &r1, &r2, &pa, &out);
        let fields = |recs: &[SamRecord]| print_all(recs, &mi, &opt).lines()
            .map(|l| l.split('\t').take(10).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>();
        assert_eq!(fields(&recs), [
            "p 99 chr1 101 60 10M = 151 60 AACCGGTTAC",
            "p 147 chr1 151 50 10M = 101 -60 GGTTAAACCC",
        ]);
        let mut s = String::new();
        format_pair(&mut s, &opt, &mi, &r1, &r2, &pa, &out);
        assert_eq!(s, print_all(&recs, &mi, &opt));
        // move mate 2 to chr2 and re-derive the mate fields of both mates
        recs[1].ref_id = Some(1);
        let (m1, m2) = (sam_mate_info(&recs[..1]), sam_mate_info(&recs[1..]));
        set_mate_fields(&mut recs[..1], m2.as_ref());
        set_mate_fields(&mut recs[1..], m1.as_ref());
        assert_eq!(fields(&recs), [
            "p 99 chr1 101 60 10M chr2 151 0 AACCGGTTAC",
            "p 147 chr2 151 50 10M chr1 101 0 GGTTAAACCC",
        ]);

        // mate 2 unmapped: placed at mate 1, which gets 0x8
        let pa = PairAlignment { pq1: sam_test_pq(vec![a1], vec![60]), pq2: sam_test_pq(Vec::new(), Vec::new()), paired: true, stats: AlignmentStats::default() };
        let recs = pair_sam_records(&opt, &mi, &r1, &r2, &pa, &out);
        assert_eq!(fields(&recs), [
            "p 75 chr1 101 60 10M = 101 0 AACCGGTTAC",
            "p 133 chr1 101 0 * = 101 0 GGGTTTAACC",
        ]);
        let mut s = String::new();
        format_pair(&mut s, &opt, &mi, &r1, &r2, &pa, &out);
        assert_eq!(s, print_all(&recs, &mi, &opt));
    }

    /// Under -L a CIGAR of more than 65535 operations goes into CG:B:I.
    #[test]
    fn test_write_sam_record_long_cigar() {
        let mi = sam_test_index();
        let mut opt = MapOptions::default();
        opt.flags.insert(AlignFlags::LONG_CIGAR);
        let mut cigar = vec![CigarOp { op: 'S', len: 2 }];
        for _ in 0..32768 { cigar.push(CigarOp { op: 'M', len: 1 }); cigar.push(CigarOp { op: 'D', len: 1 }); }
        let seq = vec![b'A'; 32770];
        let rec = SamRecord {
            qname: "q", flag: 0, ref_id: Some(0), pos: 0, mapq: 60, cigar, next_ref_id: None, next_pos: 0, tlen: 0,
            seq: Some(Cow::Borrowed(&seq)), qual: None, tags: SamTags { rl: Some(0), ..SamTags::default() }, extra_tags: Vec::new(), comment: None,
        };
        let mut s = String::new();
        write_sam_record(&mut s, &rec, &mi, &opt);
        let f: Vec<&str> = s.trim_end().split('\t').collect();
        assert_eq!(f[5], "32770S65536N");
        // S=4, M=0, D=2
        assert!(f[11].starts_with("CG:B:I,36,16,18,16,18,"), "{}", &f[11][..30]);
        assert_eq!(f[11].matches(',').count(), 65537);
        assert_eq!(f[12], "rl:i:0");
        opt.flags.remove(AlignFlags::LONG_CIGAR);
        let mut s = String::new();
        write_sam_record(&mut s, &rec, &mi, &opt);
        assert!(s.split('\t').nth(5).unwrap().starts_with("2S1M1D1M"));
    }
}
