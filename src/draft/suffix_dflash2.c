#include "suffix_dflash2.h"
#include <string.h>

static inline uint32_t hash_bigram(int32_t a, int32_t b) {
  uint32_t h = (uint32_t)a * 2654435761u ^ ((uint32_t)b * 2246822519u);
  h ^= h >> 15;
  return h & CITRON_SUFFIX_HASH_MASK;
}

static inline int32_t ring_get(const citron_suffix_drafter_t *d, uint64_t gidx) {
  return d->tokens[gidx & CITRON_SUFFIX_RING_MASK];
}

void citron_suffix_init(citron_suffix_drafter_t *d, uint32_t max_match_len) {
  if (!d) return;
  memset(d, 0, sizeof(*d));
  d->max_match_len = (max_match_len == 0u || max_match_len > 32u) ? 16u : max_match_len;
}

void citron_suffix_append(citron_suffix_drafter_t *d, int32_t tok) {
  if (!d) return;
  uint64_t idx = d->total_len;
  uint32_t slot = (uint32_t)(idx & CITRON_SUFFIX_RING_MASK);
  d->tokens[slot] = tok;

  if (idx >= 1u) {
    int32_t prev_tok = ring_get(d, idx - 1u);
    uint32_t h = hash_bigram(prev_tok, tok);
    d->prev_occ[slot] = d->hash_head[h];
    d->hash_head[h] = idx + 1u; /* 1-based global index */
  } else {
    d->prev_occ[slot] = 0u;
  }
  d->total_len = idx + 1u;
}

uint32_t citron_suffix_propose(citron_suffix_drafter_t *d, uint32_t width,
                               int32_t *out_draft) {
  if (!d || d->total_len < 4u || width == 0u || !out_draft) {
    if (d) d->suffix_fallbacks++;
    return 0u;
  }
  if (width > CITRON_DRAFT_MAX_WIDTH) width = CITRON_DRAFT_MAX_WIDTH;

  uint64_t min_valid = (d->total_len > CITRON_SUFFIX_RING_CAP)
                           ? (d->total_len - CITRON_SUFFIX_RING_CAP)
                           : 0u;
  uint64_t last_idx = d->total_len - 1u;
  int32_t t_prev = ring_get(d, last_idx - 1u);
  int32_t t_curr = ring_get(d, last_idx);
  uint32_t h = hash_bigram(t_prev, t_curr);

  uint32_t best_match_len = 0u;
  uint64_t best_end_idx = 0u;

  /* Walk the 2-gram hash chain (most recent first), bounded by MAX_PROBES. */
  uint64_t cur1 = d->hash_head[h];
  for (uint32_t probe = 0u; probe < CITRON_SUFFIX_MAX_PROBES && cur1 != 0u; ++probe) {
    uint64_t end_idx = cur1 - 1u;
    if (end_idx < min_valid + 1u) break; /* Evicted from ring */

    uint64_t next1 = d->prev_occ[end_idx & CITRON_SUFFIX_RING_MASK];
    if (end_idx >= 1u && end_idx < last_idx) {
      /* Verify 2-gram actually matches (handles hash collisions) and has >= 1 continuation token.
       * end_idx == 0 has no predecessor; reading end_idx-1 would wrap to the last
       * ring slot and could accept a phantom match. */
      if (ring_get(d, end_idx) == t_curr && ring_get(d, end_idx - 1u) == t_prev) {
        uint32_t m = 2u;
        uint32_t max_m = d->max_match_len;
        while (m < max_m &&
               end_idx >= m &&
               (end_idx - m) >= min_valid &&
               (last_idx - m) >= min_valid &&
               ring_get(d, end_idx - m) == ring_get(d, last_idx - m)) {
          ++m;
        }
        if (m > best_match_len) {
          best_match_len = m;
          best_end_idx = end_idx;
          if (best_match_len == max_m) break;
        }
      }
    }
    if (next1 >= cur1) break; /* Cycle/overwrite guard */
    cur1 = next1;
  }

  if (best_match_len < 2u) {
    d->suffix_fallbacks++;
    return 0u;
  }

  uint64_t avail = last_idx - best_end_idx;
  uint32_t take = (avail < (uint64_t)width) ? (uint32_t)avail : width;
  for (uint32_t i = 0u; i < take; ++i) {
    out_draft[i] = ring_get(d, best_end_idx + 1u + i);
  }
  d->suffix_hits++;
  return take;
}

static inline double rng_u01(uint64_t *s) {
  uint64_t x = *s;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *s = x;
  return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) / (double)(1ULL << 53);
}

static inline double q_prob(const float *q, uint32_t v, uint32_t vocab_size) {
  /* A NULL draft distribution means a uniform draft (1/V); treating it as
   * zero would make every acceptance ratio infinite and bias the output. */
  return q ? (double)q[v] : 1.0 / (double)vocab_size;
}

static int32_t sample_residual(const float *p, const float *q,
                               uint32_t vocab_size, uint64_t *rng) {
  double sum = 0.0;
  for (uint32_t v = 0u; v < vocab_size; ++v) {
    double diff = (double)p[v] - q_prob(q, v, vocab_size);
    if (diff > 0.0) sum += diff;
  }
  if (sum <= 0.0) {
    /* Degenerate fallback: argmax(p) */
    uint32_t best = 0u;
    float best_v = p[0];
    for (uint32_t v = 1u; v < vocab_size; ++v) {
      if (p[v] > best_v) { best_v = p[v]; best = v; }
    }
    return (int32_t)best;
  }
  double r = rng_u01(rng) * sum;
  double acc = 0.0;
  uint32_t last_pos = 0u;
  for (uint32_t v = 0u; v < vocab_size; ++v) {
    double diff = (double)p[v] - q_prob(q, v, vocab_size);
    if (diff > 0.0) {
      last_pos = v;
      acc += diff;
      if (r < acc) return (int32_t)v;
    }
  }
  return (int32_t)last_pos;
}

uint32_t citron_verify_reject_sample(const float *target_probs,
                                     const float *draft_probs,
                                     const int32_t *draft_tokens,
                                     uint32_t draft_len,
                                     uint32_t vocab_size,
                                     int greedy,
                                     uint64_t *rng_state,
                                     int32_t *out_accepted,
                                     uint32_t *out_accept_count) {
  if (out_accept_count) *out_accept_count = 0u;
  if (!target_probs || !draft_tokens || !out_accepted || vocab_size == 0u || draft_len == 0u) {
    return 0u;
  }

  uint64_t local_s = (rng_state && *rng_state) ? *rng_state : 0x9E3779B97F4A7C15ULL;
  uint32_t accepted = 0u;

  for (uint32_t i = 0u; i < draft_len; ++i) {
    const float *p = target_probs + (size_t)i * vocab_size;
    const float *q_row = draft_probs ? (draft_probs + (size_t)i * vocab_size) : NULL;
    int32_t tok = draft_tokens[i];
    if (tok < 0 || (uint32_t)tok >= vocab_size) {
      out_accepted[accepted++] = sample_residual(p, NULL, vocab_size, &local_s);
      break;
    }

    if (greedy) {
      uint32_t best = 0u;
      float best_v = p[0];
      for (uint32_t v = 1u; v < vocab_size; ++v) {
        if (p[v] > best_v) { best_v = p[v]; best = v; }
      }
      if ((int32_t)best != tok) {
        out_accepted[accepted++] = (int32_t)best;
        break;
      }
      out_accepted[accepted++] = tok;
    } else {
      float q_val = (float)q_prob(q_row, (uint32_t)tok, vocab_size);
      double ratio = (q_val > 0.0f) ? ((double)p[(uint32_t)tok] / (double)q_val) : 0.0;
      if (ratio >= 1.0 || rng_u01(&local_s) < ratio) {
        out_accepted[accepted++] = tok;
      } else {
        out_accepted[accepted++] = sample_residual(p, q_row, vocab_size, &local_s);
        break;
      }
    }
  }

  if (rng_state) *rng_state = local_s;
  if (out_accept_count) *out_accept_count = accepted;
  return accepted;
}
