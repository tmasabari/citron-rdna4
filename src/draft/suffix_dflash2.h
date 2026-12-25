#pragma once
#include <stdint.h>
#include <stddef.h>

#define CITRON_SUFFIX_RING_CAP   65536u /* power of two */
#define CITRON_SUFFIX_RING_MASK  (CITRON_SUFFIX_RING_CAP - 1u)
#define CITRON_SUFFIX_HASH_SIZE  32768u /* power of two */
#define CITRON_SUFFIX_HASH_MASK  (CITRON_SUFFIX_HASH_SIZE - 1u)
#define CITRON_SUFFIX_MAX_PROBES 64u
#define CITRON_DRAFT_MAX_WIDTH   16u

typedef struct {
  int32_t tokens[CITRON_SUFFIX_RING_CAP];
  uint64_t hash_head[CITRON_SUFFIX_HASH_SIZE]; /* 1-based global index of latest 2-gram end */
  uint64_t prev_occ[CITRON_SUFFIX_RING_CAP];   /* 1-based previous global index in chain */
  uint64_t total_len;                          /* monotonic count of appended tokens */
  uint32_t max_match_len;
  uint64_t suffix_hits;
  uint64_t suffix_fallbacks;
  uint64_t dflash2_fallbacks;
  uint64_t kv_cache_fallbacks;
  uint64_t decode_fallbacks;
} citron_suffix_drafter_t;

void citron_suffix_init(citron_suffix_drafter_t *d, uint32_t max_match_len);
void citron_suffix_append(citron_suffix_drafter_t *d, int32_t tok);
uint32_t citron_suffix_propose(citron_suffix_drafter_t *d, uint32_t width,
                               int32_t *out_draft);

/* Exact rejection verification against target distribution p(x) and draft q(x).
 * - greedy == 1: accepts strictly while argmax(p) == draft[i], emitting argmax(p)
 *   on first mismatch (preserves greedy_exact_match: true, always emits >= 1 token).
 * - greedy == 0: exact speculative decoding (Leviathan et al.): accepts with
 *   min(1, p(x)/q(x)); on rejection samples a correction token from
 *   norm(max(0, p(x) - q(x))) so output distribution equals p(x) exactly.
 * - draft_probs may be NULL, which means a uniform draft q(x) = 1/vocab_size;
 *   pass it whenever the draft distribution is known (stochastic mode).
 * - rng_state is updated in-place. */
uint32_t citron_verify_reject_sample(const float *target_probs,
                                     const float *draft_probs,
                                     const int32_t *draft_tokens,
                                     uint32_t draft_len,
                                     uint32_t vocab_size,
                                     int greedy,
                                     uint64_t *rng_state,
                                     int32_t *out_accepted,
                                     uint32_t *out_accept_count);
