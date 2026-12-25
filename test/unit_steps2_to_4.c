#include "prefill_policy.h"
#include "draft/suffix_dflash2.h"
#include "vulkan/pipeline_spill_check.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Mock RADV/ACO pipeline executable stats ---- */
static int g_mock_spill = 0;

static VkResult mock_get_props(VkDevice dev, const VkPipelineInfoKHR *info,
                               uint32_t *count, void *props) {
  (void)dev; (void)info; (void)props;
  *count = 1u;
  return VK_SUCCESS;
}

static VkResult mock_get_stats(VkDevice dev, const VkPipelineExecutableInfoKHR *info,
                               uint32_t *count, VkPipelineExecutableStatisticKHR *stats) {
  (void)dev; (void)info;
  if (!stats) { *count = 6u; return VK_SUCCESS; }
  strcpy(stats[0].name, "VGPRs");
  stats[0].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
  stats[0].value.u64 = 96u;

  strcpy(stats[1].name, "SGPRs");
  stats[1].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
  stats[1].value.u64 = 64u;

  strcpy(stats[2].name, "Spilled VGPRs");
  stats[2].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
  stats[2].value.u64 = g_mock_spill ? 4u : 0u;

  strcpy(stats[3].name, "Spilled SGPRs");
  stats[3].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR;
  stats[3].value.i64 = 0;

  strcpy(stats[4].name, "Scratch size");
  stats[4].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
  stats[4].value.u64 = g_mock_spill ? 1024u : 0u;

  strcpy(stats[5].name, "LDS size");
  stats[5].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
  stats[5].value.u64 = 18176u;
  return VK_SUCCESS;
}

PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice device, const char *pName) {
  (void)device;
  if (strcmp(pName, "vkGetPipelineExecutablePropertiesKHR") == 0) {
    return (PFN_vkVoidFunction)mock_get_props;
  }
  if (strcmp(pName, "vkGetPipelineExecutableStatisticsKHR") == 0) {
    return (PFN_vkVoidFunction)mock_get_stats;
  }
  return NULL;
}

static void test_prefill_policy(void) {
  int err = 0;
  /* All 5 compact GSQ-RCO/Swift formats */
  uint32_t compact[5] = {32+16, 32+17, 32+22, 32+18, 32+21};
  assert(citron_fmt_uses_split_k16(32+16) == 0);
  assert(citron_fmt_uses_split_k16(32+17) == 1);
  assert(citron_fmt_uses_split_k16(32+22) == 1);
  assert(citron_fmt_uses_split_k16(32+18) == 0);
  assert(citron_fmt_uses_split_k16(32+21) == 0);

  /* Default stays FP16 */
  citron_prefill_env_t empty = {0};
  empty.device_capable = 1;
  assert(citron_select_routed_int8_shader(32+18, 32+18, &empty, &err) == NULL && err == 0);
  assert(citron_select_dense_int8_shader(32+8, &empty, &err) == NULL && err == 0);

  /* Routed coop accepts all 5 compact formats */
  citron_prefill_env_t routed_env = {
    .prefill_math = "int8",
    .int8_validated = "1",
    .int8_capable_env = "1",
    .int8_backend = "coop",
    .device_capable = 1
  };
  for (int i = 0; i < 5; ++i) {
    const char *sh = citron_select_routed_int8_shader(compact[i], compact[i], &routed_env, &err);
    assert(sh && strcmp(sh, "qwen4_routed_int8_coop") == 0 && err == 0);
    /* Single-matrix routed down_proj (fmt1 == 0) */
    sh = citron_select_routed_int8_shader(compact[i], 0, &routed_env, &err);
    assert(sh && strcmp(sh, "qwen4_routed_int8_coop") == 0 && err == 0);
  }

  /* Device incapable overrides env */
  routed_env.device_capable = 0;
  assert(citron_select_routed_int8_shader(32+18, 32+18, &routed_env, &err) == NULL);

  /* Dense INT8 accepts Q8_0, Q4_K, Q5_K, IQ4_XS and rejects Q6_K + routed compact */
  citron_prefill_env_t dense_env = {
    .prefill_math = "int8",
    .int8_dense_validated = "1",
    .int8_capable_env = "1",
    .int8_backend = "coop",
    .device_capable = 1
  };
  uint32_t dense_ok[4] = {32+8, 32+12, 32+13, 32+23};
  for (int i = 0; i < 4; ++i) {
    const char *sh = citron_select_dense_int8_shader(dense_ok[i], &dense_env, &err);
    assert(sh && strcmp(sh, "qwen4_dense_int8_coop") == 0 && err == 0);
  }
  assert(citron_select_dense_int8_shader(32+14, &dense_env, &err) == NULL); /* Q6_K */
  assert(citron_select_dense_int8_shader(32+18, &dense_env, &err) == NULL); /* IQ3_XXS */

  /* dp4a must honor the runtime device gate too (it previously bypassed it) */
  citron_prefill_env_t dp4a_env = {
    .prefill_math = "int8",
    .int8_validated = "1",
    .int8_capable_env = "1",
    .int8_backend = "dp4a",
    .device_capable = 1
  };
  const char *dp4a = citron_select_routed_int8_shader(32+18, 32+18, &dp4a_env, &err);
  assert(dp4a && strcmp(dp4a, "qwen4_routed_int8") == 0 && err == 0);
  dp4a_env.device_capable = 0;
  assert(citron_select_routed_int8_shader(32+18, 32+18, &dp4a_env, &err) == NULL);
  dp4a_env.device_capable = 1;
  dp4a_env.int8_backend = "bogus";
  err = 0;
  assert(citron_select_routed_int8_shader(32+18, 32+18, &dp4a_env, &err) == NULL && err != 0);
}

static void test_suffix_ring_and_rejection(void) {
  citron_suffix_drafter_t *d = (citron_suffix_drafter_t *)calloc(1, sizeof(*d));
  assert(d != NULL);
  citron_suffix_init(d, 16);

  /* Basic suffix proposal */
  int32_t seq[] = {10, 20, 30, 40, 50, 60, 10, 20, 30};
  for (size_t i = 0; i < sizeof(seq)/sizeof(seq[0]); ++i) citron_suffix_append(d, seq[i]);
  int32_t draft[8] = {0};
  uint32_t n = citron_suffix_propose(d, 3, draft);
  assert(n == 3 && draft[0] == 40 && draft[1] == 50 && draft[2] == 60 && d->suffix_hits == 1);

  /* Stress ring wraparound beyond 65,536 tokens (O(1) append, no memmove) */
  for (int32_t i = 0; i < 70000; ++i) {
    citron_suffix_append(d, (i % 100) + 1000);
  }
  n = citron_suffix_propose(d, 4, draft);
  assert(n == 4 && draft[0] == 1000 && draft[1] == 1001 && draft[2] == 1002 && draft[3] == 1003);

  /* Greedy exact match verification */
  float probs[8] = {
    0.1f, 0.9f, 0.0f, 0.0f,
    0.8f, 0.2f, 0.0f, 0.0f
  };
  int32_t dtok[2] = {1, 2};
  int32_t acc[2] = {0};
  uint32_t acc_n = 0;
  uint64_t rng = 42ULL;
  citron_verify_reject_sample(probs, NULL, dtok, 2, 4, 1, &rng, acc, &acc_n);
  assert(acc_n == 2 && acc[0] == 1 && acc[1] == 0);

  /* Monte Carlo verification of exact stochastic rejection sampling (unbiasedness!) */
  /* Target p = [0.5, 0.3, 0.2], Draft q = [0.2, 0.6, 0.2] */
  float p_mc[3] = {0.5f, 0.3f, 0.2f};
  float q_mc[3] = {0.2f, 0.6f, 0.2f};
  int counts[3] = {0, 0, 0};
  int trials = 60000;
  uint64_t s = 123456789ULL;
  for (int t = 0; t < trials; ++t) {
    /* Sample draft token from q */
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    double u = (double)((s * 0x2545F4914F6CDD1DULL) >> 11) / (double)(1ULL << 53);
    int32_t dt = (u < 0.2) ? 0 : (u < 0.8 ? 1 : 2);
    int32_t out_tok[1] = {-1};
    uint32_t out_n = 0;
    citron_verify_reject_sample(p_mc, q_mc, &dt, 1, 3, 0, &s, out_tok, &out_n);
    assert(out_n == 1 && out_tok[0] >= 0 && out_tok[0] < 3);
    counts[out_tok[0]]++;
  }
  double f0 = (double)counts[0] / trials;
  double f1 = (double)counts[1] / trials;
  double f2 = (double)counts[2] / trials;
  assert(fabs(f0 - 0.5) < 0.015);
  assert(fabs(f1 - 0.3) < 0.015);
  assert(fabs(f2 - 0.2) < 0.015);

  /* NULL draft_probs must mean a uniform draft q = 1/V, not q = 1.0.
   * p[0] = 0.5 > 1/3, so the draft token is always accepted; the old
   * q = 1.0 path accepted it only ~50% of the time. */
  float p_uni[3] = {0.5f, 0.3f, 0.2f};
  int32_t dtok_uni[1] = {0};
  int accepts = 0;
  const int uni_trials = 4000;
  uint64_t rs = 999ULL;
  for (int t = 0; t < uni_trials; ++t) {
    int32_t out[1] = {-1};
    uint32_t out_n = 0;
    citron_verify_reject_sample(p_uni, NULL, dtok_uni, 1, 3, 0, &rs, out, &out_n);
    if (out_n == 1 && out[0] == 0) accepts++;
    rs += 104729ULL;
  }
  assert(accepts == uni_trials);

  /* ... and the emitted distribution must still be p, not p biased by q = 1.0 */
  int ucounts[3] = {0, 0, 0};
  rs = 424242ULL;
  for (int t = 0; t < uni_trials; ++t) {
    int32_t out[1] = {-1};
    uint32_t out_n = 0;
    dtok_uni[0] = t % 3; /* draft must be sampled from q, not fixed */
    citron_verify_reject_sample(p_uni, NULL, dtok_uni, 1, 3, 0, &rs, out, &out_n);
    assert(out_n == 1 && out[0] >= 0 && out[0] < 3);
    ucounts[out[0]]++;
    rs += 104729ULL;
  }
  assert(fabs((double)ucounts[0]/uni_trials - 0.5) < 0.03);
  assert(fabs((double)ucounts[1]/uni_trials - 0.3) < 0.03);
  assert(fabs((double)ucounts[2]/uni_trials - 0.2) < 0.03);
  free(d);
}

static void test_pipeline_spill_check(void) {
  citron_shader_stats_t st;
  g_mock_spill = 0;
  int rc = citron_check_zero_spill((VkDevice)0x1, (VkPipeline)0x2, &st);
  assert(rc == 0 && st.supported == 1 && st.vgpr_count == 96 && st.sgpr_count == 64);
  assert(st.vgpr_spills == 0 && st.sgpr_spills == 0 && st.scratch_bytes == 0 && st.lds_bytes == 18176);

  g_mock_spill = 1;
  rc = citron_check_zero_spill((VkDevice)0x1, (VkPipeline)0x2, &st);
  assert(rc == 1 && st.vgpr_spills == 4 && st.scratch_bytes == 1024);
}

int main(void) {
  test_prefill_policy();
  test_suffix_ring_and_rejection();
  test_pipeline_spill_check();
  printf("ALL C UNIT TESTS PASSED (prefill_policy, suffix_dflash2+MC, pipeline_spill_check)\n");
  return 0;
}
