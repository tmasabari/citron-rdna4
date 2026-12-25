#pragma once
#include <stdint.h>

typedef enum {
  CITRON_PREFILL_FP16 = 0,
  CITRON_PREFILL_INT8_COOP_ROUTED = 1,
  CITRON_PREFILL_INT8_DP4A_ROUTED = 2,
  CITRON_PREFILL_INT8_COOP_DENSE  = 3
} citron_prefill_math_t;

/* Engine GGML/GSQ-RCO format codes (strip engine offset +32 before comparing) */
typedef enum {
  CITRON_G_Q8     = 8,
  CITRON_G_Q4     = 12,
  CITRON_G_Q5     = 13,
  CITRON_G_Q6     = 14,
  CITRON_G_IQ2XXS = 16,
  CITRON_G_IQ2XS  = 17,
  CITRON_G_IQ3XXS = 18,
  CITRON_G_IQ3S   = 21,
  CITRON_G_IQ2S   = 22,
  CITRON_G_IQ4XS  = 23
} citron_ggml_fmt_t;

typedef struct {
  const char *prefill_math;              /* CITRON_RDNA4_PREFILL_MATH: fp16|auto|int8 */
  const char *int8_validated;            /* CITRON_RDNA4_PREFILL_INT8_VALIDATED: 1 */
  const char *int8_dense_validated;      /* CITRON_RDNA4_PREFILL_INT8_DENSE_VALIDATED: 1 */
  const char *int8_capable_env;          /* CITRON_RDNA4_PREFILL_INT8_CAPABLE: 0|1 */
  const char *int8_backend;              /* CITRON_RDNA4_PREFILL_INT8_BACKEND: coop|dp4a */
  int device_capable;                    /* Runtime citron_int8_coop_capable(c) */
} citron_prefill_env_t;

int citron_fmt_is_compact_routed_coop(uint32_t engine_fmt);
int citron_fmt_is_compact_routed_dp4a(uint32_t engine_fmt);
int citron_fmt_is_dense_int8(uint32_t engine_fmt);
int citron_fmt_uses_split_k16(uint32_t engine_fmt);
const char *citron_fmt_name(uint32_t engine_fmt);

/* Returns shader name or NULL (FP16 fallback). Sets *err_out != 0 on invalid env values. */
const char *citron_select_routed_int8_shader(uint32_t fmt0, uint32_t fmt1,
                                             const citron_prefill_env_t *env,
                                             int *err_out);
const char *citron_select_dense_int8_shader(uint32_t engine_fmt,
                                            const citron_prefill_env_t *env,
                                            int *err_out);
