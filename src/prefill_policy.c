#include "prefill_policy.h"
#include <string.h>

static uint32_t raw_fmt(uint32_t engine_fmt) {
  return (engine_fmt >= 32u) ? ((engine_fmt & 255u) - 32u) : engine_fmt;
}

int citron_fmt_is_compact_routed_coop(uint32_t engine_fmt) {
  switch (raw_fmt(engine_fmt)) {
    case CITRON_G_IQ2XXS:
    case CITRON_G_IQ2XS:
    case CITRON_G_IQ2S:
    case CITRON_G_IQ3XXS:
    case CITRON_G_IQ3S:
      return 1;
    default:
      return 0;
  }
}

int citron_fmt_is_compact_routed_dp4a(uint32_t engine_fmt) {
  uint32_t f = raw_fmt(engine_fmt);
  return (f == CITRON_G_IQ3XXS || f == CITRON_G_IQ3S) ? 1 : 0;
}

int citron_fmt_is_dense_int8(uint32_t engine_fmt) {
  switch (raw_fmt(engine_fmt)) {
    case CITRON_G_Q8:
    case CITRON_G_Q4:
    case CITRON_G_Q5:
    case CITRON_G_IQ4XS:
      return 1;
    default:
      return 0; /* Q6_K and routed compact formats stay off dense INT8 */
  }
}

int citron_fmt_uses_split_k16(uint32_t engine_fmt) {
  uint32_t f = raw_fmt(engine_fmt);
  return (f == CITRON_G_IQ2XS || f == CITRON_G_IQ2S) ? 1 : 0;
}

const char *citron_fmt_name(uint32_t engine_fmt) {
  switch (raw_fmt(engine_fmt)) {
    case CITRON_G_Q8:     return "Q8_0";
    case CITRON_G_Q4:     return "Q4_K";
    case CITRON_G_Q5:     return "Q5_K";
    case CITRON_G_Q6:     return "Q6_K";
    case CITRON_G_IQ2XXS: return "IQ2_XXS";
    case CITRON_G_IQ2XS:  return "IQ2_XS";
    case CITRON_G_IQ3XXS: return "IQ3_XXS";
    case CITRON_G_IQ3S:   return "IQ3_S";
    case CITRON_G_IQ2S:   return "IQ2_S";
    case CITRON_G_IQ4XS:  return "IQ4_XS";
    default:              return "UNKNOWN";
  }
}

static int parse_math_mode(const char *s, int *err_out) {
  if (!s || s[0] == '\0' || strcmp(s, "fp16") == 0 || strcmp(s, "auto") == 0) {
    return 0; /* FP16 conservative default */
  }
  if (strcmp(s, "int8") == 0) return 1;
  if (err_out) *err_out = -1;
  return -1;
}

static int parse_backend(const char *s, int *err_out) {
  if (!s || s[0] == '\0' || strcmp(s, "coop") == 0) return 0; /* coop default */
  if (strcmp(s, "dp4a") == 0) return 1;
  if (err_out) *err_out = -2;
  return -1;
}

static int parse_capable_env(const char *s, int *err_out) {
  if (!s || s[0] == '\0' || strcmp(s, "1") == 0) return 1;
  if (strcmp(s, "0") == 0) return 0;
  if (err_out) *err_out = -3;
  return -1;
}

const char *citron_select_routed_int8_shader(uint32_t fmt0, uint32_t fmt1,
                                             const citron_prefill_env_t *env,
                                             int *err_out) {
  if (err_out) *err_out = 0;
  if (!env) return NULL;

  int math = parse_math_mode(env->prefill_math, err_out);
  if (math <= 0) return NULL;

  int backend = parse_backend(env->int8_backend, err_out);
  if (backend < 0) return NULL;

  int cap_env = parse_capable_env(env->int8_capable_env, err_out);
  if (cap_env <= 0) return NULL;

  if (!env->int8_validated || strcmp(env->int8_validated, "1") != 0) return NULL;

  /* Both backends need real INT8 support; do not let the backend choice
   * bypass the runtime device gate (FIX: dp4a previously skipped this). */
  if (!env->device_capable) return NULL;

  if (backend == 0) {
    if (!citron_fmt_is_compact_routed_coop(fmt0)) return NULL;
    if (fmt1 != 0u && !citron_fmt_is_compact_routed_coop(fmt1)) return NULL;
    return "qwen4_routed_int8_coop";
  }

  if (!citron_fmt_is_compact_routed_dp4a(fmt0)) return NULL;
  if (fmt1 != 0u && !citron_fmt_is_compact_routed_dp4a(fmt1)) return NULL;
  return "qwen4_routed_int8";
}

const char *citron_select_dense_int8_shader(uint32_t engine_fmt,
                                            const citron_prefill_env_t *env,
                                            int *err_out) {
  if (err_out) *err_out = 0;
  if (!env) return NULL;

  int math = parse_math_mode(env->prefill_math, err_out);
  if (math <= 0) return NULL;

  int backend = parse_backend(env->int8_backend, err_out);
  if (backend != 0) return NULL; /* Dense INT8 requires coop backend */

  int cap_env = parse_capable_env(env->int8_capable_env, err_out);
  if (cap_env <= 0 || !env->device_capable) return NULL;

  if (!env->int8_dense_validated || strcmp(env->int8_dense_validated, "1") != 0) {
    return NULL;
  }
  if (!citron_fmt_is_dense_int8(engine_fmt)) return NULL;
  return "qwen4_dense_int8_coop";
}
