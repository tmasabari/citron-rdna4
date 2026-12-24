#include "timestamp_profiler.h"
#include <stdlib.h>
#include <string.h>

static const char *k_stage_names[CITRON_STAGE_COUNT] = {
  "dense_qkv_o",
  "shared_experts",
  "routed_gate_up",
  "routed_down_proj",
  "deltanet_30L",
  "flash_attn_10L",
  "host_submit_barrier"
};

const char *citron_ts_stage_name(citron_stage_t stage) {
  if (stage < 0 || stage >= CITRON_STAGE_COUNT) return "unknown";
  return k_stage_names[stage];
}

int citron_ts_init(VkDevice device, VkPhysicalDevice phys,
                   uint32_t max_layers, citron_timestamp_profiler_t *out) {
  if (!out) return -1;
  memset(out, 0, sizeof(*out));

  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(phys, &props);
  if (props.limits.timestampComputeAndGraphics == VK_FALSE ||
      props.limits.timestampPeriod <= 0.0f) {
    return 0;
  }

  out->ns_per_tick = (double)props.limits.timestampPeriod;
  out->max_layers = max_layers ? max_layers : 1;
  out->queries_per_layer = CITRON_STAGE_COUNT * 2u;

  VkQueryPoolCreateInfo info = {
    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
    .queryType = VK_QUERY_TYPE_TIMESTAMP,
    .queryCount = out->max_layers * out->queries_per_layer,
  };
  if (vkCreateQueryPool(device, &info, NULL, &out->pool) != VK_SUCCESS) {
    return -1;
  }
  out->enabled = 1;
  return 0;
}

void citron_ts_destroy(VkDevice device, citron_timestamp_profiler_t *prof) {
  if (prof && prof->pool) {
    vkDestroyQueryPool(device, prof->pool, NULL);
    prof->pool = VK_NULL_HANDLE;
    prof->enabled = 0;
  }
}

void citron_ts_reset(VkCommandBuffer cmd, citron_timestamp_profiler_t *prof) {
  if (!prof || !prof->enabled || cmd == VK_NULL_HANDLE) return;
  vkCmdResetQueryPool(cmd, prof->pool, 0,
                      prof->max_layers * prof->queries_per_layer);
}

static inline uint32_t ts_idx(const citron_timestamp_profiler_t *p,
                              uint32_t layer, citron_stage_t s, int is_end) {
  uint32_t l = layer % p->max_layers;
  return l * p->queries_per_layer + (uint32_t)s * 2u + (is_end ? 1u : 0u);
}

void citron_ts_begin(VkCommandBuffer cmd, citron_timestamp_profiler_t *prof,
                     uint32_t layer, citron_stage_t stage) {
  if (!prof || !prof->enabled || cmd == VK_NULL_HANDLE || stage >= CITRON_STAGE_COUNT) return;
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      prof->pool, ts_idx(prof, layer, stage, 0));
}

void citron_ts_end(VkCommandBuffer cmd, citron_timestamp_profiler_t *prof,
                   uint32_t layer, citron_stage_t stage) {
  if (!prof || !prof->enabled || cmd == VK_NULL_HANDLE || stage >= CITRON_STAGE_COUNT) return;
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      prof->pool, ts_idx(prof, layer, stage, 1));
}

int citron_ts_resolve(VkDevice device, citron_timestamp_profiler_t *prof,
                      uint32_t layers_used, double submit_wait_ms) {
  if (!prof || !prof->enabled || layers_used == 0) return -1;
  uint32_t count = layers_used * prof->queries_per_layer;
  uint64_t *raw = (uint64_t *)calloc(count, sizeof(uint64_t));
  if (!raw) return -2;

  VkResult res = vkGetQueryPoolResults(
      device, prof->pool, 0, count, (size_t)count * sizeof(uint64_t), raw,
      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  if (res != VK_SUCCESS) {
    free(raw);
    return -3;
  }

  double gpu_total_ms = 0.0;
  for (uint32_t s = 0; s < CITRON_STAGE_COUNT; ++s) prof->stage_ms[s] = 0.0;

  for (uint32_t l = 0; l < layers_used; ++l) {
    for (uint32_t s = 0; s < CITRON_STAGE_COUNT; ++s) {
      uint64_t t0 = raw[l * prof->queries_per_layer + s * 2u];
      uint64_t t1 = raw[l * prof->queries_per_layer + s * 2u + 1u];
      if (t1 >= t0) {
        double ms = ((double)(t1 - t0) * prof->ns_per_tick) * 1e-6;
        prof->stage_ms[s] += ms;
        gpu_total_ms += ms;
      }
    }
  }
  free(raw);

  prof->host_overhead_ms =
      (submit_wait_ms > gpu_total_ms) ? (submit_wait_ms - gpu_total_ms) : 0.0;
  prof->stage_ms[CITRON_STAGE_HOST_BARRIER] = prof->host_overhead_ms;
  return 0;
}
