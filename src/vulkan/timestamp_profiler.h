#pragma once
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stddef.h>

typedef enum {
  CITRON_STAGE_DENSE_QKV_O = 0,
  CITRON_STAGE_SHARED_EXPERTS,
  CITRON_STAGE_ROUTED_GATE_UP,
  CITRON_STAGE_ROUTED_DOWN_PROJ,
  CITRON_STAGE_DELTANET_30L,
  CITRON_STAGE_FLASH_ATTN_10L,
  CITRON_STAGE_HOST_BARRIER,
  CITRON_STAGE_COUNT
} citron_stage_t;

typedef struct {
  VkQueryPool pool;
  double ns_per_tick;
  uint32_t max_layers;
  uint32_t queries_per_layer; /* 2 * CITRON_STAGE_COUNT */
  double stage_ms[CITRON_STAGE_COUNT];
  double host_overhead_ms;
  int enabled;
} citron_timestamp_profiler_t;

int citron_ts_init(VkDevice device, VkPhysicalDevice phys,
                   uint32_t max_layers, citron_timestamp_profiler_t *out);
void citron_ts_destroy(VkDevice device, citron_timestamp_profiler_t *prof);
void citron_ts_reset(VkCommandBuffer cmd, citron_timestamp_profiler_t *prof);
void citron_ts_begin(VkCommandBuffer cmd, citron_timestamp_profiler_t *prof,
                     uint32_t layer, citron_stage_t stage);
void citron_ts_end(VkCommandBuffer cmd, citron_timestamp_profiler_t *prof,
                   uint32_t layer, citron_stage_t stage);
int citron_ts_resolve(VkDevice device, citron_timestamp_profiler_t *prof,
                      uint32_t layers_used, double submit_wait_ms);
const char *citron_ts_stage_name(citron_stage_t stage);
