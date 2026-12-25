#include "pipeline_spill_check.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t stat_as_u64(const VkPipelineExecutableStatisticKHR *st) {
  switch (st->format) {
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
      return st->value.u64;
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
      return (st->value.i64 > 0) ? (uint64_t)st->value.i64 : 0u;
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
      return st->value.b32 ? 1u : 0u;
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: {
      double v = st->value.f64;
      if (!isfinite(v) || v <= 0.0 || v >= 18446744073709551616.0) return 0u;
      return (uint64_t)v;
    }
    default:
      return 0u;
  }
}

int citron_check_zero_spill(VkDevice device, VkPipeline pipeline,
                            citron_shader_stats_t *out_stats) {
  if (!out_stats) return -1;
  memset(out_stats, 0, sizeof(*out_stats));

  PFN_vkGetPipelineExecutablePropertiesKHR fn_props =
      (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(
          device, "vkGetPipelineExecutablePropertiesKHR");
  PFN_vkGetPipelineExecutableStatisticsKHR fn_stats =
      (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(
          device, "vkGetPipelineExecutableStatisticsKHR");

  if (!fn_props || !fn_stats || pipeline == VK_NULL_HANDLE) {
    return 0; /* Extension unavailable: report cleanly without failing non-RADV builds. */
  }
  out_stats->supported = 1;

  VkPipelineInfoKHR pinfo = {
    .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
    .pipeline = pipeline,
  };
  uint32_t exec_count = 0u;
  if (fn_props(device, &pinfo, &exec_count, NULL) != VK_SUCCESS || exec_count == 0u) {
    return -2;
  }

  for (uint32_t e = 0u; e < exec_count; ++e) {
    VkPipelineExecutableInfoKHR einfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
      .pipeline = pipeline,
      .executableIndex = e,
    };
    uint32_t stat_count = 0u;
    if (fn_stats(device, &einfo, &stat_count, NULL) != VK_SUCCESS || stat_count == 0u) {
      continue;
    }
    VkPipelineExecutableStatisticKHR *stats =
        (VkPipelineExecutableStatisticKHR *)calloc(stat_count, sizeof(*stats));
    if (!stats) return -3;
    for (uint32_t i = 0u; i < stat_count; ++i) {
      stats[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
    }
    if (fn_stats(device, &einfo, &stat_count, stats) == VK_SUCCESS) {
      for (uint32_t i = 0u; i < stat_count; ++i) {
        uint32_t val = (uint32_t)stat_as_u64(&stats[i]);
        const char *name = stats[i].name;
        /* Match Mesa RADV/ACO ("Spilled VGPRs", "Spilled SGPRs", "Scratch size", "LDS size")
         * and alternate vendor labels ("VGPR Spills", "SGPR Spills") BEFORE generic "VGPRs"/"SGPRs". */
        if (strstr(name, "Spilled VGPR") != NULL || strstr(name, "VGPR Spill") != NULL) {
          out_stats->vgpr_spills += val;
        } else if (strstr(name, "Spilled SGPR") != NULL || strstr(name, "SGPR Spill") != NULL) {
          out_stats->sgpr_spills += val;
        } else if (strstr(name, "Scratch") != NULL) {
          out_stats->scratch_bytes += val;
        } else if (strstr(name, "LDS") != NULL) {
          if (val > out_stats->lds_bytes) out_stats->lds_bytes = val;
        } else if (strstr(name, "VGPR") != NULL) {
          if (val > out_stats->vgpr_count) out_stats->vgpr_count = val;
        } else if (strstr(name, "SGPR") != NULL) {
          if (val > out_stats->sgpr_count) out_stats->sgpr_count = val;
        }
      }
    }
    free(stats);
  }
  return (out_stats->vgpr_spills > 0u ||
          out_stats->sgpr_spills > 0u ||
          out_stats->scratch_bytes > 0u) ? 1 : 0;
}
