#pragma once
#include <vulkan/vulkan.h>
#include <stdint.h>

typedef struct {
  uint32_t vgpr_count;
  uint32_t sgpr_count;
  uint32_t vgpr_spills;
  uint32_t sgpr_spills;
  uint32_t scratch_bytes;
  uint32_t lds_bytes;
  int supported;
} citron_shader_stats_t;

/* Queries VK_KHR_pipeline_executable_properties (RADV/ACO stats).
 * Note: Pipeline must be created with VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR.
 * Returns:
 *   0  -> zero VGPR/SGPR spills and zero scratch bytes. If the extension is
 *         unsupported, supported=0 and the audit treats this as a failure.
 *   1  -> VGPR/SGPR spill or nonzero scratch detected
 *  <0  -> API / allocation error
 */
int citron_check_zero_spill(VkDevice device, VkPipeline pipeline,
                            citron_shader_stats_t *out_stats);
