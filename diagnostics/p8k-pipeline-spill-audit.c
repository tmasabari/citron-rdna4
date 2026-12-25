// p8k-pipeline-spill-audit.c — Step 4 zero-VGPR/SGPR-spill gate on RX 9070 (RADV/ACO).
//
// Compiles each supplied SPIR-V compute shader into a wave32 pipeline with
// VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR and queries RADV/ACO stats via
// src/vulkan/pipeline_spill_check.c. Fails (exit 1) if any shader spills VGPRs,
// spills SGPRs, or allocates nonzero scratch memory.
//
// Usage:
//   p8k-pipeline-spill-audit <shader1.spv> [shader2.spv ...]
//   p8k-pipeline-spill-audit --self-test-host
#include "vulkan/pipeline_spill_check.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int evaluate_stats(const char *label, const citron_shader_stats_t *st, int rc) {
  if (rc < 0) {
    printf("FAIL %-42s (query error rc=%d)\n", label, rc);
    return 0;
  }
  if (!st->supported) {
    printf("FAIL %-42s (VK_KHR_pipeline_executable_properties unavailable)\n", label);
    return 0;
  }
  int ok = (rc == 0 && st->vgpr_spills == 0u && st->sgpr_spills == 0u && st->scratch_bytes == 0u);
  printf("%-4s %-42s VGPR=%-3u SGPR=%-3u spillV=%-2u spillS=%-2u scratch=%-5u LDS=%u\n",
         ok ? "PASS" : "FAIL", label,
         st->vgpr_count, st->sgpr_count,
         st->vgpr_spills, st->sgpr_spills,
         st->scratch_bytes, st->lds_bytes);
  return ok;
}

static int self_test_host(void) {
  citron_shader_stats_t clean = {
    .vgpr_count = 96u, .sgpr_count = 64u,
    .vgpr_spills = 0u, .sgpr_spills = 0u,
    .scratch_bytes = 0u, .lds_bytes = 24576u, .supported = 1
  };
  citron_shader_stats_t spilled = clean;
  spilled.vgpr_spills = 2u;
  spilled.scratch_bytes = 512u;
  citron_shader_stats_t unsupported = { .supported = 0 };

  if (!evaluate_stats("host-clean", &clean, 0)) return 1;
  if (evaluate_stats("host-spilled", &spilled, 1)) return 1;
  if (evaluate_stats("host-unsupported", &unsupported, 0)) return 1;
  printf("PASS: p8k-pipeline-spill-audit host self-test\n");
  return 0;
}

#ifndef CITRON_HOST_ONLY_TEST
static void die(const char *msg) {
  fprintf(stderr, "FAIL: %s\n", msg);
  exit(2);
}

static void vk_check(VkResult r, const char *what) {
  if (r != VK_SUCCESS) {
    fprintf(stderr, "VkResult %d: %s\n", (int)r, what);
    exit(2);
  }
}

static int has_device_extension(VkPhysicalDevice gpu, const char *ext_name) {
  uint32_t count = 0u;
  if (vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL) != VK_SUCCESS || count == 0u) {
    return 0;
  }
  VkExtensionProperties *exts = (VkExtensionProperties *)calloc(count, sizeof(*exts));
  if (!exts) die("out of memory");
  int found = 0;
  if (vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, exts) == VK_SUCCESS) {
    for (uint32_t i = 0u; i < count; ++i) {
      if (strcmp(exts[i].extensionName, ext_name) == 0) {
        found = 1;
        break;
      }
    }
  }
  free(exts);
  return found;
}

static uint8_t *read_spv(const char *path, size_t *len_out) {
  FILE *f = fopen(path, "rb");
  if (!f) die("failed to open SPIR-V file");
  if (fseek(f, 0, SEEK_END) != 0) die("fseek failed");
  long n = ftell(f);
  if (n <= 0 || (n % 4) != 0) die("invalid SPIR-V size");
  if (fseek(f, 0, SEEK_SET) != 0) die("rewind failed");
  uint8_t *buf = (uint8_t *)malloc((size_t)n);
  if (!buf) die("out of memory");
  if (fread(buf, 1, (size_t)n, f) != (size_t)n) die("fread failed");
  fclose(f);
  *len_out = (size_t)n;
  return buf;
}

static int audit_one_shader(VkDevice dev, VkPipelineLayout pl, const char *path, int has_exec_props) {
  size_t spv_len = 0u;
  uint8_t *spv = read_spv(path, &spv_len);

  VkShaderModuleCreateInfo smci = {
    .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    .codeSize = spv_len,
    .pCode = (const uint32_t *)spv
  };
  VkShaderModule sm = VK_NULL_HANDLE;
  vk_check(vkCreateShaderModule(dev, &smci, NULL, &sm), "create shader module");

  /* Default specialization: format=50 (IQ3_XXS) for routed, 40 (Q8_0) for dense, rdna4_fragments=1 */
  uint32_t fmt0 = (strstr(path, "dense") != NULL) ? 40u : 50u;
  uint32_t fmt1 = (strstr(path, "dense") != NULL) ? 0u : 50u;
  uint32_t spec_vals[5] = {fmt0, fmt1, 0u, 0u, 1u};
  VkSpecializationMapEntry entries[5];
  for (uint32_t i = 0u; i < 5u; ++i) {
    entries[i].constantID = i;
    entries[i].offset = i * sizeof(uint32_t);
    entries[i].size = sizeof(uint32_t);
  }
  VkSpecializationInfo si_spec = {
    .mapEntryCount = 5u, .pMapEntries = entries,
    .dataSize = sizeof(spec_vals), .pData = spec_vals
  };
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave32 = {
    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
    .requiredSubgroupSize = 32u
  };
  VkComputePipelineCreateInfo pci = {
    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    .flags = has_exec_props ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
    .stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &wave32,
      .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = sm,
      .pName = "main",
      .pSpecializationInfo = &si_spec
    },
    .layout = pl
  };
  VkPipeline pipe = VK_NULL_HANDLE;
  vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1u, &pci, NULL, &pipe), "create pipeline");

  citron_shader_stats_t st;
  int rc = citron_check_zero_spill(dev, pipe, &st);
  int ok = evaluate_stats(path, &st, rc);

  vkDestroyPipeline(dev, pipe, NULL);
  vkDestroyShaderModule(dev, sm, NULL);
  free(spv);
  return ok;
}
#endif

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--self-test-host") == 0) return self_test_host();
#ifdef CITRON_HOST_ONLY_TEST
  (void)argc; (void)argv;
  return self_test_host();
#else
  if (argc < 2) {
    fprintf(stderr, "usage: %s <shader1.spv> [shader2.spv ...]\n       %s --self-test-host\n",
            argv[0], argv[0]);
    return 2;
  }

  VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
  VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
  VkInstance inst = VK_NULL_HANDLE;
  vk_check(vkCreateInstance(&ici, NULL, &inst), "create instance");

  uint32_t nd = 0u;
  vk_check(vkEnumeratePhysicalDevices(inst, &nd, NULL), "count devices");
  if (nd == 0u) die("no Vulkan physical devices found");
  VkPhysicalDevice *devs = (VkPhysicalDevice *)calloc(nd, sizeof(*devs));
  if (!devs) die("out of memory");
  vk_check(vkEnumeratePhysicalDevices(inst, &nd, devs), "enum devices");
  VkPhysicalDevice gpu = VK_NULL_HANDLE;
  for (uint32_t i = 0u; i < nd; ++i) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(devs[i], &props);
    if (props.vendorID == 0x1002 && props.deviceID == 0x7550 &&
        props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
      gpu = devs[i];
      printf("device=%s\n", props.deviceName);
      break;
    }
  }
  free(devs);
  if (!gpu) die("RX 9070 (0x7550) not found");

  int has_exec_props = has_device_extension(gpu, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);

  uint32_t qn = 0u;
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, NULL);
  VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qn ? qn : 1u, sizeof(*qfs));
  if (!qfs) die("out of memory");
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, qfs);
  uint32_t qfam = 0u;
  for (uint32_t i = 0u; i < qn; ++i) {
    if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT))
      qfam = i;
  }
  int has_compute = (qn > 0u) && ((qfs[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u);
  free(qfs);
  if (!has_compute) die("no compute queue family");

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = {
    .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    .queueFamilyIndex = qfam, .queueCount = 1u, .pQueuePriorities = &prio
  };
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
    .pipelineExecutableInfo = VK_TRUE
  };
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR mat = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    .pNext = has_exec_props ? &exec_feat : NULL,
    .cooperativeMatrix = VK_TRUE
  };
  VkPhysicalDeviceVulkan13Features v13 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    .pNext = &mat,
    .shaderIntegerDotProduct = VK_TRUE,
    .subgroupSizeControl = VK_TRUE
  };
  VkPhysicalDeviceVulkan12Features v12 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    .pNext = &v13,
    .shaderFloat16 = VK_TRUE,
    .shaderInt8 = VK_TRUE,
    .storageBuffer8BitAccess = VK_TRUE
  };
  VkPhysicalDeviceVulkan11Features v11 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    .pNext = &v12,
    .storageBuffer16BitAccess = VK_TRUE
  };
  VkPhysicalDeviceFeatures2 f2 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    .pNext = &v11
  };
  const char *exts[2];
  uint32_t ext_count = 0u;
  exts[ext_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
  if (has_exec_props) exts[ext_count++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;

  VkDeviceCreateInfo dci = {
    .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    .pNext = &f2,
    .queueCreateInfoCount = 1u, .pQueueCreateInfos = &qci,
    .enabledExtensionCount = ext_count, .ppEnabledExtensionNames = exts
  };
  VkDevice dev = VK_NULL_HANDLE;
  vk_check(vkCreateDevice(gpu, &dci, NULL, &dev), "create device");

  VkDescriptorSetLayoutBinding bind = {
    .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
  };
  VkDescriptorSetLayoutCreateInfo dslci = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    .bindingCount = 1u, .pBindings = &bind
  };
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  vk_check(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl), "dsl");

  VkPushConstantRange pcr = {
    .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0u, .size = 64u
  };
  VkPipelineLayoutCreateInfo plci = {
    .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    .setLayoutCount = 1u, .pSetLayouts = &dsl,
    .pushConstantRangeCount = 1u, .pPushConstantRanges = &pcr
  };
  VkPipelineLayout pl = VK_NULL_HANDLE;
  vk_check(vkCreatePipelineLayout(dev, &plci, NULL, &pl), "pl");

  int passed = 0;
  int total = argc - 1;
  for (int i = 1; i < argc; ++i) {
    if (audit_one_shader(dev, pl, argv[i], has_exec_props)) passed++;
  }
  printf("\nRESULT: %d/%d shaders passed zero-VGPR/SGPR-spill audit\n", passed, total);

  vkDestroyPipelineLayout(dev, pl, NULL);
  vkDestroyDescriptorSetLayout(dev, dsl, NULL);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
  return passed == total ? 0 : 1;
#endif
}
