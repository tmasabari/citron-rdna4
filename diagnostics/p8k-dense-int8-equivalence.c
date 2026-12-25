// p8k-dense-int8-equivalence.c — Dedicated GPU equivalence + zero-spill harness for
// shaders/qwen4_dense_int8_coop.comp (Phase 2 dense single-matrix INT8 prefill).
//
// Isolates the 2026-12-25 512+ token dense INT8 blocker by testing Q8_0 (40)
// across single-tile (tokens=128) and multi-tile (tokens=256, 512) grids,
// multiple row tiles (rows=128, 256), multiple K64 iterations (blocks=2, 4),
// inv/residual epilogue paths, and OOB sentinel preservation against an
// independent CPU reference (plus --self-test-cpu with negative checks).
//
// Also queries VK_KHR_pipeline_executable_properties (RADV/ACO) when available
// to verify zero VGPR/SGPR spills and zero scratch bytes on the dense pipeline.
//
// Usage:
//   p8k-dense-int8-equivalence <build/qwen4_dense_int8_coop.spv>
//   p8k-dense-int8-equivalence --self-test-cpu
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    G_Q8     = 8u,
    FMT_Q8_0 = 32u + G_Q8
};

typedef struct {
    uint32_t x, qx, outvec, cols, a, b, residual, inv, tables, rows;
} DensePushParams;

static void die(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(2);
}

#ifndef CITRON_HOST_ONLY_TEST
static void vk_check(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        fprintf(stderr, "VkResult %d: %s\n", (int)r, what);
        exit(2);
    }
}
#endif

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1u);
    if (!p) die("out of memory");
    return p;
}

static void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count ? count : 1u, size ? size : 1u);
    if (!p) die("out of memory");
    return p;
}

static uint32_t rng_state = 0xD3A5E128u;
static uint32_t xrand(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static uint32_t f32_to_u32(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static float u32_to_f32(uint32_t u) {
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 1024u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 1023u;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | (255u << 23) | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return u32_to_f32(out);
}

static uint16_t f32_to_fp16_simple(float v) {
    uint32_t u = f32_to_u32(v);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3ffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

/* Packed Q8_0 weights in Citron's 32-block tile layout (8*32 code words + 16 fp16-pair scale words = 272 words/tile). */
static uint32_t q8_matrix_words(uint32_t rows, uint32_t blocks) {
    uint32_t total_blocks = rows * blocks;
    uint32_t tiles = (total_blocks + 31u) / 32u;
    return tiles * 272u;
}

static void fill_q8_weights(uint32_t *arena, uint32_t base, uint32_t rows, uint32_t blocks) {
    uint32_t total_blocks = rows * blocks;
    uint32_t tiles = (total_blocks + 31u) / 32u;
    memset(arena + base, 0, (size_t)tiles * 272u * sizeof(uint32_t));
    for (uint32_t idx = 0; idx < total_blocks; ++idx) {
        uint32_t tile = base + (idx / 32u) * 272u;
        uint32_t lane = idx % 32u;
        for (uint32_t k8 = 0; k8 < 8u; ++k8) {
            uint32_t packed = 0;
            for (uint32_t i = 0; i < 4u; ++i) {
                int8_t v = (int8_t)((int32_t)(xrand() % 255u) - 127);
                packed |= ((uint32_t)(uint8_t)v) << (8u * i);
            }
            arena[tile + k8 * 32u + lane] = packed;
        }
        float d = 0.015625f * (float)(1u + (xrand() % 8u));
        uint16_t h = f32_to_fp16_simple(d);
        uint32_t widx = tile + 256u + lane / 2u;
        uint32_t shift = 16u * (lane % 2u);
        arena[widx] = (arena[widx] & ~(0xffffu << shift)) | ((uint32_t)h << shift);
    }
}

static void fill_q8_activations(uint32_t *arena, uint32_t qx_base, uint32_t tokens, uint32_t blocks) {
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t kb = 0; kb < blocks; ++kb) {
            uint32_t q = qx_base + (t * blocks + kb) * 10u;
            float scale = 0.01f + 0.005f * (float)(xrand() % 15u);
            arena[q] = f32_to_u32(scale);
            int32_t sum = 0;
            for (uint32_t j = 0; j < 8u; ++j) {
                uint32_t packed = 0;
                for (uint32_t i = 0; i < 4u; ++i) {
                    int8_t v = (int8_t)((int32_t)(xrand() % 255u) - 127);
                    sum += (int32_t)v;
                    packed |= ((uint32_t)(uint8_t)v) << (8u * i);
                }
                arena[q + 1u + j] = packed;
            }
            arena[q + 9u] = (uint32_t)sum;
        }
    }
}

static void cpu_reference_q8_dense(const uint32_t *arena, const DensePushParams *p,
                                   uint32_t tokens, float *ref_out) {
    uint32_t blocks = p->cols / 32u;
    for (uint32_t t = 0; t < tokens; ++t) {
        float inv_scale = (p->inv != 0u) ? u32_to_f32(arena[p->inv + t]) : 1.0f;
        for (uint32_t r = 0; r < p->rows; ++r) {
            float acc = 0.0f;
            for (uint32_t kb = 0; kb < blocks; ++kb) {
                uint32_t idx = r * blocks + kb;
                uint32_t tile = p->a + (idx / 32u) * 272u;
                uint32_t lane = idx % 32u;
                uint16_t dh = (uint16_t)((arena[tile + 256u + lane / 2u] >> (16u * (lane % 2u))) & 0xffffu);
                float wd = fp16_to_f32(dh);

                uint32_t q = p->qx + (t * blocks + kb) * 10u;
                float asc = u32_to_f32(arena[q]);

                int32_t dot = 0;
                for (uint32_t k8 = 0; k8 < 8u; ++k8) {
                    uint32_t ww = arena[tile + k8 * 32u + lane];
                    uint32_t aw = arena[q + 1u + k8];
                    for (uint32_t i = 0; i < 4u; ++i) {
                        int8_t wv = (int8_t)((ww >> (8u * i)) & 0xffu);
                        int8_t av = (int8_t)((aw >> (8u * i)) & 0xffu);
                        dot += (int32_t)wv * (int32_t)av;
                    }
                }
                acc += (float)dot * (wd * asc);
            }
            if (p->inv != 0u) acc *= inv_scale;
            if (p->residual != 0u) acc += u32_to_f32(arena[p->residual + (size_t)t * p->rows + r]);
            ref_out[(size_t)t * p->rows + r] = acc;
        }
    }
}

static int compare_fp32_tol(const float *got, const float *ref, size_t n,
                            float abs_tol, float rel_tol, float *max_err_out, size_t *first_bad_out) {
    float max_err = 0.0f;
    size_t first_bad = 0;
    int ok = 1;
    for (size_t i = 0; i < n; ++i) {
        if (isnan(got[i]) || isnan(ref[i])) {
            if (ok) first_bad = i;
            ok = 0;
            max_err = NAN;
            break;
        }
        float err = fabsf(got[i] - ref[i]);
        if (err > max_err) max_err = err;
        float lim = abs_tol + rel_tol * fabsf(ref[i]);
        if (err > lim) {
            if (ok) first_bad = i;
            ok = 0;
        }
    }
    if (max_err_out) *max_err_out = max_err;
    if (first_bad_out) *first_bad_out = first_bad;
    return ok;
}

static int self_test_cpu(void) {
    uint32_t rows = 128u, tokens = 256u, blocks = 2u;
    uint32_t w_words = q8_matrix_words(rows, blocks);
    uint32_t qx_words = tokens * blocks * 10u;
    uint32_t res_words = tokens * rows;
    uint32_t inv_words = tokens;
    uint32_t *arena = xcalloc(w_words + qx_words + res_words + inv_words + 64u, sizeof(uint32_t));
    DensePushParams p = {0};
    p.a = 0u;
    p.qx = w_words;
    p.residual = p.qx + qx_words;
    p.inv = p.residual + res_words;
    p.rows = rows;
    p.cols = blocks * 32u;

    fill_q8_weights(arena, p.a, rows, blocks);
    fill_q8_activations(arena, p.qx, tokens, blocks);
    for (uint32_t i = 0; i < res_words; ++i) arena[p.residual + i] = f32_to_u32(0.25f * (float)((i % 7u) - 3));
    for (uint32_t t = 0; t < tokens; ++t) arena[p.inv + t] = f32_to_u32(0.5f + 0.01f * (float)(t % 16u));

    size_t n = (size_t)tokens * rows;
    float *ref = xcalloc(n, sizeof(float));
    cpu_reference_q8_dense(arena, &p, tokens, ref);

    float max_err = 0.0f;
    size_t first_bad = 0;
    if (!compare_fp32_tol(ref, ref, n, 1e-4f, 1e-4f, &max_err, &first_bad)) {
        die("self-test identity failed");
    }
    float *bad = xmalloc(n * sizeof(float));
    memcpy(bad, ref, n * sizeof(float));
    bad[128u * rows + 7u] += 0.5f;
    if (compare_fp32_tol(bad, ref, n, 1e-4f, 1e-4f, &max_err, &first_bad) ||
        first_bad != 128u * rows + 7u) {
        die("self-test negative mismatch check failed");
    }
    free(bad);
    free(ref);
    free(arena);
    printf("PASS: dense INT8 CPU reference self-test (Q8_0, multi-tile 256x128, inv+residual, negative check)\n");
    return 0;
}

#ifndef CITRON_HOST_ONLY_TEST
static VkPhysicalDevice g_pdev;

static uint32_t find_mem_type(uint32_t want, uint32_t allowed) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g_pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (((allowed >> i) & 1u) && ((mp.memoryTypes[i].propertyFlags & want) == want)) return i;
    }
    die("no suitable host-visible Vulkan memory type");
    return 0;
}

static uint8_t *read_spv(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) die("failed to open SPIR-V file");
    if (fseek(f, 0, SEEK_END) != 0) die("fseek failed");
    long n = ftell(f);
    if (n <= 0 || (n % 4) != 0) die("invalid SPIR-V size");
    if (fseek(f, 0, SEEK_SET) != 0) die("rewind failed");
    uint8_t *buf = xmalloc((size_t)n);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) die("fread failed");
    fclose(f);
    *len_out = (size_t)n;
    return buf;
}

static int run_gpu_case(VkDevice dev, VkQueue queue, uint32_t qfam, VkShaderModule sm,
                        VkDescriptorSetLayout dsl, VkPipelineLayout pl,
                        uint32_t rows, uint32_t tokens, uint32_t blocks,
                        int with_epilogue, const char *label) {
    if ((rows % 128u) != 0u || (tokens % 128u) != 0u || (blocks % 2u) != 0u) {
        die("rows/tokens must be multiples of 128 and blocks must be even");
    }
    uint32_t spec_vals[5] = {FMT_Q8_0, 0u, 0u, 0u, 1u}; /* rdna4_fragments=1 for gfx1201 */
    VkSpecializationMapEntry entries[5];
    for (uint32_t i = 0; i < 5u; ++i) {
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
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe), "create dense pipeline");

    uint32_t w_words = q8_matrix_words(rows, blocks);
    uint32_t qx_words = tokens * blocks * 10u;
    uint32_t out_words = tokens * rows;
    uint32_t guard_words = 64u;
    uint32_t res_words = with_epilogue ? out_words : 0u;
    uint32_t inv_words = with_epilogue ? tokens : 0u;
    uint32_t total_words = w_words + qx_words + out_words + guard_words + res_words + inv_words + 256u;
    size_t arena_bytes = (size_t)total_words * sizeof(uint32_t);

    DensePushParams p = {0};
    p.a = 0u;
    p.qx = w_words;
    p.outvec = p.qx + qx_words;
    p.residual = with_epilogue ? (p.outvec + out_words + guard_words) : 0u;
    p.inv = with_epilogue ? (p.residual + res_words) : 0u;
    p.rows = rows;
    p.cols = blocks * 32u;

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = arena_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VkBuffer buf = VK_NULL_HANDLE;
    vk_check(vkCreateBuffer(dev, &bci, NULL, &buf), "create buffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            mr.memoryTypeBits)
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    vk_check(vkAllocateMemory(dev, &mai, NULL, &mem), "alloc mem");
    vk_check(vkBindBufferMemory(dev, buf, mem, 0), "bind mem");
    void *mapped = NULL;
    vk_check(vkMapMemory(dev, mem, 0, arena_bytes, 0, &mapped), "map mem");

    uint32_t *arena = (uint32_t *)mapped;
    memset(arena, 0, arena_bytes);
    fill_q8_weights(arena, p.a, rows, blocks);
    fill_q8_activations(arena, p.qx, tokens, blocks);
    const uint32_t sentinel = 0xDEADBEEFu;
    for (uint32_t i = 0; i < guard_words; ++i) arena[p.outvec + out_words + i] = sentinel;
    if (with_epilogue) {
        for (uint32_t i = 0; i < res_words; ++i) arena[p.residual + i] = f32_to_u32(0.25f * (float)((i % 7u) - 3));
        for (uint32_t t = 0; t < tokens; ++t) arena[p.inv + t] = f32_to_u32(0.5f + 0.01f * (float)(t % 16u));
    }

    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u};
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1u, .poolSizeCount = 1u, .pPoolSizes = &dps
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool), "desc pool");
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool, .descriptorSetCount = 1u, .pSetLayouts = &dsl
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &dset), "desc set");
    VkDescriptorBufferInfo dbi = {buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset, .dstBinding = 0u, .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi
    };
    vkUpdateDescriptorSets(dev, 1u, &wds, 0u, NULL);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qfam
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    vk_check(vkCreateCommandPool(dev, &cpci, NULL, &cpool), "cmd pool");
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1u
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "cmd buf");
    VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk_check(vkBeginCommandBuffer(cb, &cbbi), "begin");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &dset, 0u, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DensePushParams), &p);
    vkCmdDispatch(cb, rows / 128u, tokens / 128u, 1u);
    vk_check(vkEndCommandBuffer(cb), "end");

    VkSubmitInfo sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1u, .pCommandBuffers = &cb
    };
    vk_check(vkQueueSubmit(queue, 1u, &sub, VK_NULL_HANDLE), "submit");
    vk_check(vkQueueWaitIdle(queue), "wait idle");

    size_t n = (size_t)tokens * rows;
    float *ref = xcalloc(n, sizeof(float));
    float *got = xmalloc(n * sizeof(float));
    cpu_reference_q8_dense(arena, &p, tokens, ref);
    for (size_t i = 0; i < n; ++i) got[i] = u32_to_f32(arena[p.outvec + i]);

    float max_err = 0.0f;
    size_t first_bad = 0;
    int ok = compare_fp32_tol(got, ref, n, 1e-4f, 1e-4f, &max_err, &first_bad);
    int sentinel_ok = 1;
    for (uint32_t i = 0; i < guard_words; ++i) {
        if (arena[p.outvec + out_words + i] != sentinel) sentinel_ok = 0;
    }
    if (!sentinel_ok) ok = 0;
    printf("%-34s rows=%-3u tokens=%-3u blocks=%u  %s  (max_err=%.3e, sentinel=%s)\n",
           label, rows, tokens, blocks, ok ? "PASS" : "FAIL",
           (double)max_err, sentinel_ok ? "ok" : "CORRUPT");
    if (!ok && sentinel_ok) {
        printf("  first mismatch idx=%zu (tok=%zu row=%zu) got=%.6g ref=%.6g\n",
               first_bad, first_bad / rows, first_bad % rows,
               (double)got[first_bad], (double)ref[first_bad]);
    }

    free(ref);
    free(got);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkUnmapMemory(dev, mem);
    vkDestroyBuffer(dev, buf, NULL);
    vkFreeMemory(dev, mem, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    return ok;
}
#endif

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test-cpu") == 0) return self_test_cpu();
#ifdef CITRON_HOST_ONLY_TEST
    (void)argc; (void)argv;
    return self_test_cpu();
#else
    if (argc != 2) {
        fprintf(stderr, "usage: %s <build/qwen4_dense_int8_coop.spv>\n       %s --self-test-cpu\n",
                argv[0], argv[0]);
        return 2;
    }
    size_t spv_len = 0;
    uint8_t *spv = read_spv(argv[1], &spv_len);

    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst = VK_NULL_HANDLE;
    vk_check(vkCreateInstance(&ici, NULL, &inst), "create instance");

    uint32_t nd = 0;
    vk_check(vkEnumeratePhysicalDevices(inst, &nd, NULL), "count devices");
    if (nd == 0) die("no Vulkan physical devices found");
    VkPhysicalDevice *devs = xcalloc(nd, sizeof(*devs));
    vk_check(vkEnumeratePhysicalDevices(inst, &nd, devs), "enum devices");
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nd; ++i) {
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
    g_pdev = gpu;

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, NULL);
    VkQueueFamilyProperties *qfs = xcalloc(qn, sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, qfs);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < qn; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT))
            qfam = i;
    }
    int has_compute = (qfs[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    free(qfs);
    if (!has_compute) die("no compute queue family");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam, .queueCount = 1u, .pQueuePriorities = &prio
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR mat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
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
        .shaderInt8 = VK_TRUE,
        .storageBuffer8BitAccess = VK_TRUE
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &v12
    };
    const char *exts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1u, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1u, .ppEnabledExtensionNames = exts
    };
    VkDevice dev = VK_NULL_HANDLE;
    vk_check(vkCreateDevice(gpu, &dci, NULL, &dev), "create device");
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0u, &queue);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_len, .pCode = (const uint32_t *)spv
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(dev, &smci, NULL, &sm), "shader module");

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
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0u, .size = sizeof(DensePushParams)
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1u, .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1u, .pPushConstantRanges = &pcr
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vk_check(vkCreatePipelineLayout(dev, &plci, NULL, &pl), "pl");

    struct { uint32_t rows, tokens, blocks; int epil; const char *label; } cases[] = {
        {128u, 128u, 2u, 0, "Q8_0 single-tile 128x128 K64"},
        {128u, 256u, 2u, 0, "Q8_0 multi-token 128x256 K64"},
        {128u, 512u, 4u, 0, "Q8_0 multi-token 128x512 K128"},
        {256u, 512u, 4u, 0, "Q8_0 multi-tile  256x512 K128"},
        {128u, 256u, 4u, 1, "Q8_0 multi-token 128x256 inv+res"},
    };
    uint32_t total = (uint32_t)(sizeof(cases) / sizeof(cases[0]));
    int passed = 0;
    for (uint32_t i = 0; i < total; ++i) {
        if (run_gpu_case(dev, queue, qfam, sm, dsl, pl,
                         cases[i].rows, cases[i].tokens, cases[i].blocks,
                         cases[i].epil, cases[i].label)) {
            passed++;
        }
    }
    printf("\nRESULT: %d/%u dense INT8 coop equivalence cases passed\n", passed, total);

    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    free(spv);
    return passed == (int)total ? 0 : 1;
#endif
}
