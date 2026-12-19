#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(VkResult r, const char *what) {
    if (r != VK_SUCCESS) { fprintf(stderr, "%s: VkResult %d\n", what, r); exit(1); }
}
int main(void) {
    VkApplicationInfo app = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance instance;
    check(vkCreateInstance(&ci,NULL,&instance),"create instance");
    uint32_t n=0;
    check(vkEnumeratePhysicalDevices(instance,&n,NULL),"count devices");
    VkPhysicalDevice *devices=calloc(n,sizeof(*devices));
    if (!devices) return 1;
    check(vkEnumeratePhysicalDevices(instance,&n,devices),"enumerate devices");
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR query=(PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(instance,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!query) { fprintf(stderr,"KHR query unavailable\n"); return 1; }
    unsigned found=0;
    for(uint32_t i=0;i<n;i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i],&p);
        if(p.vendorID!=0x1002 || p.deviceID!=0x7550 || p.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
        found++;
        printf("device=%s index=%u\n",p.deviceName,i);
        uint32_t e=0;
        check(vkEnumerateDeviceExtensionProperties(devices[i],NULL,&e,NULL),"count extensions");
        VkExtensionProperties *ext=calloc(e,sizeof(*ext));
        if(!ext) return 1;
        check(vkEnumerateDeviceExtensionProperties(devices[i],NULL,&e,ext),"extensions");
        int khr=0, fp8=0;
        for(uint32_t j=0;j<e;j++) { khr |= !strcmp(ext[j].extensionName,"VK_KHR_cooperative_matrix"); fp8 |= !strcmp(ext[j].extensionName,"VK_EXT_shader_float8"); }
        free(ext);
        printf("KHR_matrix=%d EXT_float8=%d\n",khr,fp8);
        if(!khr) continue;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan13Features v13={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,.pNext=&matrix};
        VkPhysicalDeviceVulkan12Features v12={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,.pNext=&v13};
        VkPhysicalDeviceFeatures2 f={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&v12};
        vkGetPhysicalDeviceFeatures2(devices[i],&f);
        printf("matrix=%u shaderInt8=%u storage8=%u subgroupControl=%u\n",matrix.cooperativeMatrix,v12.shaderInt8,v12.storageBuffer8BitAccess,v13.subgroupSizeControl);
        uint32_t count=0;
        check(query(devices[i],&count,NULL),"count matrix tuples");
        printf("tuple_count=%u\n",count);
        if(!count) continue;
        VkCooperativeMatrixPropertiesKHR *a=calloc(count,sizeof(*a));
        if(!a) return 1;
        for(uint32_t j=0;j<count;j++) a[j].sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        check(query(devices[i],&count,a),"matrix tuples");
        for(uint32_t j=0;j<count;j++) {
            VkCooperativeMatrixPropertiesKHR t=a[j];
            printf("M=%u N=%u K=%u A=%d B=%d C=%d R=%d scope=%d saturating=%u\n",t.MSize,t.NSize,t.KSize,t.AType,t.BType,t.CType,t.ResultType,t.scope,t.saturatingAccumulation);
            if(t.AType==VK_COMPONENT_TYPE_SINT8_KHR && t.BType==VK_COMPONENT_TYPE_SINT8_KHR && t.CType==VK_COMPONENT_TYPE_SINT32_KHR && t.ResultType==VK_COMPONENT_TYPE_SINT32_KHR && t.scope==VK_SCOPE_SUBGROUP_KHR && !t.saturatingAccumulation) puts("SIGNED_INT8_INT32_SUBGROUP_TUPLE");
        }
        free(a);
    }
    free(devices); vkDestroyInstance(instance,NULL);
    if(!found) {fprintf(stderr,"RX 9070 device ID 7550 not found\n"); return 2;}
    return 0;
}
