/* Machine code and statistics of finished compute modules, from the driver, without running them.
 *
 * usage: kernel_code <out dir> < list        each line: <file.spv> <subgroup size, 0: the driver's>
 * Writes <out dir>/<module>.asm and prints one line of JSON per module.
 * Works with a driver on a device that does nothing (drm-shim): nothing is ever submitted.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s: %d\n", #x, r_); exit(1); } } while (0)

static const char *want[] = {
    "VK_KHR_pipeline_executable_properties",
    "VK_KHR_cooperative_matrix",
    "VK_KHR_workgroup_memory_explicit_layout",
};
enum { WANT = sizeof want / sizeof *want };

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 1;
    VkPhysicalDevice pd;
    VkResult r = vkEnumeratePhysicalDevices(inst, &n, &pd);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0) { fprintf(stderr, "no device\n"); return 1; }
    VkPhysicalDeviceDriverProperties drv = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drv};
    vkGetPhysicalDeviceProperties2(pd, &props);
    fprintf(stderr, "device %s, driver %s\n", props.properties.deviceName, drv.driverInfo);

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, NULL);
    VkExtensionProperties *ext = calloc(ne, sizeof *ext);
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, ext);
    for (int i = 0; i < WANT; i++) {
        int found = 0;
        for (uint32_t k = 0; k < ne; k++) found |= !strcmp(ext[k].extensionName, want[i]);
        if (!found) { fprintf(stderr, "the device lacks %s\n", want[i]); return 1; }
    }

    /* Everything the device offers is switched on. */
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR fw = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .pNext = &fw};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fe = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, .pNext = &fc};
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &fe};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12};
    VkPhysicalDeviceFeatures2 f = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    vkGetPhysicalDeviceFeatures2(pd, &f);
    f.features.robustBufferAccess = VK_FALSE;

    uint32_t nq = 0, q = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
    VkQueueFamilyProperties *qf = calloc(nq, sizeof *qf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    while (q < nq && !(qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) q++;
    if (q == nq) { fprintf(stderr, "no compute queue\n"); return 1; }
    float prio = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = q, .queueCount = 1, .pQueuePriorities = &prio};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
                             .enabledExtensionCount = WANT, .ppEnabledExtensionNames = want};
    VkDevice dev;
    CHECK(vkCreateDevice(pd, &di, NULL, &dev));

    VkDescriptorSetLayoutBinding b[8];
    for (uint32_t i = 0; i < 8; i++)
        b[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 8, .pBindings = b};
    VkDescriptorSetLayout dsl;
    CHECK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dsl));
    VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(dev, &pi, NULL, &layout));

#define FN(name) PFN_##name p##name = (PFN_##name)vkGetDeviceProcAddr(dev, #name)
    FN(vkGetPipelineExecutablePropertiesKHR);
    FN(vkGetPipelineExecutableStatisticsKHR);
    FN(vkGetPipelineExecutableInternalRepresentationsKHR);

    char path[4096];
    unsigned size;
    int bad = 0;
    while (scanf("%4095s %u", path, &size) == 2) {
        FILE *in = fopen(path, "rb");
        if (!in) { perror(path); return 1; }
        fseek(in, 0, SEEK_END);
        long bytes = ftell(in);
        rewind(in);
        uint32_t *code = malloc(bytes);
        if (fread(code, 1, bytes, in) != (size_t)bytes) return 1;
        fclose(in);
        const char *name = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;

        VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
        VkShaderModule mod;
        CHECK(vkCreateShaderModule(dev, &mi, NULL, &mod));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = size};
        VkComputePipelineCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = size ? &sg : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"},
            .layout = layout,
        };
        VkPipeline pipe;
        r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe);
        vkDestroyShaderModule(dev, mod, NULL);
        free(code);
        if (r != VK_SUCCESS) { fprintf(stderr, "%s: no pipeline (%d)\n", name, r); bad = 1; continue; }

        VkPipelineInfoKHR info = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipe};
        uint32_t count = 1;
        VkPipelineExecutablePropertiesKHR ep = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
        CHECK(pvkGetPipelineExecutablePropertiesKHR(dev, &info, &count, &ep));
        VkPipelineExecutableInfoKHR ei = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipe};
        uint32_t ns = 0;
        CHECK(pvkGetPipelineExecutableStatisticsKHR(dev, &ei, &ns, NULL));
        VkPipelineExecutableStatisticKHR *st = calloc(ns, sizeof *st);
        for (uint32_t i = 0; i < ns; i++) st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        CHECK(pvkGetPipelineExecutableStatisticsKHR(dev, &ei, &ns, st));
        printf("{\"module\":\"%s\",\"subgroup\":%u", name, ep.subgroupSize);
        for (uint32_t i = 0; i < ns; i++) {
            printf(",\"%s\":", st[i].name);
            switch (st[i].format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: printf("%u", st[i].value.b32); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: printf("%lld", (long long)st[i].value.i64); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: printf("%llu", (unsigned long long)st[i].value.u64); break;
            default: printf("%.6g", st[i].value.f64);
            }
        }
        printf("}\n");
        free(st);

        uint32_t nr = 0;
        CHECK(pvkGetPipelineExecutableInternalRepresentationsKHR(dev, &ei, &nr, NULL));
        VkPipelineExecutableInternalRepresentationKHR *rep = calloc(nr, sizeof *rep);
        for (uint32_t i = 0; i < nr; i++) rep[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        CHECK(pvkGetPipelineExecutableInternalRepresentationsKHR(dev, &ei, &nr, rep));
        for (uint32_t i = 0; i < nr; i++) rep[i].pData = malloc(rep[i].dataSize + 1);
        CHECK(pvkGetPipelineExecutableInternalRepresentationsKHR(dev, &ei, &nr, rep));
        int found = 0;
        for (uint32_t i = 0; i < nr; i++) {
            /* Only the machine code; the texts before it are long and change with every driver. */
            if (rep[i].isText && strstr(rep[i].name, "ssembly")) {
                char out[8192];
                snprintf(out, sizeof out, "%s/%s.asm", argv[1], name);
                FILE *o = fopen(out, "wb");
                if (!o) { perror(out); return 1; }
                fwrite(rep[i].pData, 1, strnlen(rep[i].pData, rep[i].dataSize), o);
                fclose(o);
                found = 1;
            }
            free(rep[i].pData);
        }
        if (!found) { fprintf(stderr, "%s: the driver shows no machine code\n", name); bad = 1; }
        free(rep);
        vkDestroyPipeline(dev, pipe, NULL);
    }
    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return bad;
}
