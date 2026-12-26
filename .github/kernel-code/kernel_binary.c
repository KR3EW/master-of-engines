/* Does the driver take machine code that it did not make itself, through VK_EXT_shader_object?
 *
 * usage: kernel_binary full    <layout> <out dir> <file.spv> <mark32.bin> <long32.bin> <mark64.bin> [<same kernel, other assembler>]
 *        kernel_binary foreign <layout of the other driver> <dir with its binaries> <file.spv>
 *        kernel_binary arrive  <layout> <out dir> <file.spv> <expected.txt> [<own code> <vector registers> <shared bytes> <lanes a workgroup>]
 *                              what a kernel finds in its registers when it starts
 *        kernel_binary broken  <layout> <file.spv>      a wrong length under a right checksum
 *
 * Works with a driver on a device that does nothing (drm-shim): commands are recorded, never
 * submitted. What is shown is that our code lies in the memory of the device and that the
 * commands start it with our registers, not that a chip runs it.
 *
 * What this driver hands out for a compute kernel, all numbers little endian:
 *   16 bytes  identity of the build of the driver (shaderBinaryUUID)
 *    4 bytes  number of dynamic offsets (gone in the version after 26.3)
 *    4 bytes  1: a kernel follows
 *   32 bytes  BLAKE3 of the kernel record
 *    4 bytes  length of the kernel record
 *   the kernel record: a fixed header (kind, register settings, facts about the kernel, its own
 *   length, lengths of the parts), then statistics, machine code and texts one after the other.
 * Where the numbers of the header lie changes with the driver: kernel_layout.py asks its headers.
 */
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <vulkan/vulkan.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

/* ---------------------------------------------------------------- results */

static int failed;
static const char *module_name = "";

static int must(int ok, const char *what, const char *fmt, ...) {
    printf("%s\t%s\t%s\t", ok ? "OK" : "FAIL", module_name, what);
    va_list a;
    va_start(a, fmt);
    vprintf(fmt, a);
    va_end(a);
    printf("\n");
    fflush(stdout);
    failed |= !ok;
    return ok;
}

static void note(const char *what, const char *fmt, ...) {
    printf("NOTE\t%s\t%s\t", module_name, what);
    va_list a;
    va_start(a, fmt);
    vprintf(fmt, a);
    va_end(a);
    printf("\n");
    fflush(stdout);
}

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { printf("FAIL\t%s\t%s\treturned %d\n", module_name, #x, r_); exit(1); } } while (0)

/* ---------------------------------------------------------------- BLAKE3, plain hash of 32 bytes, from its specification */

static const u32 IV[8] = {0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19};
enum { CHUNK_START = 1, CHUNK_END = 2, PARENT = 4, ROOT = 8 };

static u32 ror(u32 x, int n) { return x >> n | x << (32 - n); }

static void mix(u32 *v, int a, int b, int c, int d, u32 x, u32 y) {
    v[a] += v[b] + x, v[d] = ror(v[d] ^ v[a], 16), v[c] += v[d], v[b] = ror(v[b] ^ v[c], 12);
    v[a] += v[b] + y, v[d] = ror(v[d] ^ v[a], 8), v[c] += v[d], v[b] = ror(v[b] ^ v[c], 7);
}

static void compress(const u32 cv[8], const u8 block[64], u64 counter, u32 len, u32 flags, u32 out[8]) {
    static const u8 order[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    u32 m[16], n[16], v[16];
    memcpy(m, block, 64);
    memcpy(v, cv, 32);
    memcpy(v + 8, IV, 16);
    v[12] = (u32)counter, v[13] = (u32)(counter >> 32), v[14] = len, v[15] = flags;
    for (int r = 0; r < 7; r++) {
        for (int i = 0; i < 4; i++) mix(v, i, 4 + i, 8 + i, 12 + i, m[2 * i], m[2 * i + 1]);
        for (int i = 0; i < 4; i++) mix(v, i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4, m[8 + 2 * i], m[9 + 2 * i]);
        for (int i = 0; i < 16; i++) n[i] = m[order[i]];
        memcpy(m, n, 64);
    }
    for (int i = 0; i < 8; i++) out[i] = v[i] ^ v[i + 8];
}

static void blake3_tree(const u8 *p, size_t n, u64 chunk, u32 root, u32 out[8]) {
    if (n <= 1024) {
        memcpy(out, IV, 32);
        size_t at = 0;
        do {
            u8 block[64] = {0};
            size_t len = n - at < 64 ? n - at : 64;
            memcpy(block, p + at, len);
            int last = at + len == n;
            u32 flags = (at == 0 ? CHUNK_START : 0) | (last ? CHUNK_END | root : 0);
            compress(out, block, chunk, (u32)len, flags, out);
            at += len;
            if (last) return;
        } while (1);
    }
    size_t left = 1024;
    while (left * 2 < n) left *= 2;
    u32 pair[16];
    blake3_tree(p, left, chunk, 0, pair);
    blake3_tree(p + left, n - left, chunk + left / 1024, 0, pair + 8);
    compress(IV, (const u8 *)pair, 0, 64, PARENT | root, out);
}

static void blake3(const u8 *p, size_t n, u8 out[32]) {
    u32 h[8];
    blake3_tree(p, n, 0, ROOT, h);
    memcpy(out, h, 32);
}

/* ---------------------------------------------------------------- the record */

static struct { char name[32]; u32 value; } layout[64];
static int layouts;

static int where(const char *name) {
    for (int i = 0; i < layouts; i++)
        if (!strcmp(layout[i].name, name)) return (int)layout[i].value;
    return -1;
}

static void read_layout(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    while (layouts < 64 && fscanf(f, "%31s %u", layout[layouts].name, &layout[layouts].value) == 2) layouts++;
    fclose(f);
    if (where("header") < 0) { fprintf(stderr, "%s: no layout\n", path); exit(1); }
}

/* Where the kernel record begins; its checksum and its length lie right before it. */
static size_t START = 60;
#define LENGTH (START - 4)
#define HASH (START - 36)
#define FOLLOWS (START - 40)

typedef struct { u8 *p; size_t n; } Bytes;

static u32 get(const u8 *p, size_t at) { u32 v; memcpy(&v, p + at, 4); return v; }
static void put(u8 *p, size_t at, u32 v) { memcpy(p + at, &v, 4); }
static u32 field(Bytes b, const char *name) { return get(b.p + START, where(name)); }
static void set(Bytes b, const char *name, u32 v) { put(b.p + START, where(name), v); }
static u8 *code_of(Bytes b) { return b.p + START + where("header") + field(b, "stats_size"); }

/* With or without the number of dynamic offsets: the length before the record decides. */
static int find_start(Bytes b) {
    for (START = 60; START >= 56; START -= 4)
        if (b.n > START && get(b.p, FOLLOWS) == 1 && get(b.p, LENGTH) == b.n - START) return 1;
    START = 60;
    return 0;
}

/* Lines of 128 bytes fetched ahead: the code and three lines of 64 bytes, as much as the driver
 * keeps free behind a kernel. More could run into memory that is not there. */
static u32 fetched(u32 run) {
    u32 n = (run + 3 * 64 + 127) / 128;
    return n < 63 ? n : 63;
}

static void seal(Bytes b) {
    put(b.p, LENGTH, (u32)(b.n - START));
    blake3(b.p + START, b.n - START, b.p + HASH);
}

/* The sums that hold in a record this layout fits. The gate before anything is written. */
static const char *fits(Bytes b) {
    size_t head = where("header");
    if (b.n < START + head) return "shorter than its header";
    if (get(b.p, FOLLOWS) != 1) return "no kernel in it";
    if (get(b.p, LENGTH) != b.n - START) return "length outside";
    if (field(b, "type") != (u32)where("legacy")) return "another kind";
    if (field(b, "total_size") != b.n - START) return "length inside";
    static const char *part[] = {"code_size", "ir_size", "disasm_size", "stats_size", "debug_info_size", "symbols_size"};
    u64 sum = head;
    for (int i = 0; i < 6; i++) if (where(part[i]) >= 0) sum += field(b, part[i]);
    if (sum != b.n - START) return "sum of the parts";
    u32 code = field(b, "code_size"), run = field(b, "exec_size");
    if (code % 4 || run % 4 || !run || run > code) return "length of the code";
    const u8 *c = code_of(b);
    if (get(c, run - 4) != 0xbfb00000) return "no end of the program where it should be";
    for (u32 i = run; i < code; i += 4) if (get(c, i) != 0xbf9f0000) return "something else behind the end";
    u8 wave = b.p[START + where("wave_size")];
    if (wave != 32 && wave != 64) return "lanes";
    u32 v = field(b, "num_vgprs");
    if (!v || v > 256 || (field(b, "rsrc1") & 63) != (v - 1) / (wave == 32 ? 8 : 4)) return "vector registers";
    u32 lds = field(b, "lds_size");
    if (lds > 65536 || (field(b, "rsrc2") >> 15 & 511) != (lds + 1023) / 1024 * 2) return "workgroup memory";
    if ((field(b, "rsrc3") >> 4 & 63) != fetched(run)) return "instructions fetched ahead";
    if (field(b, "scratch_bytes_per_wave") || field(b, "rsrc2") & 1) return "memory for spilled registers";
    return NULL;
}

typedef struct { const char *name; Bytes code; u32 vgprs, lds, wave; } Own;

/* A record for our code: the header of the stand-in, our lengths and registers. */
static Bytes build(Bytes from, Own k) {
    enum { TAIL = 5 };
    size_t head = where("header"), run = k.code.n, code = run + 4 * TAIL;
    Bytes b = {calloc(1, START + head + code), START + head + code};
    memcpy(b.p, from.p, START + head);
    set(b, "code_size", (u32)code), set(b, "exec_size", (u32)run);
    set(b, "stats_size", 0), set(b, "ir_size", 0), set(b, "disasm_size", 0), set(b, "debug_info_size", 0);
    if (where("symbols_size") >= 0) set(b, "symbols_size", 0);
    set(b, "total_size", (u32)(head + code));
    set(b, "num_vgprs", k.vgprs), set(b, "lds_size", k.lds);
    b.p[START + where("wave_size")] = (u8)k.wave;
    set(b, "rsrc1", (field(b, "rsrc1") & ~63u) | (k.vgprs - 1) / (k.wave == 32 ? 8 : 4));
    set(b, "rsrc2", (field(b, "rsrc2") & ~(511u << 15)) | ((k.lds + 1023) / 1024 * 2) << 15);
    set(b, "rsrc3", (field(b, "rsrc3") & ~(63u << 4)) | fetched((u32)run) << 4);
    memcpy(code_of(b), k.code.p, run);
    for (int i = 0; i < TAIL; i++) put(code_of(b), run + 4 * i, 0xbf9f0000);
    seal(b);
    return b;
}

static Bytes copy(Bytes a) {
    Bytes b = {malloc(a.n), a.n};
    memcpy(b.p, a.p, a.n);
    return b;
}

static Bytes load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    Bytes b = {NULL, (size_t)ftell(f)};
    rewind(f);
    b.p = aligned_alloc(16, (b.n + 31) & ~(size_t)15);
    if (fread(b.p, 1, b.n, f) != b.n) exit(1);
    fclose(f);
    return b;
}

static void save(const char *dir, const char *name, const u8 *p, size_t n) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite(p, 1, n, f);
    fclose(f);
}

/* ---------------------------------------------------------------- the memory the device shares with us */

typedef struct { u8 *from, *to; } Region;

static int regions(Region *out, int max) {
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return 0;
    char line[4352];
    int n = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long long a, b;
        char mode[8];
        if (sscanf(line, "%llx-%llx %7s", &a, &b, mode) != 3) continue;
        if (mode[0] != 'r' || mode[3] != 's' || !strstr(line, "shim mem") || b - a > (1ull << 30)) continue;
        if (n < max) out[n++] = (Region){(u8 *)(uintptr_t)a, (u8 *)(uintptr_t)b};
    }
    fclose(f);
    return n;
}

static Region area[4096];

/* ---------------------------------------------------------------- from an address of the device to our memory
 *
 * Two blocks of memory can lie side by side in our address space and far apart in that of the
 * device, so distances prove nothing across blocks. The driver tells the kernel which block it
 * puts at which address, and maps blocks for itself. Both calls come by here on their way. */

typedef struct { u32 block; u64 at, offset, size; } Placed;
typedef struct { u32 block; u64 token; u8 *p; size_t n; } Mapped;
static Placed placed[65536];
static Mapped mapped[65536];
static u32 n_placed, n_mapped;

static void *next(const char *name) {
#ifdef MOCK
    extern void *mock_next(const char *);
    return mock_next(name);
#else
    void *f = dlsym(RTLD_NEXT, name);
    if (!f) { fprintf(stderr, "no %s behind ours\n", name); _Exit(3); }
    return f;
#endif
}

int ioctl(int fd, unsigned long request, ...) {
    static int (*real)(int, unsigned long, ...);
    if (!real) real = (int (*)(int, unsigned long, ...))next("ioctl");
    va_list a;
    va_start(a, request);
    u8 *arg = va_arg(a, u8 *);
    va_end(a);
    u32 what = request & 0xffff, block = 0;
    if (what == 0x6441) block = get(arg, 0); /* place in the file to map a block from; the answer overwrites the block */
    int r = real(fd, request, arg);
    if (r) return r;
    if (what == 0x6441) {
        u32 i = __atomic_fetch_add(&n_mapped, 1, __ATOMIC_SEQ_CST);
        if (i < 65536) mapped[i].block = block, memcpy(&mapped[i].token, arg, 8);
    } else if (what == 0x6448 && (get(arg, 8) == 1 || get(arg, 8) == 4)) { /* put a block at an address */
        u32 i = __atomic_fetch_add(&n_placed, 1, __ATOMIC_SEQ_CST);
        if (i < 65536) placed[i].block = get(arg, 0), memcpy(&placed[i].at, arg + 16, 24);
    }
    return r;
}

static void *map_with(const char *name, void *at, size_t n, int prot, int flags, int fd, off_t offset) {
    void *(*real)(void *, size_t, int, int, int, off_t) = (void *(*)(void *, size_t, int, int, int, off_t))next(name);
    void *p = real(at, n, prot, flags, fd, offset);
    if (p != MAP_FAILED && fd >= 0)
        for (u32 i = n_mapped < 65536 ? n_mapped : 65536; i-- > 0;)
            if (mapped[i].token == (u64)offset) { mapped[i].p = p, mapped[i].n = n; break; }
    return p;
}

void *mmap(void *at, size_t n, int prot, int flags, int fd, off_t offset) { return map_with("mmap", at, n, prot, flags, fd, offset); }
#ifdef __linux__
void *mmap64(void *at, size_t n, int prot, int flags, int fd, off_t offset) { return map_with("mmap64", at, n, prot, flags, fd, offset); }
#endif

/* Our view of `n` bytes at an address of the device, of which the commands give 40 bits. */
static u8 *look(u64 address, int bits, size_t n, u32 *block, u64 *offset) {
    for (u32 i = n_placed < 65536 ? n_placed : 65536; i-- > 0;) {
        u64 d = (address - placed[i].at) & ((1ull << bits) - 1);
        if (d >= placed[i].size) continue;
        *block = placed[i].block, *offset = placed[i].offset + d;
        for (u32 k = n_mapped < 65536 ? n_mapped : 65536; k-- > 0;)
            if (mapped[k].block == *block && mapped[k].p && *offset + n <= mapped[k].n) return mapped[k].p + *offset;
        return NULL;
    }
    return NULL;
}

static u8 *view(u64 address, size_t n, u32 *block, u64 *offset) { return look(address, 40, n, block, offset); }

/* Address of the bytes in memory of the device; *count: how often they are there. */
static u8 *find(const u8 *what, size_t n, int *count, Region *in) {
    u8 *found = NULL;
    *count = 0;
    int m = regions(area, 4096);
    for (int i = 0; i < m; i++)
        for (u8 *p = area[i].from; (size_t)(area[i].to - p) >= n; p += 4) {
            p = memmem(p, (size_t)(area[i].to - p), what, n);
            if (!p) break;
            found = p, *in = area[i], ++*count;
        }
    return found;
}

typedef struct { u32 lo, rsrc1, rsrc2, rsrc3, start, user[16], threads[3]; int seen; } Commands;

/* The last start of X x 5 x 3 workgroups in the recorded commands and the registers set before it. */
static Commands commands(u32 x) {
    Commands out = {0};
    int m = regions(area, 4096);
    for (int i = 0; i < m; i++) {
        const u32 *w = (const u32 *)area[i].from;
        size_t n = (size_t)(area[i].to - area[i].from) / 4;
        for (size_t k = 0; k + 5 <= n; k++) {
            if ((w[k] & 0xffffff00) != 0xc0031500 || w[k + 1] != x || w[k + 2] != 5 || w[k + 3] != 3) continue;
            Commands c = {.start = w[k + 4], .seen = out.seen + 1};
            for (size_t j = k > 4096 ? k - 4096 : 0; j + 2 < k; j++) {
                if ((w[j] & 0xc000ff00) != 0xc0007600) continue;
                u32 count = w[j] >> 16 & 0x3fff, reg = w[j + 1] & 0xffff;
                for (u32 r = 0; r < count && j + 2 + r < k; r++) {
                    u32 v = w[j + 2 + r];
                    u32 at = 0xb000 + 4 * (reg + r);
                    if (at >= 0xb900 && at < 0xb940) c.user[(at - 0xb900) / 4] = v;
                    if (at >= 0xb81c && at < 0xb828) c.threads[(at - 0xb81c) / 4] = v;
                    switch (at) {
                    case 0xb830: c.lo = v; break;
                    case 0xb848: c.rsrc1 = v; break;
                    case 0xb84c: c.rsrc2 = v; break;
                    case 0xb8a0: c.rsrc3 = v; break;
                    }
                }
            }
            out = c;
        }
    }
    return out;
}

/* ---------------------------------------------------------------- Vulkan */

static VkDevice dev;
static VkDescriptorSetLayout sets;
static VkPipelineLayout pipes;
static VkDescriptorSet descriptors;
static VkCommandPool pool;
static PFN_vkCreateShadersEXT create;
static PFN_vkDestroyShaderEXT destroy;
static PFN_vkGetShaderBinaryDataEXT data_of;
static PFN_vkCmdBindShadersEXT bind_shaders;
static u8 identity[16];
static VkPhysicalDevice chip;

/* As many as the engine binds. */
enum { BINDINGS = 6 };

static void open_device(void) {
    static const char *want[] = {"VK_EXT_shader_object", "VK_KHR_cooperative_matrix", "VK_KHR_workgroup_memory_explicit_layout"};
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    CHECK(vkCreateInstance(&ici, NULL, &inst));
    u32 n = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkResult r = vkEnumeratePhysicalDevices(inst, &n, &pd);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0) { printf("FAIL\t\tdevice\tnone\n"); exit(1); }
    chip = pd;
    VkPhysicalDeviceShaderObjectPropertiesEXT so = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT};
    VkPhysicalDeviceDriverProperties drv = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, .pNext = &so};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drv};
    vkGetPhysicalDeviceProperties2(pd, &props);
    memcpy(identity, so.shaderBinaryUUID, 16);
    char hex[33];
    for (int i = 0; i < 16; i++) snprintf(hex + 2 * i, 3, "%02x", identity[i]);
    note("device", "%s | %s | identity %s version %u", props.properties.deviceName, drv.driverInfo, hex, so.shaderBinaryVersion);

    VkPhysicalDeviceShaderObjectFeaturesEXT fs = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR fw = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR, .pNext = &fs};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .pNext = &fw};
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &fc};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12};
    VkPhysicalDeviceFeatures2 f = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    vkGetPhysicalDeviceFeatures2(pd, &f);
    f.features.robustBufferAccess = VK_FALSE;
    if (!must(fs.shaderObject, "shader objects offered", "%u", fs.shaderObject)) exit(1);

    u32 nq = 0, q = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
    VkQueueFamilyProperties *qf = calloc(nq, sizeof *qf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    while (q < nq && !(qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) q++;
    if (q == nq) exit(1);
    float prio = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = q, .queueCount = 1, .pQueuePriorities = &prio};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
                             .enabledExtensionCount = 3, .ppEnabledExtensionNames = want};
    CHECK(vkCreateDevice(pd, &di, NULL, &dev));
    create = (PFN_vkCreateShadersEXT)vkGetDeviceProcAddr(dev, "vkCreateShadersEXT");
    destroy = (PFN_vkDestroyShaderEXT)vkGetDeviceProcAddr(dev, "vkDestroyShaderEXT");
    data_of = (PFN_vkGetShaderBinaryDataEXT)vkGetDeviceProcAddr(dev, "vkGetShaderBinaryDataEXT");
    bind_shaders = (PFN_vkCmdBindShadersEXT)vkGetDeviceProcAddr(dev, "vkCmdBindShadersEXT");

    VkDescriptorSetLayoutBinding b[BINDINGS];
    for (u32 i = 0; i < BINDINGS; i++)
        b[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = BINDINGS, .pBindings = b};
    CHECK(vkCreateDescriptorSetLayout(dev, &li, NULL, &sets));
    VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sets, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
    CHECK(vkCreatePipelineLayout(dev, &pi, NULL, &pipes));
    VkDescriptorPoolSize ps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = BINDINGS};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    VkDescriptorPool dpool;
    CHECK(vkCreateDescriptorPool(dev, &dp, NULL, &dpool));
    VkDescriptorSetAllocateInfo da = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &sets};
    CHECK(vkAllocateDescriptorSets(dev, &da, &descriptors));
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = q};
    CHECK(vkCreateCommandPool(dev, &cp, NULL, &pool));
}

static VkResult shader(Bytes code, VkShaderCodeTypeEXT type, VkShaderEXT *out) {
    static const VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 32};
    VkShaderCreateInfoEXT ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT, .pNext = type == VK_SHADER_CODE_TYPE_SPIRV_EXT ? &sg : NULL,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT, .codeType = type, .codeSize = code.n, .pCode = code.p, .pName = "main",
        .setLayoutCount = 1, .pSetLayouts = &sets, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
    };
    *out = VK_NULL_HANDLE;
    return create(dev, 1, &ci, NULL, out);
}

static Bytes binary(VkShaderEXT s) {
    size_t n = 0;
    CHECK(data_of(dev, s, &n, NULL));
    Bytes b = {aligned_alloc(16, (n + 31) & ~(size_t)15), n};
    CHECK(data_of(dev, s, &n, b.p));
    return b;
}

static int same(Bytes a, Bytes b) { return a.n == b.n && !memcmp(a.p, b.p, a.n); }

enum { PUSH = 0x50430000, MARK = 0x42554600 };

static Commands record(VkShaderEXT s, u32 x) {
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer c;
    CHECK(vkAllocateCommandBuffers(dev, &ai, &c));
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c, &bi));
    VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
    bind_shaders(c, 1, &stage, &s);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipes, 0, 1, &descriptors, 0, NULL);
    u32 push[16];
    for (u32 i = 0; i < 16; i++) push[i] = PUSH + i;
    vkCmdPushConstants(c, pipes, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, push);
    vkCmdDispatch(c, x, 5, 3);
    CHECK(vkEndCommandBuffer(c));
    return commands(x);
}

/* Loads the record and shows that the device memory and the commands are ours. */
static void prove(const char *name, Bytes b, u32 x) {
    char what[96];
    VkShaderEXT s;
    VkResult r = shader(b, VK_SHADER_CODE_TYPE_BINARY_EXT, &s);
    snprintf(what, sizeof what, "%s: taken", name);
    if (!must(r == VK_SUCCESS && s, what, "result %d, %u bytes of code", r, field(b, "code_size"))) return;
    Bytes back = binary(s);
    snprintf(what, sizeof what, "%s: handed back unchanged", name);
    must(same(b, back), what, "%zu and %zu bytes", b.n, back.n);
    int count;
    Region in = {0};
    u8 *at = find(code_of(b), field(b, "code_size"), &count, &in);
    snprintf(what, sizeof what, "%s: code in device memory", name);
    must(at != NULL, what, "%d times", count);
    Commands c = record(s, x);
    snprintf(what, sizeof what, "%s: registers in the commands", name);
    must(c.seen && c.rsrc1 == field(b, "rsrc1") && c.rsrc2 == field(b, "rsrc2") && c.rsrc3 == field(b, "rsrc3"), what,
         "starts %d, %08x %08x %08x, asked %08x %08x %08x", c.seen, c.rsrc1, c.rsrc2, c.rsrc3, field(b, "rsrc1"), field(b, "rsrc2"), field(b, "rsrc3"));
    snprintf(what, sizeof what, "%s: lanes in the start", name);
    u8 wave = b.p[START + where("wave_size")];
    must(c.seen && (c.start >> 15 & 1) == (wave == 32), what, "%u lanes, start word %08x", wave, c.start);
    snprintf(what, sizeof what, "%s: the start points at our code", name);
    u32 block = 0;
    u64 offset = 0;
    u8 *run = c.seen ? view((u64)c.lo << 8, field(b, "code_size"), &block, &offset) : NULL;
    must(run && !memcmp(run, code_of(b), field(b, "code_size")), what, "%s, block %u at byte %llu", run ? "read there" : "address unknown", block, (unsigned long long)offset);
    note(what, "%s the place the search found", run && run == at ? "the same as" : "not");
}

static int refused(VkResult r, VkShaderEXT s) { return r == VK_INCOMPATIBLE_SHADER_BINARY_EXT && s == VK_NULL_HANDLE; }

static void refuse(const char *name, Bytes b) {
    VkShaderEXT s;
    VkResult r = shader(b, VK_SHADER_CODE_TYPE_BINARY_EXT, &s);
    must(refused(r, s), name, "result %d, handle %s", r, s ? "set" : "empty");
}

static void user(Bytes b) {
    static const char *what[] = {"user_set0", "user_push", "user_inline_push", "user_grid"};
    char text[256] = "";
    for (int i = 0; i < 4; i++) {
        int at = where(what[i]);
        if (at >= 0) snprintf(text + strlen(text), sizeof text - strlen(text), "%s s%d x%d  ", what[i] + 5, (int8_t)b.p[START + at], b.p[START + at + 1]);
    }
    /* Which words of the push constants lie in registers, lowest first. */
    note("user registers", "%d in all, %swords of the push constants %04x", field(b, "rsrc2") >> 1 & 31, text, where("inline_mask") >= 0 ? field(b, "inline_mask") : 0);
}

static int full(char **a, int n) {
    read_layout(a[0]);
    const char *out = a[1];
    open_device();
    module_name = strrchr(a[2], '/') ? strrchr(a[2], '/') + 1 : a[2];
    Bytes spv = load(a[2]);
    VkShaderEXT made;
    CHECK(shader(spv, VK_SHADER_CODE_TYPE_SPIRV_EXT, &made));
    Bytes own = binary(made);
    save(out, "driver.bin", own.p, own.n);
    must(!memcmp(own.p, identity, 16), "identity leads the binary", "16 bytes");
    must(find_start(own), "start of the record", "byte %zu", START);
    const char *bad = fits(own);
    if (!must(!bad, "layout fits the driver's kernel", "%s", bad ? bad : "all sums")) return 1;
    u8 hash[32];
    blake3(own.p + START, own.n - START, hash);
    if (!must(!memcmp(hash, own.p + HASH, 32), "checksum computed by us", "over %zu bytes", own.n - START)) return 1;
    note("stand-in", "code %u, run %u, vgprs %u, lds %u, lanes %u, workgroup %u, scratch %u, whole WGP %u", field(own, "code_size"), field(own, "exec_size"),
         field(own, "num_vgprs"), field(own, "lds_size"), own.p[START + where("wave_size")], field(own, "workgroup_size"), field(own, "scratch_bytes_per_wave"), own.p[START + where("wgp_mode")]);
    user(own);
    save(out, "driver.code", code_of(own), field(own, "exec_size"));

    /* The kernel the driver made itself, as the point of reference. */
    int count;
    Region in = {0};
    u8 *at = find(code_of(own), field(own, "code_size"), &count, &in);
    must(at != NULL, "stand-in: code in device memory", "%d times", count);
    Commands c = record(made, 101);
    must(c.seen && c.rsrc1 == field(own, "rsrc1") && c.rsrc2 == field(own, "rsrc2") && c.rsrc3 == field(own, "rsrc3"), "stand-in: registers in the commands",
         "starts %d, %08x %08x %08x", c.seen, c.rsrc1, c.rsrc2, c.rsrc3);
    u32 block = 0;
    u64 offset = 0;
    u8 *run = c.seen ? view((u64)c.lo << 8, field(own, "code_size"), &block, &offset) : NULL;
    must(run && !memcmp(run, code_of(own), field(own, "code_size")), "stand-in: the start points at its code", "block %u at byte %llu", block, (unsigned long long)offset);

    /* 1. Unchanged. */
    prove("1 unchanged", own, 103);

    /* 2. Our code in the same length: end marks fill the rest. */
    Own mark = {"mark32", load(a[3]), 64, 0, 32};
    Bytes swap = copy(own);
    u32 size = field(own, "code_size");
    for (u32 i = 0; i < size; i += 4) put(code_of(swap), i, 0xbf9f0000);
    memcpy(code_of(swap), mark.code.p, mark.code.n);
    refuse("2 same length, old checksum: refused", swap);
    seal(swap);
    prove("2 same length", swap, 107);

    /* 3. Other lengths, registers, workgroup memory and lanes. */
    Own other[] = {mark, {"long32", load(a[4]), 240, 36864, 32}, {"mark64", load(a[5]), 128, 0, 64}};
    for (int i = 0; i < 3; i++) {
        char name[64], file[64];
        Bytes b = build(own, other[i]);
        snprintf(name, sizeof name, "3 %s", other[i].name);
        bad = fits(b);
        must(!bad, name, "record %s", bad ? bad : "sound");
        prove(name, b, 109 + 4 * i);
        snprintf(file, sizeof file, "%s.bin", other[i].name);
        save(out, file, b.p, b.n);
    }
    /* 4. The same kernel through text and another assembler. */
    if (n > 6) {
        Own again = {"again", load(a[6]), field(own, "num_vgprs"), field(own, "lds_size"), own.p[START + where("wave_size")]};
        must(again.code.n == field(own, "exec_size"), "4 again: length", "%zu and %u bytes", again.code.n, field(own, "exec_size"));
        prove("4 again", build(own, again), 127);
    }

    /* What has to be turned away. */
    Bytes b = copy(swap);
    b.p[0] ^= 1;
    refuse("5 other identity: refused", b);
    b = copy(swap);
    b.n -= 4;
    refuse("5 cut short: refused", b);
    b = copy(swap);
    set(b, "total_size", field(b, "total_size") + 4);
    blake3(b.p + START, b.n - START, b.p + HASH);
    refuse("5 wrong length inside: refused", b);
    b = copy(swap);
    code_of(b)[8] ^= 1;
    refuse("5 one bit of the code: refused", b);

    /* Whether the driver looks at what the code says. It should not surprise anybody if not. */
    b = copy(swap);
    for (u32 i = 0; i < size; i += 4) put(code_of(b), i, 0xffffffff);
    seal(b);
    VkShaderEXT s;
    bad = fits(b);
    must(bad != NULL, "6 code without meaning: stopped by our own check", "%s", bad ? bad : "NOT STOPPED");
    note("code without meaning", "result %d: the driver does not read the code", shader(b, VK_SHADER_CODE_TYPE_BINARY_EXT, &s));
    b = build(own, mark);
    set(b, "num_vgprs", 4000), set(b, "rsrc1", field(b, "rsrc1") | 63);
    seal(b);
    bad = fits(b);
    must(bad != NULL, "6 registers out of range: stopped by our own check", "%s", bad ? bad : "NOT STOPPED");
    note("registers out of range", "result %d: nor the numbers", shader(b, VK_SHADER_CODE_TYPE_BINARY_EXT, &s));
    return failed;
}

/* Binaries of another driver: refused, and the kernel is still there as SPIR-V. */
static int foreign(char **a) {
    read_layout(a[0]);
    open_device();
    module_name = strrchr(a[2], '/') ? strrchr(a[2], '/') + 1 : a[2];
    static const char *file[] = {"driver.bin", "mark32.bin", "long32.bin", "mark64.bin"};
    for (int i = 0; i < 4; i++) {
        char path[4096], what[64];
        snprintf(path, sizeof path, "%s/%s", a[1], file[i]);
        snprintf(what, sizeof what, "%s of the other driver: refused", file[i]);
        refuse(what, load(path));
    }
    VkShaderEXT made;
    VkResult r = shader(load(a[2]), VK_SHADER_CODE_TYPE_SPIRV_EXT, &made);
    if (!must(r == VK_SUCCESS && made, "back to SPIR-V after the refusal", "result %d", r)) return 1;
    Commands c = record(made, 131);
    must(c.seen > 0, "and it can be started", "starts %d", c.seen);
    Bytes mine = binary(made);
    note("start of the record", "%s, byte %zu", find_start(mine) ? "found" : "NOT FOUND", START);
    const char *bad = fits(mine);
    note("the other driver's layout on this driver's kernel", "%s", bad ? bad : "fits");
    return failed;
}

/* ---------------------------------------------------------------- what a kernel finds when it starts */

static u32 size_of(u32 binding) { return 4096 + 256 * binding; }

/* A buffer of its own size with its own mark behind every binding. */
static void bind_buffers(void) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(chip, &mp);
    for (u32 i = 0; i < BINDINGS; i++) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size_of(i), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
        VkBuffer b;
        CHECK(vkCreateBuffer(dev, &bi, NULL, &b));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, b, &mr);
        u32 t = 0;
        while (t < mp.memoryTypeCount && !(mr.memoryTypeBits >> t & 1 && mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) t++;
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
        VkDeviceMemory m;
        CHECK(vkAllocateMemory(dev, &ai, NULL, &m));
        CHECK(vkBindBufferMemory(dev, b, m, 0));
        void *p;
        CHECK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &p));
        put(p, 0, MARK + i);
        VkDescriptorBufferInfo di = {.buffer = b, .range = size_of(i)};
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descriptors, .dstBinding = i, .descriptorCount = 1,
                                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &di};
        vkUpdateDescriptorSets(dev, 1, &w, 0, NULL);
    }
}

static struct { char name[32]; u32 value; } wanted[32];
static int wants;

static u32 want_of(const char *name) {
    for (int i = 0; i < wants; i++) if (!strcmp(wanted[i].name, name)) return wanted[i].value;
    fprintf(stderr, "nothing expected for %s\n", name);
    exit(1);
}

/* The registers a start sets, against what the kernel was written for. */
static void arrives(const char *name, Bytes b, Commands c, u32 x) {
    char what[96];
#define SAY(t) (snprintf(what, sizeof what, "%s: %s", name, t), what)
    u32 set0 = want_of("set0"), first = want_of("push_first"), mask = want_of("push_mask"), grid = want_of("grid"), at = first;
    for (u32 i = 0; i < 16; i++)
        if (mask >> i & 1) {
            must(c.user[at] == PUSH + i, SAY("push constant"), "word %u in s%u: %08x", i, at, c.user[at]);
            at++;
        }
    must(at == grid && c.user[grid] == x && c.user[grid + 1] == 5 && c.user[grid + 2] == 3, SAY("numbers of workgroups"), "s%u to s%u: %u %u %u", grid, grid + 2, c.user[grid], c.user[grid + 1], c.user[grid + 2]);
    u32 r2 = field(b, "rsrc2");
    must((r2 >> 1 & 31) == want_of("user") && (r2 >> 7 & 7) == want_of("ids") && (r2 >> 10 & 1) == 1, SAY("workgroup and wave after them"), "%u set by the start, then ids %u, then the wave: %08x", r2 >> 1 & 31, r2 >> 7 & 7, r2);
    must((r2 >> 11 & 3) == want_of("lane_words") - 1, SAY("lane"), "field for v0 and up: %u", r2 >> 11 & 3);
    /* The set: the start gives the lower half of its address, the code puts in the upper one. */
    u64 set = (u64)want_of("upper") << 32 | c.user[set0], offset;
    u32 block;
    u8 *d = look(set, 48, 16 * BINDINGS, &block, &offset);
    if (!must(d != NULL, SAY("descriptor set"), "s%u: %08x, with the upper half %08x", set0, c.user[set0], want_of("upper"))) return;
    for (u32 i = 0; i < BINDINGS; i++) {
        u32 w[4];
        memcpy(w, d + 16 * i, 16);
        u8 *p = look((u64)(w[1] & 0xffff) << 32 | w[0], 48, 4, &block, &offset);
        must(p && get(p, 0) == MARK + i && w[2] == size_of(i), SAY("buffer"), "binding %u at byte %u: %08x %08x %08x %08x, bit 14 of the second word %u", i, 16 * i, w[0], w[1], w[2], w[3], w[1] >> 14 & 1);
    }
#undef SAY
}

/* The same module for another number of lanes a workgroup: a stand-in with the same interface. */
static Bytes regroup(Bytes spv, u32 lanes) {
    Bytes b = {aligned_alloc(16, (spv.n + 31) & ~(size_t)15), spv.n};
    memcpy(b.p, spv.p, spv.n);
    int done = 0;
    for (size_t i = 20; i + 24 <= b.n; i += 4 * (size_t)(get(b.p, i) >> 16)) {
        if (!(get(b.p, i) >> 16)) break;
        if ((get(b.p, i) & 0xffff) == 16 && get(b.p, i + 8) == 17) put(b.p, i + 12, lanes), done++;
    }
    must(done == 1, "stand-in for another workgroup", "%d places", done);
    return b;
}

static int arrive(char **a, int n) {
    read_layout(a[0]);
    FILE *f = fopen(a[3], "r");
    if (!f) { perror(a[3]); return 1; }
    char line[256];
    while (wants < 32 && fgets(line, sizeof line, f))
        if (line[0] != '#' && sscanf(line, "%31s %i", wanted[wants].name, (int *)&wanted[wants].value) == 2) wants++;
    fclose(f);
    open_device();
    module_name = strrchr(a[2], '/') ? strrchr(a[2], '/') + 1 : a[2];
    bind_buffers();
    Bytes spv = load(a[2]);
    VkShaderEXT made;
    CHECK(shader(spv, VK_SHADER_CODE_TYPE_SPIRV_EXT, &made));
    Bytes own = binary(made);
    const char *bad = find_start(own) ? fits(own) : "no start";
    if (!must(!bad, "layout fits the driver's kernel", "%s", bad ? bad : "all sums")) return 1;
    save(a[1], "driver.bin", own.p, own.n);
    save(a[1], "driver.code", code_of(own), field(own, "exec_size"));
    user(own);
    const u8 *h = own.p + START;
    struct { const char *name; u32 is; } facts[] = {
        {"vgprs", field(own, "num_vgprs")}, {"lds", field(own, "lds_size")}, {"lanes", h[where("wave_size")]}, {"whole_wgp", h[where("wgp_mode")]},
        {"group", get(h, where("block_size"))}, {"group", field(own, "workgroup_size")}, {"push_mask", field(own, "inline_mask")},
        {"set0", h[where("user_set0")]}, {"push_first", h[where("user_inline_push")]}, {"grid", h[where("user_grid")]},
        {"fetched", field(own, "rsrc3") >> 4 & 63}, {"user", field(own, "rsrc2") >> 1 & 31},
    };
    for (size_t i = 0; i < sizeof facts / sizeof *facts; i++)
        must(facts[i].is == want_of(facts[i].name), "stand-in: as expected", "%s %u, expected %u", facts[i].name, facts[i].is, want_of(facts[i].name));
    note("stand-in: code", "%u bytes, register words %08x %08x %08x", field(own, "exec_size"), field(own, "rsrc1"), field(own, "rsrc2"), field(own, "rsrc3"));
    /* s_movk_i32 s1, <lower half of the upper half>, extended by its sign */
    u32 upper = 0xb0000000 | (want_of("set0") + 1) << 16 | (want_of("upper") & 0xffff), times = 0;
    for (u32 i = 0; i < field(own, "exec_size"); i += 4) times += get(code_of(own), i) == upper;
    must(times == 1, "stand-in: sets the upper half of the address", "%08x, %u times", upper, times);
    Commands c = record(made, 137);
    must(c.threads[0] == want_of("group") && c.threads[1] == 1 && c.threads[2] == 1, "stand-in: lanes a workgroup in the commands", "%u %u %u", c.threads[0], c.threads[1], c.threads[2]);
    arrives("stand-in", own, c, 137);
    if (n < 8) return failed;

    /* Our kernel. Its workgroup may differ from that of the stand-in: the start takes the number
     * from the header, so it has to go there as well. */
    u32 group = (u32)atoi(a[7]);
    Own k = {"own", load(a[4]), (u32)atoi(a[5]), (u32)atoi(a[6]), 32};
    note("own kernel", "%zu bytes, vgprs %u, shared %u, lanes a workgroup %u", k.code.n, k.vgprs, k.lds, group);
    CHECK(shader(regroup(spv, group), VK_SHADER_CODE_TYPE_SPIRV_EXT, &made));
    Bytes other = binary(made);
    bad = fits(other);
    must(!bad, "stand-in for this workgroup: layout fits", "%s", bad ? bad : "all sums");
    Bytes by_hand = build(own, k), by_driver = build(other, k);
    put(by_hand.p + START, where("block_size"), group), set(by_hand, "workgroup_size", group);
    seal(by_hand);
    char where_not[512] = "";
    for (u32 i = 0; i < (u32)where("header"); i++)
        if (by_hand.p[START + i] != by_driver.p[START + i]) snprintf(where_not + strlen(where_not), sizeof where_not - strlen(where_not), " %u", i);
    must(!where_not[0], "own: header by hand and from a stand-in of its size are the same", "%s", where_not[0] ? where_not : "every byte");
    Bytes both[] = {by_hand, by_driver};
    static const char *names[] = {"own, header by hand", "own, header from the driver"};
    for (int i = 0; i < 2; i++) {
        char what[96];
        bad = fits(both[i]);
        snprintf(what, sizeof what, "%s: record", names[i]);
        must(!bad, what, "%s, register words %08x %08x %08x", bad ? bad : "sound", field(both[i], "rsrc1"), field(both[i], "rsrc2"), field(both[i], "rsrc3"));
        prove(names[i], both[i], 139 + 2 * i);
        VkShaderEXT s;
        if (shader(both[i], VK_SHADER_CODE_TYPE_BINARY_EXT, &s) != VK_SUCCESS || !s) continue;
        c = record(s, 149 + 2 * i);
        snprintf(what, sizeof what, "%s: lanes a workgroup in the commands", names[i]);
        must(c.threads[0] == group && c.threads[1] == 1 && c.threads[2] == 1, what, "%u %u %u", c.threads[0], c.threads[1], c.threads[2]);
        arrives(names[i], both[i], c, 149 + 2 * i);
    }
    save(a[1], "own.bin", by_hand.p, by_hand.n);
    return failed;
}

static int broken(char **a) {
    read_layout(a[0]);
    open_device();
    VkShaderEXT s;
    CHECK(shader(load(a[1]), VK_SHADER_CODE_TYPE_SPIRV_EXT, &s));
    Bytes b = copy(binary(s));
    if (!find_start(b) || fits(b)) return 1;
    set(b, "code_size", 0x10000000);
    seal(b);
    must(fits(b) != NULL, "6 code longer than the record: stopped by our own check", "%s", fits(b) ? fits(b) : "NOT STOPPED");
    note("code longer than the record", "trying");
    note("code longer than the record", "result %d, the program lives", shader(b, VK_SHADER_CODE_TYPE_BINARY_EXT, &s));
    return failed;
}

/* Without a driver: the hash and the record on made-up numbers. */
static int self(void) {
    static const u8 empty[32] = {0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9, 0x49,
                                 0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7, 0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62};
    u8 h[32];
    blake3((const u8 *)"", 0, h);
    must(!memcmp(h, empty, 32), "hash of nothing", "");
    static const size_t n[] = {1, 64, 65, 1023, 1024, 1025, 2048, 2049, 3073, 5120, 31744, 100000};
    u8 *p = malloc(100000);
    for (int i = 0; i < 100000; i++) p[i] = (u8)(i % 251);
    for (size_t i = 0; i < sizeof n / sizeof *n; i++) {
        blake3(p, n[i], h);
        printf("HASH %zu ", n[i]);
        for (int k = 0; k < 32; k++) printf("%02x", h[k]);
        printf("\n");
    }
    static const char *names[] = {"type", "num_sgprs", "num_vgprs", "lds_size", "rsrc1", "rsrc2", "rsrc3", "wave_size", "total_size", "code_size", "exec_size", "ir_size", "disasm_size", "stats_size", "debug_info_size", "scratch_bytes_per_wave"};
    for (int i = 0; i < 16; i++) snprintf(layout[layouts].name, 32, "%s", names[i]), layout[layouts++].value = 4 * i;
    snprintf(layout[layouts].name, 32, "header"), layout[layouts++].value = 68;
    snprintf(layout[layouts].name, 32, "legacy"), layout[layouts++].value = 0;
    Bytes from = {calloc(1, START + 68), START + 68};
    put(from.p, FOLLOWS, 1);
    must(fetched(7268) == 59 && fetched(52) == 2 && fetched(8000) == 63 && fetched(26304) == 63, "lines fetched ahead", "as the driver has them");
    u32 code[300];
    for (int i = 0; i < 300; i++) code[i] = i == 299 ? 0xbfb00000 : 0xbf800000;
    Bytes b = build(from, (Own){"x", {(u8 *)code, sizeof code}, 192, 47104, 32});
    must(!fits(b), "record fits", "%s", fits(b) ? fits(b) : "");
    must(field(b, "rsrc1") == 23 && field(b, "rsrc2") == 92u << 15, "register words", "%u %u", field(b, "rsrc1"), field(b, "rsrc2") >> 15);
    static const char *spoil[] = {"type", "num_vgprs", "lds_size", "rsrc3", "wave_size", "total_size", "code_size", "exec_size", "stats_size", "scratch_bytes_per_wave"};
    for (int i = 0; i < 10; i++) {
        Bytes c = copy(b);
        set(c, spoil[i], field(c, spoil[i]) + (strcmp(spoil[i], "rsrc3") ? 1024 : 16));
        if (!strcmp(spoil[i], "wave_size")) c.p[START + where("wave_size")] = 16;
        must(fits(c) != NULL, "spoiled record noticed", "%s: %s", spoil[i], fits(c) ? fits(c) : "NOT NOTICED");
    }
    return failed;
}

int main(int argc, char **argv) {
    int r = 2;
    if (argc >= 8 && !strcmp(argv[1], "full")) r = full(argv + 2, argc - 2);
    else if (argc == 5 && !strcmp(argv[1], "foreign")) r = foreign(argv + 2);
    else if ((argc == 6 || argc == 10) && !strcmp(argv[1], "arrive")) r = arrive(argv + 2, argc - 2);
    else if (argc == 4 && !strcmp(argv[1], "broken")) r = broken(argv + 2);
    else if (argc == 2 && !strcmp(argv[1], "self")) r = self();
    else fprintf(stderr, "usage: see the head of the source\n");
    fflush(stdout);
    _Exit(r); /* the device does nothing: no orderly end to wait for */
}
