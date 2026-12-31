// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Scan a disposable clone or collect kernel argument patches from an immutable recording.
// graph_relocate.py supplies the loaded driver entry points. No CUDA headers or link-time CUDA dependency.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <memory>
#include <utility>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

namespace {
// CUDA_KERNEL_NODE_PARAMS_v2, CUDA_MEMSET_NODE_PARAMS and CUDA_MEMCPY3D (64-bit driver ABI).
struct Kernel {
    void *func;
    unsigned grid[3], block[3], shared;
    void **params, **extra;
    void *kern, *context;
};
struct Fill {
    uint64_t dst, pitch;
    unsigned value, element;
    uint64_t width, height;
};
struct Endpoint {
    uint64_t x, y, z, lod;
    int type;
    void *host;
    uint64_t device;
    void *array, *reserved;
    uint64_t pitch, height;
};
struct Copy {
    Endpoint src, dst;
    uint64_t width, height, depth;
};
static_assert(sizeof(Kernel) == 72 && sizeof(Fill) == 40 && sizeof(Copy) == 200);

// CUgraphNodeParams and its CUDA_CONDITIONAL_NODE_PARAMS member.
struct Conditional {
    uint64_t handle;
    int type;
    unsigned size;
    void **bodies, *context;
};
struct NodeParams {
    int type, reserved[3];
    union { Conditional conditional; uint64_t data[29]; };
    uint64_t pad;
};
static_assert(sizeof(NodeParams) == 256 && sizeof(Conditional) == 32);

// graph_arguments.py owns the null-terminated list, including the kernel names and field ranges.
struct Rule {
    const char *symbol;
    unsigned argument, size, begin, end, kind;
};

struct Driver {
    int (*nodes)(void *, void **, size_t *);
    int (*type)(void *, int *);
    int (*get_kernel)(void *, Kernel *);
    int (*set_kernel)(void *, const Kernel *);
    int (*get_func)(void **, void *);
    int (*param_info)(void *, size_t, size_t *, size_t *);
    int (*get_fill)(void *, Fill *);
    int (*set_fill)(void *, const Fill *);
    int (*get_copy)(void *, Copy *);
    int (*set_copy)(void *, const Copy *);
    int (*get_node)(void *, NodeParams *);
    int (*func_name)(const char **, void *);
    const Rule *rules;
};

enum class Field { Pointer, Scalar, Ambiguous };

bool divider(const unsigned char *raw) {
    uint32_t fields[3];
    std::memcpy(fields, raw, sizeof(fields));
    const auto [divisor, multiplier, shift] = fields;
    if (!divisor || divisor > INT32_MAX || shift > 31) return false;
    const uint64_t power = uint64_t(1) << shift;
    return power / 2 < divisor && divisor <= power && multiplier == ((power - divisor) << 32) / divisor + 1;
}

// graph_arguments._reciprocal: a multiplier and its shift.
bool reciprocal(uint64_t value) {
    const uint64_t multiplier = uint32_t(value), shift = value >> 32;
    if (multiplier == UINT32_MAX) return true;
    if (multiplier <= INT32_MAX || shift >= 24) return false;
    const uint64_t power = uint64_t(1) << (32 + shift), divisor = (power + multiplier - 1) / multiplier;
    return (power + divisor - 1) / divisor == multiplier;
}

// Keep in sync with graph_arguments.classify. Read the driver's original bytes, not patched words.
Field classify(const Driver &driver, void *func, size_t index, const unsigned char *raw, size_t size, size_t offset, uint64_t value) {
    for (auto rule = driver.rules; rule->symbol; ++rule) {
        if (rule->argument != index || (rule->size != size && (rule->size || size == 8)) || offset < rule->begin || offset >= rule->end) continue;
        const char *name = nullptr;
        if (!driver.func_name || driver.func_name(&name, func) || !name || !std::strstr(name, rule->symbol)) continue;
        if (rule->kind == 3 && !reciprocal(value)) continue;
        if (rule->kind >= 2) return Field::Ambiguous;
        if (rule->kind == 1) {  // OffsetCalculator<uint32_t> prefix
            uint32_t dims;
            std::memcpy(&dims, raw, sizeof(dims));
            if (size < rule->end || !dims || dims > 25) return Field::Ambiguous;
            for (unsigned i = 0; i < dims; ++i) {
                if (!divider(raw + 4 + 12 * i)) return Field::Ambiguous;
            }
        }
        return Field::Scalar;
    }
    if (size == 8) return Field::Pointer;
    if (((value >> 32) < (1u << 24) && uint32_t(value) < (1u << 24)) ||
        (offset >= 4 && divider(raw + offset - 4)) || (offset + 12 <= size && divider(raw + offset))) return Field::Ambiguous;
    return Field::Pointer;
}

// _Map checked overlapping views. A patch plan includes unchanged ranges: another layer can move them.
using SetKernel = int (*)(void *, void *, const Kernel *);
struct Pointer { size_t word, range; uint64_t offset; };
struct Patch {
    void *node;
    Kernel kernel;
    std::vector<uint64_t> words;
    std::vector<void *> arguments;
    std::vector<Pointer> pointers;
};
struct Plan {
    SetKernel set;
    std::vector<Patch> patches;
};
struct Range { uint64_t start, end, delta; };
struct Scanner {
    const Driver &driver;
    const Range *ranges;
    size_t count;
    Plan *plan = nullptr;
    size_t *uses = nullptr;
    bool conditional = false;
    int changed = 0;
    std::vector<Pointer> pointers;
    std::vector<size_t> offsets;
    std::vector<uint64_t> words;
    std::vector<void *> arguments;

    const Range *lookup(uint64_t address) const {
        const auto next = std::upper_bound(ranges, ranges + count, address, [](uint64_t v, const Range &r) { return v < r.start; });
        return next != ranges && address < next[-1].end ? next - 1 : nullptr;
    }

    void move(uint64_t &address, const Range *range, size_t word = 0) {
        if (plan) {
            const size_t index = size_t(range - ranges);
            pointers.push_back({word, index, address - ranges[index].start});
            ++uses[index];
        } else {
            address += range->delta;
        }
        ++changed;
    }

    bool kernel(void *node) {
        Kernel p{};
        if (driver.get_kernel(node, &p) || !p.params) return false;
        void *func = p.func;
        if (!func && (!p.kern || driver.get_func(&func, p.kern))) return false;
        const int before = changed;
        offsets.clear();
        words.clear();
        for (size_t i = 0; ; ++i) {
            size_t offset, size;
            int status = driver.param_info(func, i, &offset, &size);
            if (status == 1) break;  // CUDA_ERROR_INVALID_VALUE at the end of the parameter list
            if (status || !size || !p.params[i]) return false;
            const size_t start = words.size();
            offsets.push_back(start);
            words.resize(start + (size + 7) / 8);
            std::memcpy(words.data() + start, p.params[i], size);
            for (size_t j = start; j < start + size / 8; ++j) {
                const Range *range = lookup(words[j]);
                if (!range) continue;
                const auto *raw = static_cast<const unsigned char *>(p.params[i]);
                const auto field = classify(driver, func, i, raw, size, (j - start) * 8, words[j]);
                if (field == Field::Ambiguous) return false;
                if (field == Field::Scalar) continue;
                move(words[j], range, j);
            }
        }
        if (changed == before) return true;
        arguments.resize(offsets.size());
        for (size_t i = 0; i < offsets.size(); ++i) arguments[i] = words.data() + offsets[i];
        p.params = arguments.data();
        p.extra = nullptr;
        if (!plan) return driver.set_kernel(node, &p) == 0;
        // The driver owns the pointers returned by get_kernel. Keep our own complete argument bytes.
        plan->patches.push_back({node, p, std::move(words), std::move(arguments), std::move(pointers)});
        pointers.clear();
        return true;
    }

    int run(void *graph, unsigned depth = 0) {
        if (depth > 8) return -1;
        size_t n = 0;
        if (driver.nodes(graph, nullptr, &n)) return -1;
        std::vector<void *> nodes(n);
        if (n && driver.nodes(graph, nodes.data(), &n)) return -1;
        for (auto node : nodes) {
            int type;
            if (driver.type(node, &type)) return -1;
            if (type == 0) {
                if (!kernel(node)) return -1;
            } else if (type == 1) {
                Copy p{};
                if (driver.get_copy(node, &p)) return -1;
                const int before = changed;
                for (Endpoint *side : {&p.src, &p.dst}) {
                    if (side->type == 2 || side->type == 4) {  // device or unified memory
                        if (auto range = lookup(side->device)) move(side->device, range);
                    }
                }
                if (changed != before && (plan || driver.set_copy(node, &p))) return -1;
            } else if (type == 2) {
                Fill p{};
                if (driver.get_fill(node, &p)) return -1;
                if (auto range = lookup(p.dst)) {
                    move(p.dst, range);
                    if (plan || driver.set_fill(node, &p)) return -1;
                }
            } else if (type == 13 && plan) {  // CUDA cannot clone a conditional graph. Its body nodes belong to this executable.
                NodeParams p{};
                if (driver.get_node(node, &p) || !p.conditional.bodies || !p.conditional.size) return -1;
                conditional = true;
                for (unsigned i = 0; i < p.conditional.size; ++i) {
                    if (run(p.conditional.bodies[i], depth + 1) < 0) return -1;
                }
            } else if (type != 5) {  // empty. Child graphs are not eligible for direct patches.
                return -1;
            }
        }
        return changed;
    }
};
}  // namespace

extern "C" EXPORT int mmgp_relocate_clone_v3(const Driver *driver, void *graph, const Range *ranges, size_t count) noexcept {
    try {
        Scanner scanner{*driver, ranges, count};
        return scanner.run(graph);
    } catch (...) {
        return -1;
    }
}

// A plan borrows node identities, never device storage. The caller serializes patching and launch.
extern "C" EXPORT int mmgp_patch_plan_v4(const Driver *driver, SetKernel set, void *graph, const Range *ranges,
                                         size_t count, size_t *uses, Plan **out, int *conditional) noexcept {
    try {
        auto plan = std::make_unique<Plan>();
        plan->set = set;
        Scanner scanner{*driver, ranges, count, plan.get(), uses};
        if (scanner.run(graph) <= 0) return 0;
        const int nodes = int(plan->patches.size());
        *conditional = scanner.conditional;
        *out = plan.release();
        return nodes;
    } catch (...) {
        return 0;
    }
}

extern "C" EXPORT int mmgp_patch_exec_v1(Plan *plan, void *exec, const uint64_t *starts) noexcept {
    for (auto &patch : plan->patches) {
        for (auto &ptr : patch.pointers) patch.words[ptr.word] = starts[ptr.range] + ptr.offset;
        patch.kernel.params = patch.arguments.data();
        const int error = plan->set(exec, patch.node, &patch.kernel);
        if (error) return error;  // the caller must destroy this executable without launching it
    }
    return 0;
}

extern "C" EXPORT void mmgp_patch_destroy_v1(Plan *plan) noexcept {
    delete plan;
}
