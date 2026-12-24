// Copyright (c) 2024-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// MMGP Optimized VRAM Allocator: a CUDA pluggable allocator for PyTorch (Windows, Linux), built on the CUDA driver API loaded at run time.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi1_4.h>
#undef small  // a macro of rpcndr.h, which the DXGI headers include
#include <thread>
#define EXPORT extern "C" __declspec(dllexport)
#else
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
#define EXPORT extern "C" __attribute__((visibility("default")))
#if defined(__x86_64__) && defined(__GLIBC__)
// The oldest versions of the glibc symbols used, so that the library loads with glibc 2.17 (manylinux2014) whatever glibc built it
__asm__(".symver dlopen,dlopen@GLIBC_2.2.5");
__asm__(".symver dlsym,dlsym@GLIBC_2.2.5");
__asm__(".symver pthread_create,pthread_create@GLIBC_2.2.5");
__asm__(".symver pthread_detach,pthread_detach@GLIBC_2.2.5");
// The static C++ runtime of recent toolchains reads __libc_single_threaded (glibc 2.32+): always multithreaded here (atomic reference
// counts). Its thread keys and once-calls are linked with --wrap (build.py) to the glibc 2.2.5 versions of the same functions.
extern "C" {
__attribute__((visibility("hidden"))) char __libc_single_threaded = 0;
int compat_pthread_key_create(pthread_key_t*, void (*)(void*));
int compat_pthread_key_delete(pthread_key_t);
void* compat_pthread_getspecific(pthread_key_t);
int compat_pthread_setspecific(pthread_key_t, const void*);
int compat_pthread_once(pthread_once_t*, void (*)(void));
__attribute__((visibility("hidden"))) int __wrap_pthread_key_create(pthread_key_t* key, void (*destructor)(void*)) { return compat_pthread_key_create(key, destructor); }
__attribute__((visibility("hidden"))) int __wrap___pthread_key_create(pthread_key_t* key, void (*destructor)(void*)) { return compat_pthread_key_create(key, destructor); }
__attribute__((visibility("hidden"))) int __wrap_pthread_key_delete(pthread_key_t key) { return compat_pthread_key_delete(key); }
__attribute__((visibility("hidden"))) void* __wrap_pthread_getspecific(pthread_key_t key) { return compat_pthread_getspecific(key); }
__attribute__((visibility("hidden"))) int __wrap_pthread_setspecific(pthread_key_t key, const void* value) { return compat_pthread_setspecific(key, value); }
__attribute__((visibility("hidden"))) int __wrap_pthread_once(pthread_once_t* once, void (*routine)(void)) { return compat_pthread_once(once, routine); }
}
__asm__(".symver compat_pthread_key_create,pthread_key_create@GLIBC_2.2.5");
__asm__(".symver compat_pthread_key_delete,pthread_key_delete@GLIBC_2.2.5");
__asm__(".symver compat_pthread_getspecific,pthread_getspecific@GLIBC_2.2.5");
__asm__(".symver compat_pthread_setspecific,pthread_setspecific@GLIBC_2.2.5");
__asm__(".symver compat_pthread_once,pthread_once@GLIBC_2.2.5");
#endif
#endif

// The subset of the CUDA driver API used here, with the layouts and values of cuda.h (stable driver ABI).
typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long CUmemGenericAllocationHandle;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef struct CUctx_st* CUcontext;
typedef struct CUmemPoolHandle_st* CUmemoryPool;
struct CUmemLocation {
    int type;
    int id;
};
struct CUmemAllocationProp {
    int type;
    int requestedHandleTypes;
    CUmemLocation location;
    void* win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
};
struct CUmemAccessDesc {
    CUmemLocation location;
    int flags;
};
struct CUmemPoolProps {
    int allocType;
    int handleTypes;
    CUmemLocation location;
    void* win32SecurityAttributes;
    unsigned char reserved[64];  // maxSize and usage on recent drivers: 0 selects their defaults
};
enum : int {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_READY = 600,
    CU_MEM_ALLOCATION_TYPE_PINNED = 1,
    CU_MEM_LOCATION_TYPE_DEVICE = 1,
    CU_MEM_LOCATION_TYPE_HOST = 2,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0,
    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3,
    CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES = 3,
    CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = 4,
    CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT = 5,
    CU_MEMPOOL_ATTR_USED_MEM_CURRENT = 7,
    CU_STREAM_CAPTURE_STATUS_NONE = 0,
    CU_STREAM_CAPTURE_MODE_RELAXED = 2,
    CU_EVENT_DISABLE_TIMING = 2,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102,
    CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED = 115,
};

namespace {
struct Driver {
    CUresult (*Init)(unsigned);
    CUresult (*DeviceGet)(CUdevice*, int);
    CUresult (*DeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*DeviceGetDefaultMemPool)(CUmemoryPool*, CUdevice);
    CUresult (*DevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (*CtxGetCurrent)(CUcontext*);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*CtxSynchronize)();
    CUresult (*MemPoolSetAttribute)(CUmemoryPool, int, void*);
    CUresult (*MemPoolGetAttribute)(CUmemoryPool, int, void*);
    CUresult (*MemPoolTrimTo)(CUmemoryPool, size_t);
    CUresult (*MemPoolCreate)(CUmemoryPool*, const CUmemPoolProps*);
    CUresult (*MemAllocFromPoolAsync)(CUdeviceptr*, size_t, CUmemoryPool, CUstream);
    CUresult (*MemFreeAsync)(CUdeviceptr, CUstream);
    CUresult (*MemAlloc)(CUdeviceptr*, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemCreate)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    CUresult (*MemRelease)(CUmemGenericAllocationHandle);
    CUresult (*MemAddressReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    CUresult (*MemAddressFree)(CUdeviceptr, size_t);
    CUresult (*MemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    CUresult (*MemUnmap)(CUdeviceptr, size_t);
    CUresult (*MemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    CUresult (*EventCreate)(CUevent*, unsigned);
    CUresult (*EventRecord)(CUevent, CUstream);
    CUresult (*EventQuery)(CUevent);
    CUresult (*EventSynchronize)(CUevent);
    CUresult (*EventDestroy)(CUevent);
    CUresult (*StreamQuery)(CUstream);
    CUresult (*StreamWaitEvent)(CUstream, CUevent, unsigned);
    CUresult (*StreamIsCapturing)(CUstream, int*);
    CUresult (*ThreadExchangeStreamCaptureMode)(int*);
    CUresult (*MemGetInfo)(size_t*, size_t*);
    CUresult (*MemGetAllocationGranularity)(size_t*, const CUmemAllocationProp*, int);
    CUresult (*DeviceGetPCIBusId)(char*, int, CUdevice);
    CUresult (*DeviceGetLuid)(char*, unsigned*, CUdevice);  // Windows: the adapter of the device for DXGI (optional)
} cu;

struct NvmlMemory {
    unsigned long long total, free, used;
};
struct Nvml {  // NVML, installed with the NVIDIA driver: free memory of the whole GPU, all processes included
    int (*Init)();
    int (*DeviceGetHandleByPciBusId)(const char*, void**);
    int (*DeviceGetMemoryInfo)(void*, NvmlMemory*);
} nvml;

int driver_status = -1;  // -1 not loaded, 0 loaded, 1 library missing, 2 entry point missing, 3 cuInit failed

int load_driver() {
    if (driver_status >= 0) return driver_status;
#ifdef _WIN32
    void* library = reinterpret_cast<void*>(LoadLibraryA("nvcuda.dll"));
    auto symbol = [library](const char* name) { return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(library), name)); };
#else
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    auto symbol = [library](const char* name) { return dlsym(library, name); };
#endif
    if (!library) return driver_status = 1;
    bool complete = true;
    auto bind = [&](auto& function, const char* name) {
        function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(symbol(name));
        complete = complete && function != nullptr;
    };
    // the unversioned names of the legacy default stream entry points, as cuda.h without per-thread default streams (PyTorch's)
    bind(cu.Init, "cuInit");
    bind(cu.DeviceGet, "cuDeviceGet");
    bind(cu.DeviceGetAttribute, "cuDeviceGetAttribute");
    bind(cu.DeviceGetDefaultMemPool, "cuDeviceGetDefaultMemPool");
    bind(cu.DevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    bind(cu.CtxGetCurrent, "cuCtxGetCurrent");
    bind(cu.CtxSetCurrent, "cuCtxSetCurrent");
    bind(cu.CtxSynchronize, "cuCtxSynchronize");
    bind(cu.MemPoolSetAttribute, "cuMemPoolSetAttribute");
    bind(cu.MemPoolGetAttribute, "cuMemPoolGetAttribute");
    bind(cu.MemPoolTrimTo, "cuMemPoolTrimTo");
    bind(cu.MemPoolCreate, "cuMemPoolCreate");
    bind(cu.MemAllocFromPoolAsync, "cuMemAllocFromPoolAsync");
    bind(cu.MemFreeAsync, "cuMemFreeAsync");
    bind(cu.MemAlloc, "cuMemAlloc_v2");
    bind(cu.MemFree, "cuMemFree_v2");
    bind(cu.MemCreate, "cuMemCreate");
    bind(cu.MemRelease, "cuMemRelease");
    bind(cu.MemAddressReserve, "cuMemAddressReserve");
    bind(cu.MemAddressFree, "cuMemAddressFree");
    bind(cu.MemMap, "cuMemMap");
    bind(cu.MemUnmap, "cuMemUnmap");
    bind(cu.MemSetAccess, "cuMemSetAccess");
    bind(cu.EventCreate, "cuEventCreate");
    bind(cu.EventRecord, "cuEventRecord");
    bind(cu.EventQuery, "cuEventQuery");
    bind(cu.EventSynchronize, "cuEventSynchronize");
    bind(cu.EventDestroy, "cuEventDestroy_v2");
    bind(cu.StreamQuery, "cuStreamQuery");
    bind(cu.StreamWaitEvent, "cuStreamWaitEvent");
    bind(cu.StreamIsCapturing, "cuStreamIsCapturing");
    bind(cu.ThreadExchangeStreamCaptureMode, "cuThreadExchangeStreamCaptureMode");
    bind(cu.MemGetInfo, "cuMemGetInfo_v2");
    bind(cu.MemGetAllocationGranularity, "cuMemGetAllocationGranularity");
    bind(cu.DeviceGetPCIBusId, "cuDeviceGetPCIBusId");
    if (!complete) return driver_status = 2;
    cu.DeviceGetLuid = reinterpret_cast<CUresult (*)(char*, unsigned*, CUdevice)>(symbol("cuDeviceGetLuid"));
    return driver_status = cu.Init(0) == CUDA_SUCCESS ? 0 : 3;
}

bool load_nvml() {  // without NVML (not found), only the process' own budget limits the allocator
#ifdef _WIN32
    void* library = reinterpret_cast<void*>(LoadLibraryA("nvml.dll"));
    auto symbol = [library](const char* name) { return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(library), name)); };
#else
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    auto symbol = [library](const char* name) { return dlsym(library, name); };
#endif
    if (!library) return false;
    nvml.Init = reinterpret_cast<int (*)()>(symbol("nvmlInit_v2"));
    nvml.DeviceGetHandleByPciBusId = reinterpret_cast<int (*)(const char*, void**)>(symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    nvml.DeviceGetMemoryInfo = reinterpret_cast<int (*)(void*, NvmlMemory*)>(symbol("nvmlDeviceGetMemoryInfo"));
    return nvml.Init && nvml.DeviceGetHandleByPciBusId && nvml.DeviceGetMemoryInfo && nvml.Init() == 0;
}

using Event = std::shared_ptr<CUevent_st>;  // recorded when memory was freed, shared by its chunks until they are reused
using MempoolId = std::pair<unsigned long long, unsigned long long>;  // c10::cuda::MempoolId_t
using CaptureFilter = std::function<bool(CUstream)>;                  // true for the streams that allocate to a capture's pool
thread_local bool warmup_paused = false;
thread_local bool long_lived = false;
thread_local bool weights_scope = false;  // vmm_weights_scope: this thread's next ordinary allocations are model weights (see Device::weights)
thread_local char thread_tag;  // its address identifies the calling thread: a warmup routes the allocations of its own thread only

// A disposable eager tensor between replays can use an existing hole in a graph arena.
// Only scratch_empty opts in, on the caller's device, thread and stream.
struct ScratchPools {
    int device = -1;
    CUstream stream = nullptr;
    const unsigned long long* ids = nullptr;  // borrowed from scratch_empty for the duration of its synchronous allocation
    size_t count = 0;
};
thread_local ScratchPools scratch;

struct Range {
    CUdeviceptr va = 0;
    size_t size = 0;  // chunks * chunk size
    std::vector<CUmemGenericAllocationHandle> chunks;
    CUstream stream = nullptr;  // stream of the allocation
    Event freed;
    unsigned long long age = 0;  // a free large range of an ordinary pool: its place in Pool::free_by_age (0 otherwise)
    int64_t weight = 0;  // a live allocation made in a weights scope: its size, counted in Device::weights
};
struct Spare {  // a chunk mapped nowhere, free once its event has completed
    CUmemGenericAllocationHandle handle;
    Event freed;
    CUstream stream;  // stream of the range it came from
};
struct Stale {  // a virtual range whose chunks moved to other ranges, unmapped once the work queued before its free has completed
    CUdeviceptr va;
    size_t size;
    Event freed;
    CUcontext context;
    std::vector<CUmemGenericAllocationHandle> chunks;  // mapped there: no other mapping of them is removed meanwhile (see unmapping_chunks)
    std::shared_ptr<std::atomic<bool>> done;           // a slot of an arena (its address stays reserved): set once unmapped
};
struct Small {  // a live allocation of the driver pool
    size_t size;  // as allocated (cached sizes are rounded)
    CUstream stream;
    int64_t weight = 0;  // as Range::weight
};
struct Spilled {  // spill mode: a tensor VRAM had no room for, in pinned system RAM mapped into the GPU's address space
    size_t size;  // mapped size
    CUstream stream;
    Event freed;  // once freed: kept mapped for the next spill of the same size
    bool driver = false;  // allocated by the driver as PyTorch's allocator does (alloc_driver): given back to the driver once freed
    int64_t weight = 0;  // as Range::weight
};
struct PoolBlock {  // a part of a segment of a graph pool
    size_t size;
    CUdeviceptr segment;
    bool small, free;
    CUstream stream = nullptr;
    int64_t weight = 0;  // as Range::weight (ordinary pools only)
    int64_t requested = 0;  // bytes the allocation asked for (a live block), as counted in Device::allocated
};
using PoolFree = std::set<std::pair<size_t, CUdeviceptr>>;  // free blocks by size, then address
struct PoolArena {  // virtual capacity costs no VRAM; chunks are mapped only as the arena grows and never moved while graphs use it
    CUdeviceptr va = 0;
    size_t capacity = 0, size = 0;
    std::vector<CUmemGenericAllocationHandle> chunks;
    std::unordered_set<CUmemGenericAllocationHandle> mapped;  // no physical chunk occurs twice within one arena
    std::unordered_map<size_t, std::shared_ptr<std::atomic<bool>>> unmapping;  // slots of lent chunks (evict_eager_free): free once unmapped
};
struct PoolUse {
    CUdeviceptr mapping = 0;  // the virtual chunk address currently using this physical chunk
    size_t refs = 0;         // live allocations touching that mapping; a partially occupied chunk cannot be lent
    CUstream reserved = nullptr;  // the stream of a running capture that freed memory on it (MIXED: several): elsewhere, theirs only
};
struct Pool {  // graph-private heaps share physical chunks; all virtual mappings stay fixed while graphs can replay
    bool ordinary = false;
    Event idle;  // last use of a fully freed eager arena, before subsequent transfers on its stream
    int use_count = 0;
    size_t live = 0;
    PoolArena arenas[2];  // small allocations stay separate, so they do not leave holes between large scratch buffers
    std::vector<CUmemGenericAllocationHandle> chunks;  // unique physical ownership, separate from the immutable mappings in each heap
    std::unordered_map<CUmemGenericAllocationHandle, PoolUse> uses;
    std::set<CUmemGenericAllocationHandle> available_chunks;
    std::map<CUdeviceptr, Range> large_ranges;  // immutable virtual aliases: all mappings survive until graph-pool destruction
    std::multimap<size_t, CUdeviceptr> free_ranges;
    std::map<unsigned long long, CUdeviceptr> free_by_age;  // ordinary pools: the free large ranges, freed longest ago first (trim_free_ranges)
    unsigned long long free_age = 0;
    size_t free_virtual = 0;  // the address space they hold
    size_t trimmed = 0;       // debug: free large ranges given to the unmapping thread
    std::map<CUdeviceptr, PoolBlock> blocks;  // by address
    PoolFree free_small, free_large;  // small and mid-size arena blocks; large allocations use free_ranges/available_chunks
    std::vector<std::pair<CUdeviceptr, Event>> pending;  // escaped warmup outputs still read on another stream
    std::map<CUdeviceptr, std::pair<CUdeviceptr, CUstream>> reserved;  // start -> end, stream: memory a stream of a running capture freed
    bool reserved_chunks = false;  // chunks of the pool carry reservations of a running capture
    size_t grown[3] = {};  // debug: bytes the small and mid-size arenas grew by, bytes of new large ranges
    size_t refused = 0;    // debug: free memory passed over because another stream of a running capture freed it
    std::unordered_set<CUmemGenericAllocationHandle> host_chunks;  // spill mode: chunks of pinned system RAM taken when VRAM was short
    bool suspended = false;  // its chunks went back to the driver, its addresses stay reserved (vmm_pool_suspend): chunks are placeholders
    bool weights = false;    // a pool of model weights (vmm_pool_weights): the allocations of a weights scope count as weights there too
    int64_t hidden_allocated = 0, hidden_weights = 0;  // live bytes (and weights) of a suspended pool, left out of the device's counts
};
struct Capture {  // between PyTorch's begin and end of allocation to a pool, or a warmup's
    MempoolId id;
    CaptureFilter filter;
    const void* thread;      // thread_tag of the thread that began it
    unsigned long long warmup;  // a warmup's token, 0 for a PyTorch capture
    CUstream stream = nullptr;  // a warmup's stream: the graphs captured within it replay there
};
// Debug mode (mmgp/allocator/debug.py): the allocations of debug_threshold bytes and more are recorded with an origin that a Python
// callback returns (module, tag, stack), the records are copied at the peak of each phase and when an allocation fails, and the
// allocations of each origin are totalled. A peak is copied lazily, at the first free after a new maximum, while the memory in use is
// still at that maximum. Off (threshold 0): one test in each allocation and free.
struct DebugEntry {  // also the layout exported to Python
    uint64_t ptr;
    int64_t size, origin, seq, kind;  // kind: 0 chunk range, 1 small pool, 2 mid-size pool, 3 spilled, 4 graph pool, 5 driver spill
    double time;                      // seconds since the recording started
};
struct DebugHeader {  // exported layout
    int64_t phase, allocated, reserved, spilled, chunks, small_pool, mid_pool, graph_pools, cached_ranges, spare, small_cached, request, entries;
    double time;
};
struct DebugSnapshot {
    DebugHeader header = {};
    std::vector<DebugEntry> entries;
    // Debug-only rows: pool id, kind, reserved, unused chunks, occupied blocks, tracked requests, padding, large padding,
    // pending blocks, cached blocks, small arena bytes, mid arena bytes. Kinds: ordinary, graph, driver small, driver mid.
    std::vector<std::vector<int64_t>> heaps;
};
struct OriginTotals {  // exported as origin, count, bytes, max size, freed, lifetime of the freed ones in microseconds
    int64_t count = 0, bytes = 0, max_size = 0, freed = 0, life_us = 0;
};

// A held buffer (vmm_held_alloc): its addresses reserved for its whole life, its memory one physical allocation of its exact size (the
// driver's granularity), released while it is suspended (vmm_held_suspend) and mapped again at the same addresses (vmm_held_resume), so
// that the CUDA graphs that read it replay. Its contents do not survive a suspension.
struct Held {
    CUdeviceptr reservation = 0;             // full virtual range, including any unmapped padding
    size_t capacity = 0;
    size_t size = 0;                          // mapped bytes, a multiple of the granularity
    int64_t requested = 0;                    // what the application asked for, counted as allocated while mapped
    CUmemGenericAllocationHandle handle = 0;  // 0 while suspended
    bool weight = false;                      // counted in the weights too
};
struct Device {
    CUmemAllocationProp prop = {};
    CUmemAccessDesc access = {};
    CUmemoryPool small_pool = nullptr;  // the device's default pool, for allocations under mid_threshold
    CUmemoryPool mid_pool = nullptr;    // from mid_threshold up to large_threshold
    CUcontext context = nullptr;
    std::unordered_map<CUdeviceptr, Range> live;
    std::deque<Range> cached;  // oldest first
    std::vector<Spare> spare;
    std::unordered_map<CUdeviceptr, Small> live_small;
    std::unordered_map<CUstream, std::unordered_map<size_t, std::vector<CUdeviceptr>>> small_cache;
    std::unordered_map<CUdeviceptr, std::vector<CUstream>> stream_uses;  // other streams that used a live allocation (record_stream)
    std::map<MempoolId, Pool> pools;
    std::set<MempoolId> destroyed_suspended;  // pools released while suspended: their addresses are gone, so resuming one fails
    std::unordered_map<CUdeviceptr, MempoolId> pool_of;  // live pool allocations
    std::vector<Capture> captures;
    std::vector<CUdeviceptr> deferred;  // frees postponed to the end of the captures
    std::deque<Event> probes;  // the events of the latest large frees, oldest first
    int64_t allocated = 0, peak_allocated = 0, chunks_total = 0, peak_reserved = 0, small_calls = 0, small_cached = 0, pools_bytes = 0;
    int64_t mark_peak = 0;  // peak of the allocated memory since vmm_mark_reset, apart from the peaks torch.cuda.reset_peak_memory_stats resets
    int64_t weights = 0;     // live ordinary allocations made in weights scopes (vmm_weights_scope): the models' weights
    int64_t probe_peak = 0;  // peak of the allocated memory but the weights since vmm_probe_reset: a second phase, independent of the first one's users
    int64_t work_peak = 0;   // the same since vmm_work_reset: a third phase, the working memory of the model a shared-memory GPU runs (mmgp offload)
    int64_t recoveries = 0;  // allocations that found the VRAM short: they waited for other streams or synchronized the device to reuse memory
    unsigned long long small_seen = 0, mid_seen = 0;  // reserved sizes of the driver pools at the last check, to notice their growth
    std::unordered_map<CUdeviceptr, Spilled> live_spilled;
    std::vector<std::pair<CUdeviceptr, Spilled>> spill_cache;  // freed spilled tensors, oldest first
    size_t host_granularity = 0;                               // 0 when the driver cannot map system RAM this way
    int64_t spilled_bytes = 0;                                 // system RAM mapped by spills, live and cached
    int64_t driver_spilled = 0;                                // live allocations of the driver (alloc_driver)
    size_t range_budget = 0;                                   // free large ranges an ordinary pool may keep (trim_free_ranges)
    // large ranges of the ordinary pools since the library loaded (vmm_range_stats): reserved anew, their bytes, the microseconds their
    // reservation and mapping took in the allocating threads, reused as they were, released (trim_free_ranges)
    int64_t ranges_created = 0, ranges_created_bytes = 0, ranges_reserve_us = 0, ranges_reused = 0, ranges_released = 0;
    void* dxgi_adapter = nullptr;                              // Windows: IDXGIAdapter3 of the device, see room_now
    void* nvml_device = nullptr;                               // see vram_short
    int64_t nvml_free = 0, nvml_reserved = 0;                  // whole GPU free memory at the last NVML reading, reserved_now then
    std::chrono::steady_clock::time_point nvml_read{};
    bool beyond_gpu = false;                                   // vmm_alloc's last attempt: the VRAM of other processes is not counted
    int refusal = 0;                                           // what refused new memory last (Refusal), for the out of memory message
    int64_t refused_need = 0, refused_headroom = 0;            // the new memory it needed, headroom included, and that headroom
    int refused_result = 0;                                    // the driver's error for an address range it refused or could not map
    bool spill_tried = false;                                  // the allocation running tried to spill into system RAM
    int64_t last_oom = 0;                                      // the size of the last allocation that failed
    int spill_mapping = 0;                                     // the driver's error when the RAM of its spill could not be mapped at GPU addresses
    std::unordered_map<CUdeviceptr, DebugEntry> debug_live;  // debug mode: the live allocations of the threshold and more
    std::map<int64_t, DebugSnapshot> debug_peaks;            // per phase
    std::map<int64_t, DebugSnapshot> debug_reserved_peaks;
    DebugSnapshot debug_oom;                                 // when the last allocation failed
    bool debug_pending = false;                              // a new maximum of the phase is not copied yet
    std::unordered_map<int64_t, OriginTotals> debug_origins;
    std::map<CUdeviceptr, Held> held;  // the held buffers, by address
    int64_t held_bytes = 0;            // their mapped memory
    size_t held_granularity = 0;
};

// Never destroyed: the detached unmapping thread still waits on them while the process exits (on Linux, destroying a condition variable
// with a waiter blocks the exit), and the driver may already be shut down when static destructors would release events and memory.
// Chunk log (debug.start_chunk_log, MMGP_VRAM_CHUNK_LOG): the history of every chunk, and a call back when a chunk gets two owners or an allocation of a
// watched size is made. Off, each event costs one relaxed load.
struct ChunkEvent { uint64_t seq; double time; uint64_t handle; const char* what; const void* pool; int ordinary; uint64_t a, b; const void* thread; };
constexpr size_t chunk_log_events = 6000000;
std::atomic<bool> chunk_log_on{false};
std::mutex& chunk_log_lock = *new std::mutex;
std::deque<ChunkEvent>& chunk_log = *new std::deque<ChunkEvent>;
std::vector<size_t>& chunk_log_watched = *new std::vector<size_t>;
uint64_t chunk_log_seq = 0;
const char* chunk_log_violation = nullptr;
uint64_t chunk_log_violating = 0;  // the chunk of the last violation
void (*chunk_log_callback)(const char*, uint64_t, uint64_t) = nullptr;
const auto chunk_log_begin = std::chrono::steady_clock::now();
void log_chunk(uint64_t handle, const char* what, const void* pool = nullptr, int ordinary = -1, uint64_t a = 0, uint64_t b = 0);

std::mutex& lock = *new std::mutex;
size_t large_threshold = 256ull << 20, chunk_size = 32ull << 20;
size_t mid_threshold = 4ull << 20;
constexpr size_t ordinary_threshold = 2ull << 20;  // ordinary 2-4 MiB buffers share arenas instead of growing the driver pool
constexpr size_t default_range_budget = 64;  // free large ranges an ordinary pool keeps (trim_free_ranges)
size_t vram_headroom = 256ull << 20;  // left free by chunks and the mid-size pool: driver (kernel modules, local memory), other libraries
size_t small_headroom = 64ull << 20;  // left free by the small blocks, which may use the rest (spilled tensors still need small ones)
bool spill = false;  // allocations that VRAM has no room for go to pinned system RAM instead of failing
bool driver_spill = false;  // and when RAM is short for that, to the driver's own allocation, as with PyTorch's allocator (alloc_driver)
int64_t vram_limit = 0;  // vmm_set_vram_limit: VRAM this process may reserve, 0 for the GPU's (emulates a smaller GPU: a hard limit, unlike
                         // another process holding VRAM, which Windows pages out of the GPU when it is idle)
std::atomic<size_t> debug_threshold{0};
int64_t (*debug_origin)(size_t, int) = nullptr;  // set once, never cleared: a thread may still call it while a recording stops
int64_t (*pressure_callback)(size_t, int) = nullptr;  // vmm_set_pressure_callback: frees memory the application can do without
void (*oom_thrower)(const char*) = nullptr;  // vmm_set_oom_thrower: throws PyTorch's own out of memory error (oom_error.cpp)
thread_local bool in_pressure_callback = false;
thread_local bool pool_spill_later = false;  // a warmup's attempt before its last one: its pool does not spill yet (see vmm_alloc)
thread_local bool capture_spill_later = false;  // vmm_capture_spill_later: this thread's captures do not spill (they end, memory is freed, they are made again)
thread_local bool in_debug_origin = false;
int64_t debug_phase = 0, debug_seq = 0;
std::chrono::steady_clock::time_point debug_t0;
size_t small_cache_max = 1ull << 20, small_cache_limit = 256ull << 20;  // sizes cached per stream, total cached per device
std::unordered_map<int, Device>& devices = *new std::unordered_map<int, Device>;
std::mutex& retired_lock = *new std::mutex;  // stale ranges are unmapped by a background thread: unmapping takes about 1 ms per GB on Windows
std::condition_variable& retired_ready = *new std::condition_variable;
std::condition_variable& retired_unmapped = *new std::condition_variable;  // notified when no stale range is left to unmap
std::deque<Stale>& retired = *new std::deque<Stale>;
size_t unmaps_pending = 0;  // stale ranges queued or being unmapped
std::atomic<long long> unmapped_ranges{0}, unmap_us{0};  // what the thread unmapped since the library loaded, and the microseconds it took (vmm_range_stats)
// chunks with a stale mapping queued: removing another mapping of a chunk while the thread removes one corrupts the driver's heap
std::unordered_map<CUmemGenericAllocationHandle, int>& unmapping_chunks = *new std::unordered_map<CUmemGenericAllocationHandle, int>;
bool unmapper_started = false;

struct RelaxedCapture {  // allocation calls stay allowed in this thread while a stream captures, as PyTorch does for cudaMalloc
    int mode = CU_STREAM_CAPTURE_MODE_RELAXED;
    bool active;
    explicit RelaxedCapture(bool needed) : active(needed) {
        if (active) cu.ThreadExchangeStreamCaptureMode(&mode);
    }
    ~RelaxedCapture() {
        if (active) cu.ThreadExchangeStreamCaptureMode(&mode);
    }
};

bool any_capture() {
    for (auto& entry : devices)
        if (!entry.second.captures.empty()) return true;
    return false;
}

// A capture records on some device. A warmup alone runs eagerly: its allocations may synchronize to reuse memory and make the application
// free memory, as ordinary ones do, while those of a capture only take memory that needs neither.
bool capture_running() {
    for (auto& entry : devices)
        for (auto& capture : entry.second.captures)
            if (!capture.warmup) return true;
    return false;
}

// Comparison switch, MMGP_LEGACY_GRAPH_SHORTAGES=1: a warmup recovers nothing and frees nothing, as a capture, and its pool spills at once
const bool legacy_graph_shortages = [] { const char* value = std::getenv("MMGP_LEGACY_GRAPH_SHORTAGES"); return value && *value == '1'; }();

// Comparison switch, MMGP_VRAM_RANGE_BUDGET: the free large ranges an ordinary pool may keep (trim_free_ranges), 0 for no limit (they are
// only released with the cached memory, as before)
const long long range_budget_env = [] { const char* value = std::getenv("MMGP_VRAM_RANGE_BUDGET"); return value && *value ? atoll(value) : -1ll; }();

bool recovery_allowed() {  // the device may be synchronized to recover memory, and the application asked to free some
    return legacy_graph_shortages ? !any_capture() : !capture_running();
}

Event record_event(CUstream stream) {
    CUevent event = nullptr;
    cu.EventCreate(&event, CU_EVENT_DISABLE_TIMING);
    cu.EventRecord(event, stream);
    return Event(event, [](CUevent e) { cu.EventDestroy(e); });
}

void stream_wait(CUstream stream, const Event& event) {
    if (event) cu.StreamWaitEvent(stream, event.get(), 0);
}

bool capturing(CUstream stream) {
    int status = CU_STREAM_CAPTURE_STATUS_NONE;
    cu.StreamIsCapturing(stream, &status);
    return status != CU_STREAM_CAPTURE_STATUS_NONE;
}

// A capture can fork work onto other streams (fork/join branches of one graph). The graph runs the kernels of different streams concurrently
// and orders them only where the streams join, so memory freed on one stream of the capture cannot go to an allocation of another before
// the capture ends: nothing would order the second stream's writes after the first stream's last reads. As PyTorch's allocator keeps a
// stream's free memory to that stream, the bytes of a block allocated and freed during a capture stay its stream's until the capture ends
// (Pool::reserved, address ranges beside the blocks, which merge as usual), and so do the physical chunks they leave, which other mappings of
// the pool could take (PoolUse::reserved, MIXED once several streams have left memory on one). Memory freed before the capture, or never used
// by it, stays free for every stream. A single-stream capture reserves everything for its only stream: its reuse is unchanged.
CUstream const MIXED = reinterpret_cast<CUstream>(~uintptr_t(0));

bool reserved_for_other(CUstream reserved, CUstream stream) { return reserved && reserved != stream; }

// A graph loop's body stream -> the capture stream it is recorded within (mmgp.graph_loop): the loop's node runs after the capture's nodes
// before it and before those after it, so the body's allocations take, and leave, the capture stream's memory as that stream's own
std::unordered_map<CUstream, CUstream> capture_stream_aliases;

// at the address where its memory was left, the reserved ranges there apply; elsewhere, the chunk's reservation
bool chunk_reserved_elsewhere(const PoolUse& use, CUstream stream, CUdeviceptr mapping) { return reserved_for_other(use.reserved, stream) && use.mapping != mapping; }

void reserve_range(std::map<CUdeviceptr, std::pair<CUdeviceptr, CUstream>>& ranges, CUdeviceptr start, CUdeviceptr end, CUstream stream) {
    auto it = ranges.upper_bound(start);  // merged with the ranges of the same stream it touches (other streams' never overlap it)
    if (it != ranges.begin()) {
        auto previous = std::prev(it);
        if (previous->second.second == stream && previous->second.first >= start) {
            start = previous->first;
            end = std::max(end, previous->second.first);
            it = ranges.erase(previous);
        }
    }
    while (it != ranges.end() && it->first <= end && it->second.second == stream) {
        end = std::max(end, it->second.first);
        it = ranges.erase(it);
    }
    ranges[start] = {end, stream};
}

// 0 when [start, end) holds no memory that another stream of a running capture freed, else the end of the last such range in it
CUdeviceptr reserved_until(const std::map<CUdeviceptr, std::pair<CUdeviceptr, CUstream>>& ranges, CUdeviceptr start, CUdeviceptr end, CUstream stream) {
    if (ranges.empty()) return 0;
    CUdeviceptr until = 0;
    auto it = ranges.upper_bound(start);
    if (it != ranges.begin()) --it;
    for (; it != ranges.end() && it->first < end; ++it)
        if (it->second.first > start && it->second.second != stream) until = it->second.first;
    return until;
}

unsigned long long pool_attribute(CUmemoryPool pool, int attribute) {
    unsigned long long value = 0;
    if (pool) cu.MemPoolGetAttribute(pool, attribute, &value);
    return value;
}

int64_t reserved_now(const Device& d) {
    unsigned long long driver_pools = pool_attribute(d.small_pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT) + pool_attribute(d.mid_pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    return d.chunks_total * static_cast<int64_t>(chunk_size) + static_cast<int64_t>(driver_pools) + d.pools_bytes + d.held_bytes;
}

void trim_pools(Device& d) {
    cu.MemPoolTrimTo(d.small_pool, 0);
    cu.MemPoolTrimTo(d.mid_pool, 0);
    d.small_seen = pool_attribute(d.small_pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    d.mid_seen = pool_attribute(d.mid_pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
}

// With Windows' driver model (also under WSL) the driver commits memory beyond the GPU's own, in shared GPU memory, and can fail later
// when it cannot make it resident: that error is permanent, the CUDA context is lost with all its VRAM. New memory is only taken while
// the GPU has room for it (and the headroom); otherwise the allocation fails, which raises an out of memory error, or in spill mode
// spills (alloc_spilled, then as a last resort alloc_driver, which accepts that risk as PyTorch's allocator does).
// The free VRAM the driver reports is this process' budget, which on Windows ignores the VRAM used by other processes (a second WanGP,
// Deepy, ComfyUI, a game): NVML's free memory of the whole GPU is checked too. NVML only counts memory once written: it is read at most
// every 2 s, when this process' allocations have normally been written, and the allocator's own growth since is subtracted.
// An allocation that would fail anyway is tried once more without it (beyond_gpu): Windows pages the VRAM of idle processes out.
enum Refusal : int { REFUSED_BY_BUDGET = 1, REFUSED_BY_GPU, REFUSED_BY_LIMIT, REFUSED_BY_DRIVER, REFUSED_ADDRESS_RANGE, REFUSED_MAPPING };

// On Windows this process' budget is read from DXGI (budget - usage, what Windows manages residency by), not from the driver's free memory:
// once a CUDA memory pool holds memory, the driver also limits that figure to the addresses left in a window the pools may grow into,
// which address ranges without memory behind them (this allocator's arenas, RAM registered in pieces) shrink: by up to half of the VRAM,
// while allocations still succeed.
void* dxgi_adapter(CUdevice dev) {
#ifdef _WIN32
    char luid[8];
    unsigned mask = 0;
    if (!cu.DeviceGetLuid || cu.DeviceGetLuid(luid, &mask, dev) != CUDA_SUCCESS) return nullptr;
    HMODULE library = LoadLibraryA("dxgi.dll");
    auto create = library ? reinterpret_cast<HRESULT (WINAPI*)(REFIID, void**)>(GetProcAddress(library, "CreateDXGIFactory1")) : nullptr;
    IDXGIFactory4* factory = nullptr;
    if (!create || FAILED(create(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) return nullptr;
    LUID id;
    memcpy(&id, luid, sizeof(id));
    IDXGIAdapter3* adapter = nullptr;
    if (FAILED(factory->EnumAdapterByLuid(id, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter)))) adapter = nullptr;
    factory->Release();
    return adapter;
#else
    return nullptr;
#endif
}

size_t process_free(const Device& d) {  // VRAM this process may still take: its DXGI budget on Windows, otherwise the driver's free memory
    size_t free_bytes = 0, total = 0;
#ifdef _WIN32
    DXGI_QUERY_VIDEO_MEMORY_INFO info;
    if (d.dxgi_adapter && SUCCEEDED(static_cast<IDXGIAdapter3*>(d.dxgi_adapter)->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
        return info.Budget > info.CurrentUsage ? static_cast<size_t>(info.Budget - info.CurrentUsage) : 0;
#endif
    cu.MemGetInfo(&free_bytes, &total);
    return free_bytes;
}

int64_t process_usage(const Device& d) {  // VRAM this process holds: on Windows what DXGI counts for it (its CUDA context included), otherwise the allocator's reservations
#ifdef _WIN32
    DXGI_QUERY_VIDEO_MEMORY_INFO info;
    if (d.dxgi_adapter && SUCCEEDED(static_cast<IDXGIAdapter3*>(d.dxgi_adapter)->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
        return static_cast<int64_t>(info.CurrentUsage);
#endif
    return reserved_now(d);
}

int64_t room_now(Device& d, int* bound = nullptr) {  // bound: the Refusal of the smallest of the limits
    size_t free_bytes = process_free(d);
    int64_t room = static_cast<int64_t>(free_bytes);
    int smallest = REFUSED_BY_BUDGET;
    if (d.nvml_device && !d.beyond_gpu) {
        int64_t reserved = reserved_now(d);
        auto now = std::chrono::steady_clock::now();
        NvmlMemory info;
        if (now - d.nvml_read > std::chrono::seconds(2) && nvml.DeviceGetMemoryInfo(d.nvml_device, &info) == 0) {
            d.nvml_free = static_cast<int64_t>(info.free);
            d.nvml_reserved = reserved;
            d.nvml_read = now;
        }
        if (d.nvml_read != std::chrono::steady_clock::time_point{} && d.nvml_free - (reserved - d.nvml_reserved) < room) {
            room = d.nvml_free - (reserved - d.nvml_reserved);
            smallest = REFUSED_BY_GPU;
        }
    }
    if (vram_limit && vram_limit - reserved_now(d) < room) {
        room = vram_limit - reserved_now(d);
        smallest = REFUSED_BY_LIMIT;
    }
    if (bound) *bound = smallest;
    return room;
}

void refuse(Device& d, int refusal, size_t bytes, size_t headroom, CUresult result = CUDA_SUCCESS) {
    d.refusal = refusal;
    d.refused_need = static_cast<int64_t>(bytes + headroom);
    d.refused_headroom = static_cast<int64_t>(headroom);
    d.refused_result = static_cast<int>(result);
}

bool vram_short(Device& d, size_t bytes, size_t headroom = vram_headroom) {
    int bound;
    if (room_now(d, &bound) >= static_cast<int64_t>(bytes + headroom)) return false;
    refuse(d, bound, bytes, headroom);
    return true;
}

CUresult create_chunk(Device& d, CUmemGenericAllocationHandle* handle, size_t missing) {
    // the free VRAM the driver reports only counts chunks once mapped: the room is checked for all the chunks the range still misses
    if (vram_short(d, missing * chunk_size)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult result = cu.MemCreate(handle, chunk_size, &d.prop, 0);
    if (result != CUDA_SUCCESS) refuse(d, REFUSED_BY_DRIVER, missing * chunk_size, vram_headroom);
    return result;
}

CUresult pool_alloc(Device& d, CUdeviceptr* dptr, size_t size, CUmemoryPool pool, CUstream stream) {
    // a driver pool may only grow while the GPU has room: checked before, as a block given back after growing past the room stays reserved
    // in the pool, where the next allocation would take it; and after, for a growth that fragmentation caused
    size_t headroom = pool == d.mid_pool ? vram_headroom : small_headroom;
    unsigned long long& seen = pool == d.mid_pool ? d.mid_seen : d.small_seen;
    unsigned long long reserved = pool_attribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    if (reserved - pool_attribute(pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT) < size && vram_short(d, size, headroom)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult result = cu.MemAllocFromPoolAsync(dptr, size, pool, stream);
    if (result != CUDA_SUCCESS) refuse(d, REFUSED_BY_DRIVER, size, headroom);
    reserved = pool_attribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    bool grew = reserved > seen;
    seen = reserved;
    if (grew) d.peak_reserved = std::max(d.peak_reserved, reserved_now(d));
    if (result == CUDA_SUCCESS && grew && vram_short(d, 0, headroom)) {  // the pool grew past the GPU's room: the block goes back, the next trim releases it
        d.refused_need += static_cast<int64_t>(size);
        cu.MemFreeAsync(*dptr, stream);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    return result;
}

void count(Device& d, int64_t delta) {
    d.allocated += delta;
    d.peak_allocated = std::max(d.peak_allocated, d.allocated);
    d.mark_peak = std::max(d.mark_peak, d.allocated);
    d.probe_peak = std::max(d.probe_peak, d.allocated - d.weights);
    d.work_peak = std::max(d.work_peak, d.allocated - d.weights);
}

void mark_weight(Device& d, CUdeviceptr ptr, int64_t size) {  // an allocation of a weights scope, already in Device::weights
    auto pooled = d.pool_of.find(ptr);
    if (pooled != d.pool_of.end()) { d.pools.at(pooled->second).blocks.at(ptr).weight = size; return; }
    auto it = d.live.find(ptr);
    if (it != d.live.end()) { it->second.weight = size; return; }
    auto small = d.live_small.find(ptr);
    if (small != d.live_small.end()) { small->second.weight = size; return; }
    auto spilled = d.live_spilled.find(ptr);
    if (spilled != d.live_spilled.end()) { spilled->second.weight = size; return; }
    d.weights -= size;  // a record of another kind: not counted
}

void nap() {  // about a millisecond
#ifdef _WIN32
    Sleep(1);
#else
    struct timespec pause = {0, 1000000};
    nanosleep(&pause, nullptr);
#endif
}

void unmap_retired() {
    int mode = CU_STREAM_CAPTURE_MODE_RELAXED;  // never invalidates the CUDA graph captures of other threads
    cu.ThreadExchangeStreamCaptureMode(&mode);
    CUcontext current = nullptr;
    std::unique_lock<std::mutex> guard(retired_lock);
    for (;;) {
        retired_ready.wait(guard, [] { return !retired.empty(); });
        Stale range = std::move(retired.front());
        retired.pop_front();
        guard.unlock();
        if (range.context != current) cu.CtxSetCurrent(current = range.context);
        // the thread sleeps while the GPU works: the driver's own wait (cuEventSynchronize) spins, a core busy for as long as ranges come
        while (range.freed && cu.EventQuery(range.freed.get()) == CUDA_ERROR_NOT_READY) nap();
        auto begun = std::chrono::steady_clock::now();
        cu.MemUnmap(range.va, range.size);
        if (range.done) range.done->store(true);
        else cu.MemAddressFree(range.va, range.size);
        unmap_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begun).count();
        ++unmapped_ranges;
        range.freed.reset();
        guard.lock();
        for (auto handle : range.chunks)
            if (--unmapping_chunks[handle] == 0) unmapping_chunks.erase(handle);
        if (--unmaps_pending == 0) retired_unmapped.notify_all();
    }
}

void log_chunk(uint64_t handle, const char* what, const void* pool, int ordinary, uint64_t a, uint64_t b) {
    if (!chunk_log_on.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> guard(chunk_log_lock);
    chunk_log.push_back({++chunk_log_seq, std::chrono::duration<double>(std::chrono::steady_clock::now() - chunk_log_begin).count(), handle, what, pool, ordinary, a, b, &thread_tag});
    if (chunk_log.size() > chunk_log_events) chunk_log.pop_front();
}

void retire(Stale range) {
    if (chunk_log_on.load(std::memory_order_relaxed)) for (auto handle : range.chunks) log_chunk((uint64_t)handle, "retire stale mapping", nullptr, -1, range.va, range.freed ? 1 : 0);
    {
        std::lock_guard<std::mutex> guard(retired_lock);
        for (auto handle : range.chunks) ++unmapping_chunks[handle];
        retired.push_back(std::move(range));
        ++unmaps_pending;
    }
    retired_ready.notify_one();
}

// A thread that has made no CUDA runtime call has no current context (PyTorch only calls cudaSetDevice to change the device), and the driver
// calls of the allocator fail there (no free VRAM is reported): the device's primary context is made current, as the runtime does on a
// thread's first call
void bind_context(const Device& d) {
    CUcontext current = nullptr;
    if (cu.CtxGetCurrent(&current) == CUDA_SUCCESS && current == nullptr) cu.CtxSetCurrent(d.context);
}

Device& device_state(int index) {  // created by the first allocation on a device
    auto found = devices.find(index);
    if (found != devices.end()) {
        bind_context(found->second);
        return found->second;
    }
    load_driver();
    Device& d = devices[index];
    d.prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    d.prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.prop.location.id = index;
    d.access.location = d.prop.location;
    d.access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUdevice dev;
    cu.DeviceGet(&dev, index);
    d.dxgi_adapter = dxgi_adapter(dev);
    cu.DevicePrimaryCtxRetain(&d.context, dev);  // PyTorch's context, kept for the life of the process
    bind_context(d);
    cu.DeviceGetDefaultMemPool(&d.small_pool, dev);
    d.range_budget = range_budget_env == 0 ? ~size_t(0) : range_budget_env > 0 ? static_cast<size_t>(range_budget_env) : default_range_budget;
    CUmemPoolProps mid_props = {};
    mid_props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    mid_props.location = d.prop.location;
    cu.MemPoolCreate(&d.mid_pool, &mid_props);
    CUmemAllocationProp host = d.prop;
    host.location = {CU_MEM_LOCATION_TYPE_HOST, 0};
    if (cu.MemGetAllocationGranularity(&d.host_granularity, &host, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) d.host_granularity = 0;
    char bus_id[32] = {};
    if (load_nvml() && cu.DeviceGetPCIBusId(bus_id, sizeof(bus_id), dev) == CUDA_SUCCESS && nvml.DeviceGetHandleByPciBusId(bus_id, &d.nvml_device) != 0)
        d.nvml_device = nullptr;
    for (CUmemoryPool pool : {d.small_pool, d.mid_pool}) {
        unsigned long long keep = ~0ull;  // the pools keep their memory between synchronizations, like a caching allocator
        cu.MemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &keep);
        int no = 0;  // like PyTorch, memory freed on another stream is not reused before that stream has finished with it
        cu.MemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES, &no);
    }
    if (!unmapper_started) {
#ifdef _WIN32
        std::thread(unmap_retired).detach();
#else
        pthread_t thread;
        pthread_create(&thread, nullptr, [](void*) -> void* { unmap_retired(); return nullptr; }, nullptr);
        pthread_detach(thread);
#endif
        unmapper_started = true;
    }
    return d;
}

size_t small_size(size_t size) {  // the smallest sizes are rounded so that cached blocks serve similar requests
    return size <= small_cache_max ? (size + 511) & ~size_t(511) : size;
}

void free_small_cache(Device& d) {  // after a synchronization: no work is pending on cached blocks
    for (auto& lists : d.small_cache)
        for (auto& sized : lists.second)
            for (auto ptr : sized.second) cu.MemFreeAsync(ptr, nullptr);
    d.small_cache.clear();
    if (d.small_cached) cu.CtxSynchronize();  // the driver pools only give back the frees a synchronization has observed
    d.small_cached = 0;
}

void release_eager_cached_memory(Device& d);

void trim_weights_pools(Device& d);

void release_cached_memory(Device& d) {  // after a device synchronization: everything free goes back to the driver
    {   // chunks may still be mapped by stale ranges: unmapping or releasing them while the thread unmaps those corrupts the driver's heap
        std::unique_lock<std::mutex> guard(retired_lock);
        retired_unmapped.wait(guard, [] { return unmaps_pending == 0; });
    }
    for (auto& range : d.cached) {
        cu.MemUnmap(range.va, range.size);
        cu.MemAddressFree(range.va, range.size);
        for (auto h : range.chunks) cu.MemRelease(h);
        d.chunks_total -= static_cast<int64_t>(range.chunks.size());
    }
    d.cached.clear();
    for (auto& s : d.spare) cu.MemRelease(s.handle);
    d.chunks_total -= static_cast<int64_t>(d.spare.size());
    d.spare.clear();
    free_small_cache(d);
    trim_pools(d);
    release_eager_cached_memory(d);
    trim_weights_pools(d);
}

bool reusable(const Event& freed, CUstream owner, CUstream stream) {  // without making the stream wait for work queued on another stream
    return owner == stream || !freed || cu.EventQuery(freed.get()) == CUDA_SUCCESS;
}

// Spilled tensors are pinned: system RAM that nothing else can use and the OS cannot page out. A new spill is refused when it would
// leave less than a tenth of the RAM (at least 4 GiB) available: the driver's own allocation is tried instead (alloc_driver).
void ram_info(unsigned long long& total, unsigned long long& available) {
#ifdef _WIN32
    MEMORYSTATUSEX status = {};
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    total = status.ullTotalPhys;
    available = status.ullAvailPhys;
#else
    total = available = 0;
    FILE* meminfo = fopen("/proc/meminfo", "r");
    char line[256];
    while (meminfo && fgets(line, sizeof(line), meminfo)) {
        unsigned long long kb = 0;
        if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) total = kb << 10;
        else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) available = kb << 10;
    }
    if (meminfo) fclose(meminfo);
#endif
}

unsigned long long ram_margin(unsigned long long total) {
    return std::max(4ull << 30, total / 10);
}

void (*ram_release)() = nullptr;  // vmm_set_ram_release: the MMGP RAM allocator gives back the freed blocks it keeps (ram_alloc.cpp)

bool ram_short(size_t bytes) {
    unsigned long long total, available;
    ram_info(total, available);
    if (available >= bytes + ram_margin(total) || ram_release == nullptr) return available < bytes + ram_margin(total);
    ram_release();  // no CUDA call, no Python: safe here, also during a graph capture
    ram_info(total, available);
    return available < bytes + ram_margin(total);
}

void release_spill_cache(Device& d) {  // after a synchronization: unmapping the range frees its system RAM
    for (auto& entry : d.spill_cache) {
        cu.MemUnmap(entry.first, entry.second.size);
        cu.MemAddressFree(entry.first, entry.second.size);
        d.spilled_bytes -= static_cast<int64_t>(entry.second.size);
    }
    d.spill_cache.clear();
}

void* alloc_spilled(Device& d, size_t size, CUstream stream) {
    // Spill mode, VRAM has no room for the tensor: it goes to pinned system RAM mapped into the GPU's address space (read and written
    // over PCIe), explicitly rather than through the Windows driver's fallback, which can lose the CUDA context when it fails.
    if (!d.host_granularity) return nullptr;
    d.spill_tried = true;
    size_t mapped = (size + d.host_granularity - 1) / d.host_granularity * d.host_granularity;
    for (auto it = d.spill_cache.begin(); it != d.spill_cache.end(); ++it) {  // a freed spilled tensor of the same size: no new pinning
        if (it->second.size == mapped && reusable(it->second.freed, it->second.stream, stream)) {
            CUdeviceptr va = it->first;
            d.live_spilled[va] = {mapped, stream, nullptr};
            d.spill_cache.erase(it);
            return reinterpret_cast<void*>(va);
        }
    }
    CUmemAllocationProp host = d.prop;
    host.location = {CU_MEM_LOCATION_TYPE_HOST, 0};
    CUmemGenericAllocationHandle handle;
    CUresult result = ram_short(mapped) ? CUDA_ERROR_OUT_OF_MEMORY : cu.MemCreate(&handle, mapped, &host, 0);
    if (result != CUDA_SUCCESS && !d.spill_cache.empty() && recovery_allowed()) {  // the cached spills of other sizes give their RAM back
        cu.CtxSynchronize();
        release_spill_cache(d);
        result = ram_short(mapped) ? CUDA_ERROR_OUT_OF_MEMORY : cu.MemCreate(&handle, mapped, &host, 0);
    }
    if (result != CUDA_SUCCESS) return nullptr;
    CUdeviceptr va = 0;
    if ((result = cu.MemAddressReserve(&va, mapped, 0, 0, 0)) != CUDA_SUCCESS) {
        refuse(d, REFUSED_ADDRESS_RANGE, mapped, 0, result);
        cu.MemRelease(handle);
        return nullptr;
    }
    const char* fault = std::getenv("MMGP_VRAM_FAIL_SPILL_MAPPING");  // tests: "access" refuses the access to the mapping, anything else the mapping
    bool no_access = fault && !std::strcmp(fault, "access");
    result = fault && *fault && !no_access ? CUDA_ERROR_OUT_OF_MEMORY : cu.MemMap(va, mapped, 0, handle, 0);
    cu.MemRelease(handle);  // the memory is freed when the range is unmapped, or here when it could not be mapped
    if (result == CUDA_SUCCESS && (result = no_access ? CUDA_ERROR_OUT_OF_MEMORY : cu.MemSetAccess(va, mapped, &d.access, 1)) != CUDA_SUCCESS) cu.MemUnmap(va, mapped);
    if (result != CUDA_SUCCESS) {  // an address with nothing mapped would fail at its first use (an illegal memory access): the spill is refused
        d.spill_mapping = static_cast<int>(result);
        cu.MemAddressFree(va, mapped);
        return nullptr;
    }
    d.live_spilled[va] = {mapped, stream, nullptr};
    d.spilled_bytes += static_cast<int64_t>(mapped);
    return reinterpret_cast<void*>(va);
}

void* alloc_driver(Device& d, size_t size, CUstream stream) {
    // Spill mode, last resort (RAM too short to pin a spill): the driver's own allocation, as PyTorch's allocator makes it. With Windows'
    // driver model (also under WSL) it may go beyond the VRAM, to shared GPU memory, which pageable system RAM backs: what PyTorch's
    // allocator would have done. The memory this allocator keeps free first goes back to the driver, which may then place it in VRAM.
    if (recovery_allowed()) {
        cu.CtxSynchronize();
        release_cached_memory(d);
    }
    CUdeviceptr dptr = 0;
    if (cu.MemAlloc(&dptr, size) != CUDA_SUCCESS) return nullptr;
    d.live_spilled[dptr] = {size, stream, nullptr, true};
    d.driver_spilled += static_cast<int64_t>(size);
    return reinterpret_cast<void*>(dptr);
}

void* alloc_small(Device& d, size_t size, CUstream stream) {
    size = small_size(size);
    if (size <= small_cache_max) {
        auto lists = d.small_cache.find(stream);
        if (lists != d.small_cache.end()) {
            auto sized = lists->second.find(size);
            if (sized != lists->second.end() && !sized->second.empty()) {  // freed earlier on this stream: no ordering needed
                CUdeviceptr dptr = sized->second.back();
                sized->second.pop_back();
                d.small_cached -= static_cast<int64_t>(size);
                d.live_small[dptr] = {size, stream};
                return reinterpret_cast<void*>(dptr);
            }
        }
    }
    CUdeviceptr dptr = 0;
    CUmemoryPool pool = size >= mid_threshold ? d.mid_pool : d.small_pool;
    CUresult result = pool_alloc(d, &dptr, size, pool, stream);
    if (result == CUDA_ERROR_OUT_OF_MEMORY && recovery_allowed()) {  // freed large ranges, spare chunks and cached blocks give their memory back
        ++d.recoveries;
        cu.CtxSynchronize();
        release_cached_memory(d);
        result = pool_alloc(d, &dptr, size, pool, stream);
    }
    if (result != CUDA_SUCCESS) return nullptr;
    d.live_small[dptr] = {size, stream};
    if ((++d.small_calls & 255) == 0) d.peak_reserved = std::max(d.peak_reserved, reserved_now(d));
    return reinterpret_cast<void*>(dptr);
}

void borrow_eager_chunks(Device& d, const Pool* exclude, size_t need, bool known, CUstream ordered, bool others);

// Pool growth takes the memory whose last use has completed, or was queued on the stream that uses the pool's memory in order: the allocating
// stream when it runs eagerly; while it captures, the stream of the warmup it runs in, where its graphs replay. Stream order then runs the
// earlier work first, without the host waiting for it. When VRAM has no room for new chunks, an eager growth also takes the memory freed on
// other streams, the GPU waiting for their work. `taken` keeps where each chunk came from, for a growth that fails.
bool take_pool_chunks(Device& d, std::vector<CUmemGenericAllocationHandle>& chunks, size_t need, Pool& pool, const MempoolId& id,
                      CUstream stream, std::vector<Spare>& taken) {
    bool eager = !capturing(stream), known = eager;
    CUstream ordered = stream;
    for (auto capture = d.captures.rbegin(); !eager && capture != d.captures.rend(); ++capture) {
        if (capture->warmup && capture->id == id && capture->thread == &thread_tag) {
            ordered = capture->stream;
            known = true;
            break;
        }
    }
    auto take = [&](bool others) {
        for (size_t i = 0; i < d.spare.size() && chunks.size() < need;) {
            const Spare& spare = d.spare[i];
            bool ready = !spare.freed || (known && spare.stream == ordered) || cu.EventQuery(spare.freed.get()) == CUDA_SUCCESS;
            if (!ready && !others) { ++i; continue; }
            if (!ready) stream_wait(stream, spare.freed);
            log_chunk((uint64_t)spare.handle, "taken from spare", &pool, pool.ordinary, (uint64_t)stream, spare.freed ? 1 : 0);
            chunks.push_back(spare.handle);
            taken.push_back(spare);
            d.spare[i] = d.spare.back();
            d.spare.pop_back();
        }
        for (auto it = d.cached.begin(); it != d.cached.end() && chunks.size() < need;) {
            bool ready = !it->freed || (known && it->stream == ordered) || cu.EventQuery(it->freed.get()) == CUDA_SUCCESS;
            if (!ready && !others) { ++it; continue; }
            if (!ready) stream_wait(stream, it->freed);
            Range old = std::move(*it);
            it = d.cached.erase(it);
            for (auto handle : old.chunks) {
                if (chunks.size() < need) {
                    chunks.push_back(handle);
                    taken.push_back({handle, old.freed, old.stream});
                } else d.spare.push_back({handle, old.freed, old.stream});
            }
            retire({old.va, old.size, old.freed, d.context, old.chunks});
        }
    };
    if (chunks.size() + d.spare.size() < need) borrow_eager_chunks(d, &pool, need - chunks.size(), known, ordered, false);
    take(false);
    while (chunks.size() < need) {
        CUmemGenericAllocationHandle handle;
        if (create_chunk(d, &handle, need - chunks.size()) != CUDA_SUCCESS) break;
        log_chunk((uint64_t)handle, "new chunk", &pool, pool.ordinary, 0, 0);
        chunks.push_back(handle);
        taken.push_back({handle, nullptr, nullptr});
        ++d.chunks_total;
    }
    if (chunks.size() < need && eager) {  // VRAM has no room for new chunks
        borrow_eager_chunks(d, &pool, need - chunks.size(), known, ordered, true);
        take(true);
    }
    // Spill mode, VRAM has no room: a graph pool maps chunks of pinned system RAM at the addresses it needs (alloc_spilled cannot serve
    // it), owned by the pool until it is destroyed and never given to ordinary allocations. Ordinary pools spill with alloc_spilled.
    bool spills = spill && !pool.ordinary && d.host_granularity && !pool_spill_later;
    d.spill_tried |= chunks.size() < need && spills;
    if (chunks.size() < need && spills && !ram_short((need - chunks.size()) * chunk_size)) {
        CUmemAllocationProp host = d.prop;
        host.location = {CU_MEM_LOCATION_TYPE_HOST, 0};
        while (chunks.size() < need) {
            CUmemGenericAllocationHandle handle;
            if (cu.MemCreate(&handle, chunk_size, &host, 0) != CUDA_SUCCESS) break;
            chunks.push_back(handle);
            taken.push_back({handle, nullptr, nullptr});
            pool.host_chunks.insert(handle);
            d.spilled_bytes += static_cast<int64_t>(chunk_size);
        }
    }
    return chunks.size() == need;
}

bool map_pool_chunks(Device& d, CUdeviceptr start, const std::vector<CUmemGenericAllocationHandle>& chunks) {
    size_t mapped = 0;
    CUresult result = CUDA_SUCCESS;
    for (; mapped < chunks.size(); ++mapped) {
        if ((result = cu.MemMap(start + mapped * chunk_size, chunk_size, 0, chunks[mapped], 0)) != CUDA_SUCCESS) break;
        log_chunk((uint64_t)chunks[mapped], "mapped", nullptr, -1, start + mapped * chunk_size, 0);
    }
    if (mapped == chunks.size() && (result = cu.MemSetAccess(start, mapped * chunk_size, &d.access, 1)) == CUDA_SUCCESS) return true;
    refuse(d, REFUSED_MAPPING, chunks.size() * chunk_size, 0, result);
    if (mapped) {
        {   // a lent chunk may still have a stale mapping that the thread removes (see unmapping_chunks)
            std::unique_lock<std::mutex> guard(retired_lock);
            retired_unmapped.wait(guard, [] { return unmaps_pending == 0; });
        }
        cu.MemUnmap(start, mapped * chunk_size);
    }
    return false;
}

void pool_takes_chunks(Device& d, size_t count) {
    d.chunks_total -= static_cast<int64_t>(count);
    d.pools_bytes += static_cast<int64_t>(count * chunk_size);
    d.peak_reserved = std::max(d.peak_reserved, reserved_now(d));
}

bool map_shared_pool_chunks(Device& d, Pool& pool, const MempoolId& id, CUstream stream, CUdeviceptr va, size_t need,
                            std::vector<CUmemGenericAllocationHandle>& chunks, const PoolArena* arena = nullptr) {
    for (auto it = pool.available_chunks.begin(); it != pool.available_chunks.end() && chunks.size() < need;) {
        if (arena && arena->mapped.count(*it)) { ++it; continue; }
        if (reserved_for_other(pool.uses.at(*it).reserved, stream)) { ++pool.refused; ++it; continue; }
        chunks.push_back(*it);
        it = pool.available_chunks.erase(it);
    }
    size_t reused = chunks.size(), hosted = pool.host_chunks.size();
    std::vector<Spare> taken;
    if (!take_pool_chunks(d, chunks, need, pool, id, stream, taken) || !map_pool_chunks(d, va, chunks)) {
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i < reused) pool.available_chunks.insert(chunks[i]);
            else if (!pool.host_chunks.erase(chunks[i])) d.spare.push_back(taken[i - reused]);  // still behind the work it waited for
            else {  // system RAM never goes to the spare chunks of ordinary allocations
                cu.MemRelease(chunks[i]);
                d.spilled_bytes -= static_cast<int64_t>(chunk_size);
            }
        }
        return false;
    }
    for (size_t i = reused; i < chunks.size(); ++i) {
        pool.chunks.push_back(chunks[i]);
        pool.uses.emplace(chunks[i], PoolUse{});
    }
    pool.available_chunks.insert(chunks.begin(), chunks.end());
    if (!pool.ordinary) pool_takes_chunks(d, need - reused - (pool.host_chunks.size() - hosted));
    else d.peak_reserved = std::max(d.peak_reserved, reserved_now(d));
    return true;
}


bool ensure_eager_arena(Device& d, Pool& pool, const MempoolId& id, CUstream stream, PoolArena& arena, CUdeviceptr start, size_t size) {
    size_t first = (start - arena.va) / chunk_size, last = (start + size - 1 - arena.va) / chunk_size;
    for (size_t i = first; i <= last; ++i) {
        if (arena.chunks[i]) continue;
        std::vector<CUmemGenericAllocationHandle> chunk;
        if (!map_shared_pool_chunks(d, pool, id, stream, arena.va + i * chunk_size, 1, chunk, &arena)) return false;
        arena.chunks[i] = chunk[0];
        arena.mapped.insert(chunk[0]);
        arena.unmapping.erase(i);  // a lent chunk's stale mapping there is gone (pool_chunk_available)
    }
    return true;
}

void log_chunk_use(Pool& pool, CUmemGenericAllocationHandle handle, CUdeviceptr mapping, const PoolUse& use, bool acquire) {
    auto violation = [&](const char* what, const void* owner, int ordinary, uint64_t a, uint64_t b) {
        log_chunk((uint64_t)handle, what, owner, ordinary, a, b);
        chunk_log_violation = what;
        chunk_log_violating = (uint64_t)handle;
    };
    log_chunk((uint64_t)handle, acquire ? "acquire" : "drop", &pool, pool.ordinary, mapping, use.refs);
    if (acquire && use.refs && use.mapping != mapping) violation("VIOLATION live at two addresses in one pool", &pool, pool.ordinary, mapping, use.mapping);
    if (!acquire && use.refs == 0) violation("VIOLATION dropped below zero", &pool, pool.ordinary, mapping, use.mapping);
    if (!acquire) return;
    for (auto& device : devices) {
        for (auto& other : device.second.pools) {
            auto found = other.second.uses.find(handle);
            if (&other.second != &pool && found != other.second.uses.end()) violation("VIOLATION also owned by another pool", &other.second, other.second.ordinary, found->second.refs, found->second.mapping);
        }
        for (auto& spare : device.second.spare) if (spare.handle == handle) violation("VIOLATION acquired while spare", &pool, pool.ordinary, mapping, 0);
    }
}

void use_pool_chunk(Pool& pool, CUmemGenericAllocationHandle handle, CUdeviceptr mapping, bool acquire) {
    PoolUse& use = pool.uses.at(handle);
    if (chunk_log_on.load(std::memory_order_relaxed)) log_chunk_use(pool, handle, mapping, use, acquire);
    if (acquire) {
        if (use.refs++ == 0) {
            use.mapping = mapping;
            pool.available_chunks.erase(handle);
        }
    } else if (--use.refs == 0) pool.available_chunks.insert(handle);
}

void use_pool_arena(Pool& pool, PoolArena& arena, CUdeviceptr start, size_t size, bool acquire) {
    if (!size) return;
    size_t first = (start - arena.va) / chunk_size, last = (start + size - 1 - arena.va) / chunk_size;
    for (size_t i = first; i <= last; ++i) if (arena.chunks[i]) use_pool_chunk(pool, arena.chunks[i], arena.va + i * chunk_size, acquire);
}

bool pool_chunk_available(const Pool& pool, const PoolArena& arena, size_t index, CUstream stream) {
    if (!arena.chunks[index]) {  // unmapped, unless a lent chunk's stale mapping is still there
        if (arena.unmapping.empty()) return true;
        auto slot = arena.unmapping.find(index);
        return slot == arena.unmapping.end() || slot->second->load();
    }
    const PoolUse& use = pool.uses.at(arena.chunks[index]);
    CUdeviceptr mapping = arena.va + index * chunk_size;
    return use.refs ? use.mapping == mapping : !chunk_reserved_elsewhere(use, stream, mapping);
}

CUdeviceptr pool_arena_fit(Pool& pool, const PoolArena& arena, CUdeviceptr start, size_t bytes, size_t size, CUstream stream, bool mapped_only = false) {
    CUdeviceptr end = start + bytes, candidate = start;
    for (CUdeviceptr at = start; at < end;) {
        size_t index = (at - arena.va) / chunk_size;
        CUdeviceptr next = std::min(end, arena.va + (index + 1) * chunk_size);
        if ((mapped_only && !arena.chunks[index]) || !pool_chunk_available(pool, arena, index, stream)) candidate = next;
        else if (next - candidate >= size) {
            CUdeviceptr reserved = reserved_until(pool.reserved, candidate, candidate + size, stream);
            if (!reserved) return candidate;
            ++pool.refused;
            candidate = at = reserved;  // after the other stream's memory, whose chunk is checked again
            continue;
        }
        at = next;
    }
    return 0;
}

bool grow_pool(Device& d, Pool& pool, const MempoolId& id, CUstream stream, PoolArena& arena, size_t bytes) {
    if (!arena.va) {
        size_t free_bytes, total;
        if (cu.MemGetInfo(&free_bytes, &total) != CUDA_SUCCESS) return false;
        arena.capacity = (total + chunk_size - 1) / chunk_size * chunk_size;
        if (CUresult result = cu.MemAddressReserve(&arena.va, arena.capacity, chunk_size, 0, 0); result != CUDA_SUCCESS) {
            arena.va = 0;
            refuse(d, REFUSED_ADDRESS_RANGE, arena.capacity, 0, result);
            return false;
        }
    }
    size_t need = (bytes + chunk_size - 1) / chunk_size;
    if (need * chunk_size > arena.capacity - arena.size) return false;
    std::vector<CUmemGenericAllocationHandle> chunks;
    if (map_shared_pool_chunks(d, pool, id, stream, arena.va + arena.size, need, chunks, &arena)) {
        arena.chunks.insert(arena.chunks.end(), chunks.begin(), chunks.end());
        arena.mapped.insert(chunks.begin(), chunks.end());
        arena.size += need * chunk_size;
        pool.grown[&arena == &pool.arenas[0] ? 0 : 1] += need * chunk_size;
        return true;
    }
    return false;
}

void free_pool(Device& d, CUdeviceptr dptr, const MempoolId& id, bool live = true);

// An idle graph pool (vmm_pool_suspend: graphs kept for later generations) gives its chunks back to the driver and keeps every virtual
// address reserved; resume_pool maps new chunks at the same addresses, in the same layout (a chunk mapped at several addresses gets one
// chunk mapped at all of them), before the pool's next allocation or replay. Its memory is scratch and static buffers the next replay
// writes before reading. While suspended, its structures name the chunks by placeholders, never values the driver may give again.
constexpr CUmemGenericAllocationHandle suspended_chunk = 1ull << 63;
unsigned long long suspended_chunks = 0;
using ChunkNames = std::unordered_map<CUmemGenericAllocationHandle, CUmemGenericAllocationHandle>;

bool pool_chunks_named(const Pool& pool, const ChunkNames& names) {  // every chunk the pool's structures name is one of its own
    auto known = [&](CUmemGenericAllocationHandle handle) { return names.count(handle) != 0; };
    if (pool.uses.size() != names.size() || !std::all_of(pool.available_chunks.begin(), pool.available_chunks.end(), known)) return false;
    for (const auto& use : pool.uses) if (!known(use.first)) return false;
    for (const auto& arena : pool.arenas) {
        if (!arena.unmapping.empty() || !std::all_of(arena.mapped.begin(), arena.mapped.end(), known)) return false;
        for (auto handle : arena.chunks) if (handle && !known(handle)) return false;
    }
    for (const auto& range : pool.large_ranges) if (!std::all_of(range.second.chunks.begin(), range.second.chunks.end(), known)) return false;
    return true;
}

void rename_pool_chunks(Pool& pool, const ChunkNames& names) {
    for (auto& handle : pool.chunks) handle = names.at(handle);
    std::unordered_map<CUmemGenericAllocationHandle, PoolUse> uses;
    for (const auto& use : pool.uses) uses.emplace(names.at(use.first), use.second);
    pool.uses.swap(uses);
    std::set<CUmemGenericAllocationHandle> available;
    for (auto handle : pool.available_chunks) available.insert(names.at(handle));
    pool.available_chunks.swap(available);
    for (auto& arena : pool.arenas) {
        for (auto& handle : arena.chunks) if (handle) handle = names.at(handle);
        std::unordered_set<CUmemGenericAllocationHandle> mapped;
        for (auto handle : arena.mapped) mapped.insert(names.at(handle));
        arena.mapped.swap(mapped);
    }
    for (auto& range : pool.large_ranges) for (auto& handle : range.second.chunks) handle = names.at(handle);
}

std::vector<std::pair<CUdeviceptr, std::vector<CUmemGenericAllocationHandle>>> pool_mappings(const Pool& pool) {  // (address, chunks mapped there)
    std::vector<std::pair<CUdeviceptr, std::vector<CUmemGenericAllocationHandle>>> mappings;
    for (const auto& arena : pool.arenas) {
        for (size_t i = 0; i < arena.chunks.size();) {
            if (!arena.chunks[i]) { ++i; continue; }
            size_t start = i++;
            while (i < arena.chunks.size() && arena.chunks[i]) ++i;
            mappings.push_back({arena.va + start * chunk_size, {arena.chunks.begin() + start, arena.chunks.begin() + i}});
        }
    }
    for (const auto& range : pool.large_ranges) mappings.push_back({range.first, range.second.chunks});
    return mappings;
}

// A pool of model weights (vmm_pool_weights) holds no graph's memory: what it has free is the VRAM of weight buffers the application dropped
// (memory pressure, another preload plan), which goes back to the driver as the free memory of the ordinary pools does, here after a device
// synchronization with no unmapping pending. Its later allocations map chunks again where they need them (ensure_eager_arena). In a suspended
// pool the free chunks are only names (no memory, no mapping): forgotten, with the addresses of its free large ranges.
void trim_weights_pool(Device& d, Pool& pool) {
    if (!pool.weights || pool.available_chunks.empty()) return;
    for (auto range = pool.large_ranges.begin(); range != pool.large_ranges.end();) {
        auto block = pool.blocks.find(range->first);
        if (!block->second.free) { ++range; continue; }
        if (!pool.suspended) cu.MemUnmap(range->first, range->second.size);
        cu.MemAddressFree(range->first, range->second.size);
        auto candidates = pool.free_ranges.equal_range(range->second.size);
        for (auto cached = candidates.first; cached != candidates.second; ++cached) {
            if (cached->second == range->first) { pool.free_ranges.erase(cached); break; }
        }
        pool.blocks.erase(block);
        range = pool.large_ranges.erase(range);
    }
    for (auto& arena : pool.arenas) {
        for (size_t i = 0; i < arena.chunks.size(); ++i) {
            auto handle = arena.chunks[i];
            if (!handle || !pool.available_chunks.count(handle)) continue;
            if (!pool.suspended) cu.MemUnmap(arena.va + i * chunk_size, chunk_size);
            arena.mapped.erase(handle);
            arena.chunks[i] = 0;
        }
    }
    size_t hosted = 0;
    for (auto handle : pool.available_chunks) {
        if (!pool.suspended) {
            log_chunk((uint64_t)handle, "released to the driver (weights pool trimmed)", &pool, 0, 0, 0);
            hosted += pool.host_chunks.erase(handle);
            cu.MemRelease(handle);
        }
        pool.uses.erase(handle);
    }
    if (!pool.suspended) {
        d.pools_bytes -= static_cast<int64_t>((pool.available_chunks.size() - hosted) * chunk_size);
        d.spilled_bytes -= static_cast<int64_t>(hosted * chunk_size);
    }
    pool.chunks.erase(std::remove_if(pool.chunks.begin(), pool.chunks.end(),
                      [&](auto handle) { return pool.available_chunks.count(handle); }), pool.chunks.end());
    pool.available_chunks.clear();
}

void trim_weights_pools(Device& d) {  // after a device synchronization, no unmapping pending (release_cached_memory)
    if (capture_running()) return;
    for (auto& entry : d.pools) trim_weights_pool(d, entry.second);
}

bool suspend_pool(Device& d, Pool& pool, const MempoolId& id) {
    if (pool.suspended) return true;
    if (pool.ordinary || any_capture() || pool.reserved_chunks || !pool.reserved.empty()) return false;
    if (pool.weights) {  // only the chunks of its live buffers come back at its resume
        cu.CtxSynchronize();
        {
            std::unique_lock<std::mutex> guard(retired_lock);
            retired_unmapped.wait(guard, [] { return unmaps_pending == 0; });
        }
        trim_weights_pool(d, pool);
    }
    ChunkNames names;
    for (auto handle : pool.chunks) names.emplace(handle, suspended_chunk | ++suspended_chunks);
    if (names.size() != pool.chunks.size() || !pool_chunks_named(pool, names)) return false;
    cu.CtxSynchronize();  // the replays queued still read the chunks
    {   // as release_pool_memory: no mapping is removed while the thread removes stale ones
        std::unique_lock<std::mutex> guard(retired_lock);
        retired_unmapped.wait(guard, [] { return unmaps_pending == 0; });
    }
    auto pending = std::move(pool.pending);  // escaped warmup outputs read on other streams: that work has completed
    pool.pending.clear();
    for (auto& item : pending) free_pool(d, item.first, id, false);
    for (const auto& mapping : pool_mappings(pool)) cu.MemUnmap(mapping.first, mapping.second.size() * chunk_size);
    size_t hosted = pool.host_chunks.size();
    for (auto handle : pool.chunks) {
        log_chunk((uint64_t)handle, "released to the driver (pool suspended)", &pool, 0, 0, 0);
        cu.MemRelease(handle);
    }
    d.pools_bytes -= static_cast<int64_t>((pool.chunks.size() - hosted) * chunk_size);
    d.spilled_bytes -= static_cast<int64_t>(hosted * chunk_size);
    pool.host_chunks.clear();
    rename_pool_chunks(pool, names);
    pool.suspended = true;
    // its live buffers hold no memory until it resumes: allocated (and weights) count them again then, or not at all if they are freed before
    for (const auto& block : pool.blocks) {
        if (block.second.free) continue;
        pool.hidden_allocated += block.second.requested;
        pool.hidden_weights += block.second.weight;
    }
    d.allocated -= pool.hidden_allocated;
    d.weights -= pool.hidden_weights;
    return true;
}

bool resume_pool(Device& d, Pool& pool, const MempoolId& id, CUstream stream) {
    if (!pool.suspended) return true;
    std::vector<CUmemGenericAllocationHandle> chunks;
    std::vector<Spare> taken;
    auto give_back = [&] {
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (!pool.host_chunks.erase(chunks[i])) d.spare.push_back(taken[i]);
            else {
                cu.MemRelease(chunks[i]);
                d.spilled_bytes -= static_cast<int64_t>(chunk_size);
            }
        }
    };
    size_t need = pool.chunks.size();
    if (!take_pool_chunks(d, chunks, need, pool, id, stream, taken)) {
        give_back();
        return false;
    }
    ChunkNames names, back;
    for (size_t i = 0; i < need; ++i) {
        names.emplace(pool.chunks[i], chunks[i]);
        back.emplace(chunks[i], pool.chunks[i]);
    }
    rename_pool_chunks(pool, names);
    auto mappings = pool_mappings(pool);
    for (size_t mapped = 0; mapped < mappings.size(); ++mapped) {
        if (map_pool_chunks(d, mappings[mapped].first, mappings[mapped].second)) continue;
        for (size_t i = 0; i < mapped; ++i) cu.MemUnmap(mappings[i].first, mappings[i].second.size() * chunk_size);
        rename_pool_chunks(pool, back);
        give_back();
        return false;
    }
    for (auto handle : chunks) log_chunk((uint64_t)handle, "mapped again (pool resumed)", &pool, 0, 0, 0);
    pool.suspended = false;
    pool_takes_chunks(d, need - pool.host_chunks.size());
    d.weights += pool.hidden_weights;
    count(d, pool.hidden_allocated);
    pool.hidden_allocated = pool.hidden_weights = 0;
    return true;
}

// Ordinary pools: a freed large range keeps its addresses and its mappings for the next tensor of its size. Tensors of other sizes use
// its chunks meanwhile, so a request often finds no free range of its size whose chunks are all free and reserves a new one. Left alone,
// the ranges of a long denoising or decode add up to terabytes of reserved addresses, and the driver's reservations slow down with them
// (on Windows each one walks the process' address space). The cost follows the number of ranges kept, not their bytes: in a generation,
// 0.6 to 0.8 ms for a reservation and its mappings with 64 or 128 free ranges kept, 14 ms with 256, 30 ms and more without a limit
// (2.7 TB held by 40 ranges cost nothing). Beyond the budget, the ranges freed longest ago go to the unmapping thread, which removes
// their mappings and frees their addresses once the work queued before on their stream has completed: the allocating thread only
// updates its tables, and the chunks stay the pool's. A denoising step reuses 19 ranges out of 20 as they are, with 64 kept as with all.
void forget_free_range(Pool& pool, Range& range) {
    if (!range.age) return;
    pool.free_by_age.erase(range.age);
    pool.free_virtual -= range.size;
    range.age = 0;
}

void trim_free_ranges(Device& d, Pool& pool) {
    if (!d.captures.empty()) return;  // no event is recorded while a stream captures: at the next range after the capture
    while (pool.free_by_age.size() > d.range_budget) {
        auto range = pool.large_ranges.find(pool.free_by_age.begin()->second);
        auto block = pool.blocks.find(range->first);
        auto candidates = pool.free_ranges.equal_range(range->second.size);
        for (auto cached = candidates.first; cached != candidates.second; ++cached) {
            if (cached->second == range->first) { pool.free_ranges.erase(cached); break; }
        }
        retire({range->first, range->second.size, record_event(block->second.stream), d.context, range->second.chunks});
        forget_free_range(pool, range->second);
        pool.blocks.erase(block);
        pool.large_ranges.erase(range);
        ++pool.trimmed;
        ++d.ranges_released;
    }
}

void* alloc_pool_large(Device& d, const MempoolId& id, size_t size, CUstream stream) {
    Pool& pool = d.pools.at(id);
    size_t need = (size + chunk_size - 1) / chunk_size;
    size_t bytes = need * chunk_size;
    CUdeviceptr dptr = 0;
    auto candidates = pool.free_ranges.equal_range(bytes);
    for (auto it = candidates.first; it != candidates.second; ++it) {
        const auto& chunks = pool.large_ranges.at(it->second).chunks;
        bool available = true;
        for (size_t i = 0; i < chunks.size() && available; ++i)
            available = pool.available_chunks.count(chunks[i]) && !chunk_reserved_elsewhere(pool.uses.at(chunks[i]), stream, it->second + i * chunk_size);
        if (available && reserved_until(pool.reserved, it->second, it->second + bytes, stream)) {
            ++pool.refused;
            available = false;
        }
        if (!available) continue;
        dptr = it->second;
        pool.free_ranges.erase(it);
        forget_free_range(pool, pool.large_ranges.at(dptr));
        d.ranges_reused += pool.ordinary;
        break;
    }
    if (!dptr) {
        if (pool.ordinary) trim_free_ranges(d, pool);
        Range range;
        range.size = bytes;
        auto begun = std::chrono::steady_clock::now();
        CUresult result = cu.MemAddressReserve(&range.va, bytes, chunk_size, 0, 0);
        if (result != CUDA_SUCCESS) {
            range.va = 0;
            refuse(d, REFUSED_ADDRESS_RANGE, bytes, 0, result);
        }
        if (result != CUDA_SUCCESS || !map_shared_pool_chunks(d, pool, id, stream, range.va, need, range.chunks)) {
            if (range.va) cu.MemAddressFree(range.va, bytes);
            return nullptr;
        }
        if (pool.ordinary) {
            ++d.ranges_created;
            d.ranges_created_bytes += static_cast<int64_t>(bytes);
            d.ranges_reserve_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begun).count();
        }
        dptr = range.va;
        pool.grown[2] += bytes;
        pool.large_ranges.emplace(dptr, std::move(range));
    }
    const auto& chunks = pool.large_ranges.at(dptr).chunks;
    for (size_t i = 0; i < chunks.size(); ++i) use_pool_chunk(pool, chunks[i], dptr + i * chunk_size, true);
    pool.blocks[dptr] = {bytes, dptr, false, false, stream, 0, static_cast<int64_t>(size)};
    ++pool.live;
    d.pool_of[dptr] = id;
    return reinterpret_cast<void*>(dptr);
}


void* alloc_pool(Device& d, const MempoolId& id, size_t size, CUstream stream, bool reuse_only = false) {
    if (reuse_only) {
        auto it = d.pools.find(id);
        if (it == d.pools.end() || it->second.suspended || it->second.weights || it->second.ordinary || size >= large_threshold) return nullptr;
    }
    Pool& pool = d.pools[id];
    if (pool.suspended && !resume_pool(d, pool, id, stream)) return nullptr;  // its new chunks first, at the addresses its graphs use
    for (size_t i = 0; i < pool.pending.size();) {
        if (cu.EventQuery(pool.pending[i].second.get()) != CUDA_SUCCESS) { ++i; continue; }
        CUdeviceptr ready = pool.pending[i].first;
        pool.pending.erase(pool.pending.begin() + static_cast<std::ptrdiff_t>(i));
        free_pool(d, ready, id, false);
    }
    if (size >= large_threshold) return alloc_pool_large(d, id, size, stream);
    size = (size + 511) & ~size_t(511);
    bool small = size < mid_threshold;
    PoolFree& free_set = small ? pool.free_small : pool.free_large;
    PoolArena& arena = pool.arenas[small ? 0 : 1];
    CUdeviceptr dptr = 0, block_start = 0;
    // Lending ordinary chunks leaves virtual holes in the free list. A smaller virtual fit can need new
    // physical memory even while a larger mapped fit is idle. Prefer a backed fit before remapping a hole.
    bool gaps = pool.ordinary && arena.mapped.size() < arena.chunks.size() && !pool.available_chunks.empty();
    auto first = free_set.lower_bound({size, 0});
    for (int mapped = gaps; mapped >= 0 && !dptr; --mapped) {
        for (auto fit = first; fit != free_set.end(); ++fit) {
            dptr = pool_arena_fit(pool, arena, fit->second, fit->first, size, stream, mapped != 0);
            if (!dptr) continue;
            block_start = fit->second;
            free_set.erase(fit);
            break;
        }
    }
    if (!dptr) {
        if (reuse_only) return nullptr;
        auto tail = pool.blocks.lower_bound(arena.va + arena.size);
        size_t available = 0;
        if (tail != pool.blocks.begin()) {
            --tail;
            if (tail->second.free && tail->second.segment == arena.va && tail->first + tail->second.size == arena.va + arena.size) {
                block_start = tail->first;
                CUdeviceptr at = arena.va + arena.size;
                while (at > block_start && pool_chunk_available(pool, arena, (at - 1 - arena.va) / chunk_size, stream))
                    at = std::max(block_start, arena.va + ((at - 1 - arena.va) / chunk_size) * chunk_size);
                if (CUdeviceptr reserved = reserved_until(pool.reserved, at, arena.va + arena.size, stream)) at = reserved;  // another stream's memory
                available = arena.va + arena.size - at;
            }
        }
        size_t previous = arena.size;
        // Protect the reusable tail while growth borrows chunks from other mappings.
        CUdeviceptr start = arena.va + previous - available;
        use_pool_arena(pool, arena, start, available, true);
        bool grown = grow_pool(d, pool, id, stream, arena, size - available);
        use_pool_arena(pool, arena, start, available, false);
        if (!grown) return nullptr;
        dptr = arena.va + previous - available;
        if (block_start) {
            free_set.erase({tail->second.size, block_start});
            tail->second.size += arena.size - previous;
        } else {
            block_start = arena.va + previous;
            pool.blocks[block_start] = {arena.size - previous, arena.va, small, true};
        }
    }
    if ((pool.ordinary || pool.weights) && !ensure_eager_arena(d, pool, id, stream, arena, dptr, size)) {
        free_set.insert({pool.blocks.at(block_start).size, block_start});
        return nullptr;
    }
    if (dptr != block_start) {
        PoolBlock& prefix = pool.blocks.at(block_start);
        pool.blocks[dptr] = {prefix.size - (dptr - block_start), prefix.segment, small, true};
        prefix.size = dptr - block_start;
        free_set.insert({prefix.size, block_start});
    }
    PoolBlock& block = pool.blocks[dptr];
    if (block.size - size >= 512) {  // the rest of the block stays free
        CUdeviceptr rest = dptr + size;
        pool.blocks[rest] = {block.size - size, block.segment, small, true};
        free_set.insert({block.size - size, rest});
        block.size = size;
    }
    block.free = false;
    block.stream = stream;
    use_pool_arena(pool, arena, dptr, size, true);
    ++pool.live;
    d.pool_of[dptr] = id;
    return reinterpret_cast<void*>(dptr);
}

void release_pool_memory(Device& d, std::map<MempoolId, Pool>::iterator pool) {  // no graph uses the pool and none of its memory is live
    if (any_capture()) return;  // retire after the outer capture/warmup, never synchronize a capture
    // Teardown waits for outstanding replays and ordinary-cache aliases; allocation, capture and replay do not synchronize.
    cu.CtxSynchronize();
    {
        std::unique_lock<std::mutex> guard(retired_lock);
        retired_unmapped.wait(guard, [] { return unmaps_pending == 0; });
    }
    if (pool->second.suspended) {  // its chunks went back to the driver when it was suspended: only its addresses are left
        for (auto& arena : pool->second.arenas) if (arena.va) cu.MemAddressFree(arena.va, arena.capacity);
        for (auto& range : pool->second.large_ranges) cu.MemAddressFree(range.first, range.second.size);
        log_chunk(0, "pool destroyed (suspended)", &pool->second, 0, pool->first.first, pool->first.second);
        d.destroyed_suspended.insert(pool->first);
        d.pools.erase(pool);
        return;
    }
    for (auto& arena : pool->second.arenas) {

        if (!pool->second.ordinary) {
            if (arena.size) cu.MemUnmap(arena.va, arena.size);
        } else {
            for (size_t i = 0; i < arena.chunks.size();) {
                if (!arena.chunks[i]) { ++i; continue; }
                size_t start = i++;
                while (i < arena.chunks.size() && arena.chunks[i]) ++i;
                cu.MemUnmap(arena.va + start * chunk_size, (i-start) * chunk_size);
            }
        }
        if (arena.va) cu.MemAddressFree(arena.va, arena.capacity);
    }
    for (auto& range : pool->second.large_ranges) {
        cu.MemUnmap(range.first, range.second.size);
        cu.MemAddressFree(range.first, range.second.size);
    }
    log_chunk(0, "pool destroyed", &pool->second, pool->second.ordinary, pool->first.first, pool->first.second);
    for (auto handle : pool->second.chunks) {
        log_chunk((uint64_t)handle, "released to the driver", &pool->second, pool->second.ordinary, 0, 0);
        cu.MemRelease(handle);
    }
    size_t hosted = pool->second.host_chunks.size();
    if (pool->second.ordinary) d.chunks_total -= static_cast<int64_t>(pool->second.chunks.size());
    else d.pools_bytes -= static_cast<int64_t>((pool->second.chunks.size() - hosted) * chunk_size);
    d.spilled_bytes -= static_cast<int64_t>(hosted * chunk_size);
    d.pools.erase(pool);
}

void free_pool(Device& d, CUdeviceptr dptr, const MempoolId& id, bool live) {
    auto pool = d.pools.find(id);
    Pool& p = pool->second;
    auto block = p.blocks.find(dptr);
    auto large = p.large_ranges.find(dptr);
    // allocated by a stream of a capture still running: its memory stays that stream's until the capture ends (see MIXED)
    CUstream reserved = live && !p.ordinary && !d.captures.empty() && capturing(block->second.stream) ? block->second.stream : nullptr;
    auto reserve = [&](CUmemGenericAllocationHandle handle) {
        CUstream& chunk = p.uses.at(handle).reserved;
        chunk = !chunk || chunk == reserved ? reserved : MIXED;
        p.reserved_chunks = true;
    };
    if (reserved) reserve_range(p.reserved, dptr, dptr + block->second.size, reserved);
    if (large != p.large_ranges.end()) {
        block->second.free = true;
        for (auto handle : large->second.chunks) {
            if (reserved) reserve(handle);
            use_pool_chunk(p, handle, 0, false);
        }
        p.free_ranges.emplace(large->second.size, dptr);
        if (p.ordinary) {
            large->second.age = ++p.free_age;
            p.free_by_age.emplace(large->second.age, dptr);
            p.free_virtual += large->second.size;
        }
        if (live) --p.live;
        if (p.live == 0 && p.use_count == 0) release_pool_memory(d, pool);
        return;
    }
    PoolArena& arena = p.arenas[block->second.small ? 0 : 1];
    if (reserved) {
        size_t first = (dptr - arena.va) / chunk_size, last = (dptr + block->second.size - 1 - arena.va) / chunk_size;
        for (size_t i = first; i <= last; ++i) if (arena.chunks[i]) reserve(arena.chunks[i]);
    }
    use_pool_arena(p, arena, dptr, block->second.size, false);
    PoolFree& free_set = block->second.small ? p.free_small : p.free_large;
    block->second.free = true;
    auto next = std::next(block);
    if (next != p.blocks.end() && next->second.free && next->second.segment == block->second.segment) {  // merged with its free neighbours
        free_set.erase({next->second.size, next->first});
        block->second.size += next->second.size;
        p.blocks.erase(next);
    }
    if (block != p.blocks.begin()) {
        auto previous = std::prev(block);
        if (previous->second.free && previous->second.segment == block->second.segment) {
            free_set.erase({previous->second.size, previous->first});
            previous->second.size += block->second.size;
            p.blocks.erase(block);
            block = previous;
        }
    }
    free_set.insert({block->second.size, block->first});
    if (live) --p.live;
    if (p.live == 0 && p.use_count == 0) release_pool_memory(d, pool);
}

void release_graph(Device& d, CUdeviceptr dptr, MempoolId id) {
    auto pool = d.pools.find(id);
    PoolBlock& block = pool->second.blocks.at(dptr);
    d.weights -= block.weight;
    block.weight = 0;
    CUstream stream = block.stream;
    auto uses = d.stream_uses.find(dptr);
    if (uses != d.stream_uses.end() && !uses->second.empty()) {
        bool pending_capture = capturing(stream);
        for (CUstream other : uses->second) pending_capture = pending_capture || capturing(other);
        if (pending_capture) { d.deferred.push_back(dptr); return; }
        for (CUstream other : uses->second) stream_wait(stream, record_event(other));
        d.stream_uses.erase(uses);
        pool->second.pending.emplace_back(dptr, record_event(stream));
        d.pool_of.erase(dptr);
        if (--pool->second.live == 0 && pool->second.use_count == 0) release_pool_memory(d, pool);
    } else {
        if (uses != d.stream_uses.end()) d.stream_uses.erase(uses);
        d.pool_of.erase(dptr);
        // A transfer stream can immediately start prefetching into a different buffer. Keep the
        // completion point of the old working set so graph growth need not wait for that prefetch.
        Pool& p = pool->second;
        if (p.ordinary && stream && p.live == 1 && p.pending.empty() && p.chunks.size() * chunk_size >= large_threshold &&
            d.captures.empty() && !capturing(stream)) {
            CUevent done = nullptr;
            if (cu.EventCreate(&done, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS) {
                if (cu.EventRecord(done, stream) == CUDA_SUCCESS) p.idle = Event(done, [](CUevent e) { cu.EventDestroy(e); });
                else cu.EventDestroy(done);
            }
        }
        free_pool(d, dptr, id);
    }
}

void release(Device& d, CUdeviceptr dptr) {
    auto it = d.live.find(dptr);
    auto small = it == d.live.end() ? d.live_small.find(dptr) : d.live_small.end();
    auto spilled = it == d.live.end() && small == d.live_small.end() ? d.live_spilled.find(dptr) : d.live_spilled.end();
    if (spilled != d.live_spilled.end() && spilled->second.driver) {  // cuMemFree waits for the work using it, on every stream
        if (!d.captures.empty()) {  // a synchronization would invalidate the captures: freed once they end
            d.deferred.push_back(dptr);
            return;
        }
        d.stream_uses.erase(dptr);
        d.weights -= spilled->second.weight;
        d.driver_spilled -= static_cast<int64_t>(spilled->second.size);
        d.live_spilled.erase(spilled);
        cu.MemFree(dptr);
        return;
    }
    CUstream stream = it != d.live.end() ? it->second.stream : small != d.live_small.end() ? small->second.stream : spilled->second.stream;
    auto uses = d.stream_uses.find(dptr);
    if (uses != d.stream_uses.end()) {  // reuse must also wait for the other streams that used the memory
        for (CUstream other : uses->second) stream_wait(stream, record_event(other));
        d.stream_uses.erase(uses);
    }
    if (it != d.live.end()) {
        Range range = std::move(it->second);
        d.live.erase(it);
        d.weights -= range.weight;
        range.weight = 0;
        range.freed = record_event(range.stream);
        d.probes.push_back(range.freed);
        if (d.probes.size() > 32) d.probes.pop_front();
        d.cached.push_back(std::move(range));
        return;
    }
    if (spilled != d.live_spilled.end()) {
        Spilled entry = spilled->second;
        d.live_spilled.erase(spilled);
        d.weights -= entry.weight;
        entry.weight = 0;
        entry.freed = record_event(stream);
        d.spill_cache.emplace_back(dptr, std::move(entry));
        return;
    }
    size_t size = small->second.size;
    d.weights -= small->second.weight;
    d.live_small.erase(small);
    if (size <= small_cache_max && d.small_cached + static_cast<int64_t>(size) <= static_cast<int64_t>(small_cache_limit)) {
        d.small_cache[stream][size].push_back(dptr);
        d.small_cached += static_cast<int64_t>(size);
    } else {
        cu.MemFreeAsync(dptr, stream);
    }
}

const char* format_size(double bytes, char* text) {  // as PyTorch's out of memory message
    if (bytes <= 1024) snprintf(text, 32, "%.0f bytes", bytes);
    else if (bytes <= 1048576) snprintf(text, 32, "%.2f KiB", bytes / 1024);
    else if (bytes <= 1073741824) snprintf(text, 32, "%.2f MiB", bytes / 1048576);
    else snprintf(text, 32, "%.2f GiB", bytes / 1073741824);
    return text;
}

// phase: 0 an ordinary allocation, 1 a graph warmup's (the eager call before its capture), 2 a capture's
[[noreturn]] void out_of_memory(Device& d, size_t size, int device, int phase) {
    d.last_oom = static_cast<int64_t>(size);
    size_t free_bytes = process_free(d), unused_free = 0, total = 0;
    cu.MemGetInfo(&unused_free, &total);
    NvmlMemory gpu = {};  // the whole GPU's free memory, read now: free_bytes is this process' budget on Windows
    bool whole_gpu = d.nvml_device && nvml.DeviceGetMemoryInfo(d.nvml_device, &gpu) == 0;
    char request[32], capacity[32], available[32], driver_free[32], allocated[32], unused[32], need[32], headroom[32], spilled[32], ram[32],
        margin[32], message[1280];
    int length = snprintf(message, sizeof(message), "CUDA out of memory. Tried to allocate %s%s. GPU %d has a total capacity of %s of which %s is free",
             format_size(static_cast<double>(size), request), phase == 1 ? " for a CUDA graph warmup" : phase == 2 ? " for a CUDA graph capture" : "", device, format_size(static_cast<double>(total), capacity),
             format_size(static_cast<double>(whole_gpu ? gpu.free : free_bytes), available));
    if (whole_gpu)
        length += snprintf(message + length, sizeof(message) - length, " (%s free for this process)",
                           format_size(static_cast<double>(free_bytes), driver_free));
    length += snprintf(message + length, sizeof(message) - length, ". Of the allocated memory %s is allocated by PyTorch, and %s is reserved by "
             "the MMGP VRAM allocator but unallocated.", format_size(static_cast<double>(d.allocated), allocated),
             format_size(static_cast<double>(std::max<int64_t>(reserved_now(d) - d.allocated, 0)), unused));
    static const char* reasons[] = {"", "no VRAM was left for this process", "other programs use the rest of the GPU's VRAM",
                                    "the VRAM limit set for this process was reached", "the CUDA driver refused it"};
    if (d.refusal == REFUSED_ADDRESS_RANGE)  // an address range takes no VRAM: what ran out is the process' GPU address space
        length += snprintf(message + length, sizeof(message) - length, " Reserving %s of GPU address space failed (CUDA error %d), which takes no VRAM.",
                           format_size(static_cast<double>(d.refused_need), need), d.refused_result);
    else if (d.refusal == REFUSED_MAPPING)
        length += snprintf(message + length, sizeof(message) - length, " Mapping %s of memory at its GPU addresses failed (CUDA error %d).",
                           format_size(static_cast<double>(d.refused_need), need), d.refused_result);
    else if (d.refusal)
        length += snprintf(message + length, sizeof(message) - length, " %s more VRAM was needed (%s of it kept free for the driver), refused "
                           "because %s.", format_size(static_cast<double>(d.refused_need), need),
                           format_size(static_cast<double>(d.refused_headroom), headroom), reasons[d.refusal]);
    if (spill && d.spill_tried) {  // the allocation could not spill either
        unsigned long long ram_total, ram_available;
        ram_info(ram_total, ram_available);
        if (d.spill_mapping)
            length += snprintf(message + length, sizeof(message) - length, " Spilling into system RAM (%s spilled) stopped: the driver could not map that RAM "
                               "at GPU addresses (CUDA error %d).", format_size(static_cast<double>(d.spilled_bytes), spilled), d.spill_mapping);
        else
            length += snprintf(message + length, sizeof(message) - length, " Spilling into system RAM (%s spilled) stopped: %s of RAM available, %s kept "
                               "free for the system.", format_size(static_cast<double>(d.spilled_bytes), spilled), format_size(static_cast<double>(ram_available), ram),
                               format_size(static_cast<double>(ram_margin(ram_total)), margin));
    }
    if (driver_spill && !phase && d.refusal != REFUSED_BY_LIMIT) {  // a graph's memory stays in its pool: never the driver's allocation
#ifdef _WIN32
        snprintf(message + length, sizeof(message) - length, " The CUDA driver could not place it in shared GPU memory either (NVIDIA Control Panel: "
                 "CUDA - Sysmem Fallback Policy).");
#else
        snprintf(message + length, sizeof(message) - length, " The CUDA driver could not allocate it either.");
#endif
    }
    if (oom_thrower) oom_thrower(message);  // PyTorch's own error, which cuDNN and Python catch as such
    throw std::runtime_error(message);
}

double debug_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - debug_t0).count();
}

void debug_snapshot(Device& d, DebugSnapshot& snapshot, int64_t request) {
    int64_t cached = 0;
    for (auto& range : d.cached) cached += static_cast<int64_t>(range.size);
    snapshot.header = {debug_phase, d.allocated, reserved_now(d), d.spilled_bytes, d.chunks_total * static_cast<int64_t>(chunk_size),
                       static_cast<int64_t>(pool_attribute(d.small_pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)),
                       static_cast<int64_t>(pool_attribute(d.mid_pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)), d.pools_bytes, cached,
                       static_cast<int64_t>(d.spare.size() * chunk_size), d.small_cached, request, static_cast<int64_t>(d.debug_live.size()), debug_now()};
    snapshot.entries.clear();
    snapshot.entries.reserve(d.debug_live.size());
    for (auto& entry : d.debug_live) snapshot.entries.push_back(entry.second);
    snapshot.heaps.clear();
    for (const auto& entry : d.pools) {
        const Pool& pool = entry.second;
        std::vector<int64_t> row{static_cast<int64_t>(entry.first.first), static_cast<int64_t>(entry.first.second), pool.ordinary ? 0 : 1,
            static_cast<int64_t>(pool.suspended ? 0 : pool.chunks.size() * chunk_size), static_cast<int64_t>(pool.available_chunks.size() * chunk_size), 0, 0, 0, 0, 0, 0, 0, 0};
        for (const auto& item : pool.blocks) {
            const PoolBlock& block = item.second;
            if (block.free) continue;
            auto large = pool.large_ranges.find(item.first);
            CUdeviceptr mapping = large == pool.large_ranges.end() ? item.first - (item.first - block.segment) % chunk_size : item.first;
            auto handle = large == pool.large_ranges.end() ? pool.arenas[block.small ? 0 : 1].chunks[(item.first - block.segment) / chunk_size] : large->second.chunks[0];
            auto use = pool.uses.find(handle);
            if (use == pool.uses.end() || !use->second.refs || use->second.mapping != mapping) continue;
            row[5] += static_cast<int64_t>(block.size);
            auto live = d.debug_live.find(item.first);
            if (live != d.debug_live.end()) {
                row[6] += live->second.size;
                row[7] += static_cast<int64_t>(block.size) - live->second.size;
                if (large != pool.large_ranges.end()) row[8] += static_cast<int64_t>(block.size) - live->second.size;
            }
            if (large == pool.large_ranges.end()) row[block.small ? 11 : 12] += static_cast<int64_t>(block.size);
        }
        for (const auto& pending : pool.pending) row[9] += static_cast<int64_t>(pool.blocks.at(pending.first).size);
        snapshot.heaps.push_back(std::move(row));
    }
    for (int mid = 0; mid < 2; ++mid) {
        CUmemoryPool pool = mid ? d.mid_pool : d.small_pool;
        int64_t reserved = pool_attribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
        int64_t used = pool_attribute(pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT);
        std::vector<int64_t> row{0, 0, mid ? 3 : 2, reserved, reserved - used, 0, 0, 0, 0, 0, 0, 0, 0};
        for (const auto& item : d.live_small) {
            if ((item.second.size >= mid_threshold) != static_cast<bool>(mid)) continue;
            row[5] += static_cast<int64_t>(item.second.size);
            auto live = d.debug_live.find(item.first);
            if (live != d.debug_live.end()) {
                row[6] += live->second.size;
                row[7] += static_cast<int64_t>(item.second.size) - live->second.size;
            }
        }
        for (const auto& stream : d.small_cache)
            for (const auto& sized : stream.second)
                if ((sized.first >= mid_threshold) == static_cast<bool>(mid)) row[10] += static_cast<int64_t>(sized.first * sized.second.size());
        snapshot.heaps.push_back(std::move(row));
    }
}

void debug_flush(Device& d) {  // the memory in use is still at the new maximum: copied now
    if (!d.debug_pending) return;
    debug_snapshot(d, d.debug_peaks[debug_phase], 0);
    d.debug_pending = false;
}

void debug_allocated(Device& d, void* ptr, size_t size, int64_t origin, int64_t kind, size_t threshold) {
    if (size >= threshold) {
        CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
        d.debug_live[dptr] = {dptr, static_cast<int64_t>(size), origin, ++debug_seq, kind, debug_now()};
        OriginTotals& totals = d.debug_origins[origin];
        ++totals.count;
        totals.bytes += static_cast<int64_t>(size);
        totals.max_size = std::max(totals.max_size, static_cast<int64_t>(size));
    }
    DebugSnapshot& peak = d.debug_peaks[debug_phase];
    if (d.allocated > peak.header.allocated) {
        peak.header.allocated = d.allocated;
        d.debug_pending = true;
    }
    auto& reserved_peak = d.debug_reserved_peaks[debug_phase];
    if (reserved_now(d) > reserved_peak.header.reserved) debug_snapshot(d, reserved_peak, 0);
}

void debug_freed(Device& d, CUdeviceptr dptr) {
    debug_flush(d);
    auto entry = d.debug_live.find(dptr);
    if (entry == d.debug_live.end()) return;
    OriginTotals& totals = d.debug_origins[entry->second.origin];
    ++totals.freed;
    totals.life_us += static_cast<int64_t>((debug_now() - entry->second.time) * 1e6);
    d.debug_live.erase(entry);
}

void debug_clear(Device& d, bool keep_live) {
    if (!keep_live) d.debug_live.clear();
    d.debug_peaks.clear();
    d.debug_reserved_peaks.clear();
    d.debug_oom = {};
    d.debug_pending = false;
    d.debug_origins.clear();
}

int64_t copy_entries(const std::vector<DebugEntry>& source, DebugEntry* out, int64_t max) {
    for (int64_t i = 0; i < std::min<int64_t>(max, static_cast<int64_t>(source.size())); ++i) out[i] = source[i];
    return static_cast<int64_t>(source.size());
}

void captures_ended(Device& d) {
    for (auto& entry : d.pools) {  // a pool's capture has ended: its streams have joined, its free memory is every stream's again
        Pool& pool = entry.second;
        if ((!pool.reserved.empty() || pool.reserved_chunks) &&
            std::none_of(d.captures.begin(), d.captures.end(), [&](const Capture& capture) { return !capture.warmup && capture.id == entry.first; })) {
            pool.reserved.clear();
            for (auto& use : pool.uses) use.second.reserved = nullptr;
            pool.reserved_chunks = false;
        }
    }
    if (d.captures.empty()) {  // the frees postponed during the captures
        std::vector<CUdeviceptr> pending;
        pending.swap(d.deferred);
        for (auto dptr : pending) {
            auto pool = d.pool_of.find(dptr);
            if (pool == d.pool_of.end()) release(d, dptr);
            else release_graph(d, dptr, pool->second);
        }
        if (!any_capture()) {
            for (auto& device : devices)
                for (auto pool = device.second.pools.begin(); pool != device.second.pools.end();) {
                    auto current = pool++;
                    if (current->second.use_count == 0 && current->second.live == 0) {
                        CUcontext previous = nullptr;
                        cu.CtxGetCurrent(&previous);
                        cu.CtxSetCurrent(device.second.context);
                        release_pool_memory(device.second, current);
                        cu.CtxSetCurrent(previous);
                    }
                }
        }
    }
}

void end_capture(Device& d, std::vector<Capture>::iterator capture) {
    d.captures.erase(capture);
    captures_ended(d);
}

// The free chunks of an ordinary pool leave it. Without an event: after its stream has completed its work, or a device synchronization; their
// mappings are removed at once. With the event of the work its stream still runs, recorded now (lent, see borrow_eager_chunks): the spare
// chunks are used after that work, and the unmapping thread removes their mappings once it has completed; the arena slots they leave are not
// mapped again before. Live allocations (including pending record_stream consumers) remain mapped.
void evict_eager_free(Device& d, Pool& pool, bool release, CUstream owner = nullptr, Event freed = nullptr) {
    if (pool.available_chunks.empty()) return;
    // While the thread removes stale mappings, no other mapping of their chunks is removed here (see unmapping_chunks), and a free range
    // also maps chunks in use elsewhere: the mappings then go to the thread too, in its order. Chunks given back to the driver must have
    // no mapping left: they are evicted later.
    bool queued = freed != nullptr;
    if (!queued) {
        std::lock_guard<std::mutex> guard(retired_lock);
        if (unmaps_pending && release) return;
        queued = unmaps_pending != 0;
    }
    for (auto range = pool.large_ranges.begin(); range != pool.large_ranges.end();) {
        auto block = pool.blocks.find(range->first);
        if (!block->second.free) { ++range; continue; }
        if (queued) retire({range->first, range->second.size, freed, d.context, range->second.chunks});
        else {
            cu.MemUnmap(range->first, range->second.size);
            cu.MemAddressFree(range->first, range->second.size);
        }
        forget_free_range(pool, range->second);
        pool.blocks.erase(block);
        auto candidates = pool.free_ranges.equal_range(range->second.size);
        for (auto cached = candidates.first; cached != candidates.second; ++cached) {
            if (cached->second == range->first) { pool.free_ranges.erase(cached); break; }
        }
        range = pool.large_ranges.erase(range);
    }
    for (auto& arena : pool.arenas) {
        for (size_t i = 0; i < arena.chunks.size(); ++i) {
            auto handle = arena.chunks[i];
            if (!handle || !pool.available_chunks.count(handle)) continue;
            if (queued) {
                auto done = std::make_shared<std::atomic<bool>>(false);
                arena.unmapping[i] = done;
                retire({arena.va + i * chunk_size, chunk_size, freed, d.context, {handle}, done});
            } else cu.MemUnmap(arena.va + i * chunk_size, chunk_size);
            arena.mapped.erase(handle);
            arena.chunks[i] = 0;
        }
    }
    for (auto handle : pool.available_chunks) {
        log_chunk((uint64_t)handle, release ? "evicted and released" : freed ? "lent to spare (stream busy)" : "evicted to spare", &pool, pool.ordinary, (uint64_t)owner, 0);
        if (release) cu.MemRelease(handle);
        else d.spare.push_back({handle, freed, owner});
        pool.uses.erase(handle);
    }
    if (release) d.chunks_total -= static_cast<int64_t>(pool.available_chunks.size());
    pool.chunks.erase(std::remove_if(pool.chunks.begin(), pool.chunks.end(),
                     [&](auto handle) { return pool.available_chunks.count(handle); }), pool.chunks.end());
    pool.available_chunks.clear();
}

void release_eager_cached_memory(Device& d) {
    for (auto it = d.pools.begin(); it != d.pools.end();) {
        auto current = it++;
        Pool& pool = current->second;
        if (!pool.ordinary) continue;
        auto pending = std::move(pool.pending);
        pool.pending.clear();
        for (auto& item : pending) free_pool(d, item.first, current->first, false);
        if (pool.live == 0) release_pool_memory(d, current);
        else evict_eager_free(d, pool, true);
    }
}

// The free chunks of the ordinary pools, for a pool's growth: those of a stream with no work left, then, lent while it still runs, those of
// the stream the growing pool uses in order (when known), and with `others` those of the other streams (see take_pool_chunks).
void borrow_eager_chunks(Device& d, const Pool* exclude, size_t need, bool known, CUstream ordered, bool others) {
    for (auto& entry : d.pools) {
        Pool& pool = entry.second;
        if (&pool == exclude || !pool.ordinary || pool.available_chunks.empty()) continue;
        CUstream owner = reinterpret_cast<CUstream>(static_cast<uintptr_t>(entry.first.second));
        int status = CU_STREAM_CAPTURE_STATUS_NONE;
        if (cu.StreamIsCapturing(owner, &status) != CUDA_SUCCESS || status != CU_STREAM_CAPTURE_STATUS_NONE) continue;
        CUresult status_now = cu.StreamQuery(owner);
        if (status_now == CUDA_SUCCESS) evict_eager_free(d, pool, false);
        else if (status_now == CUDA_ERROR_NOT_READY && pool.idle && !exclude->ordinary && !exclude->weights &&
                 cu.EventQuery(pool.idle.get()) == CUDA_SUCCESS)
            evict_eager_free(d, pool, false, owner, std::move(pool.idle));  // retire old mappings off the caller's thread
        else if ((known && owner == ordered) || others) evict_eager_free(d, pool, false, owner, record_event(owner));
        else continue;
        if (d.spare.size() >= need) return;
    }
}

void* alloc_ordinary_shared(Device& d, size_t size, CUstream stream) {
    if (size < ordinary_threshold) return alloc_small(d, size, stream);
    MempoolId id{~0ull, reinterpret_cast<uintptr_t>(stream)};
    auto prepare = [&] {
        auto& pool = d.pools[id];
        pool.ordinary = true;
        pool.idle.reset();
        pool.use_count = 1;
    };
    prepare();
    void* ptr = alloc_pool(d, id, size, stream);
    if (!ptr && recovery_allowed()) {
        ++d.recoveries;
        cu.CtxSynchronize();
        release_cached_memory(d);
        prepare();
        ptr = alloc_pool(d, id, size, stream);
    }
    return ptr;
}

}  // namespace

EXPORT int vmm_check(int device) {  // 0 when this device can use the allocator; else the reason (see mmgp/allocator)
    std::lock_guard<std::mutex> guard(lock);
    int status = load_driver();
    if (status) return status;
    CUdevice dev;
    if (cu.DeviceGet(&dev, device) != CUDA_SUCCESS) return 4;
    int vmm = 0, pools = 0;
    cu.DeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
    cu.DeviceGetAttribute(&pools, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, dev);
    return vmm ? (pools ? 0 : 6) : 5;
}

struct GraphLifetime;
struct GraphOutputPlan {
    int device;
    MempoolId pool;
    bool capture = false, failed = false;
    size_t index = 0;
    std::vector<size_t> sizes;
    std::unordered_map<CUdeviceptr, size_t> births;
    std::map<size_t, CUdeviceptr> outputs;
    std::vector<GraphLifetime*> loans;
};
thread_local GraphOutputPlan* graph_output_plan = nullptr;

void* planned_graph_allocation(Device& d, const MempoolId& id, size_t size, CUstream stream) {
    auto& plan = *graph_output_plan;
    if (!plan.capture) {
        void* ptr = alloc_pool(d, id, size, stream);
        if (ptr) {
            plan.births[reinterpret_cast<CUdeviceptr>(ptr)] = plan.sizes.size();
            plan.sizes.push_back(size);
        }
        return ptr;
    }
    size_t index = plan.index++;
    if (index >= plan.sizes.size() || plan.sizes[index] != size) plan.failed = true;
    auto output = plan.outputs.find(index);
    if (!plan.failed && output != plan.outputs.end()) {
        Pool& pool = d.pools.at(id);
        const Range& source = pool.large_ranges.at(output->second);
        if (std::all_of(source.chunks.begin(), source.chunks.end(), [&](auto handle) {
                const PoolUse& use = pool.uses.at(handle);
                return use.refs == 0 && !reserved_for_other(use.reserved, stream);
            })) {
            CUdeviceptr ptr = 0;
            for (auto it = pool.free_ranges.lower_bound(source.size); it != pool.free_ranges.end() && it->first == source.size; ++it) {
                if (it->second != output->second && pool.large_ranges.at(it->second).chunks == source.chunks) {
                    ptr = it->second;
                    pool.free_ranges.erase(it);
                    break;
                }
            }
            if (!ptr) {
                Range alias;
                alias.size = source.size;
                alias.chunks = source.chunks;
                alias.stream = stream;
                if (cu.MemAddressReserve(&alias.va, alias.size, chunk_size, 0, 0) == CUDA_SUCCESS) {
                    if (map_pool_chunks(d, alias.va, alias.chunks)) {
                        ptr = alias.va;
                        pool.large_ranges.emplace(ptr, std::move(alias));
                    } else cu.MemAddressFree(alias.va, alias.size);
                }
            }
            if (ptr) {
                const auto& chunks = pool.large_ranges.at(ptr).chunks;
                for (size_t i = 0; i < chunks.size(); ++i) use_pool_chunk(pool, chunks[i], ptr + i * chunk_size, true);
                pool.blocks[ptr] = {size, ptr, false, false, stream};
                ++pool.live;
                d.pool_of[ptr] = id;
                return reinterpret_cast<void*>(ptr);
            }
        }
        plan.failed = true;
    }
    return alloc_pool(d, id, size, stream);
}

EXPORT void vmm_scratch_pools(int device, CUstream stream, const unsigned long long* ids, size_t count) {
    scratch = {device, stream, ids, count};
}

EXPORT void* vmm_alloc(size_t size, int device, CUstream stream) {
    if (size == 0) return nullptr;
    if (long_lived) stream = nullptr;
    size_t threshold = debug_threshold.load(std::memory_order_relaxed);
    int64_t origin = -1;
    if (threshold && size >= threshold && !in_debug_origin) {  // debug mode: asked to Python before taking the lock, as it takes the GIL
        in_debug_origin = true;
        origin = debug_origin(size, device);
        in_debug_origin = false;
    }
    std::unique_lock<std::mutex> guard(lock);
    Device& d = device_state(device);
    RelaxedCapture relaxed(any_capture());
    if (!in_pressure_callback) d.refusal = 0, d.spill_tried = false, d.spill_mapping = 0;
    void* ptr = nullptr;
    int phase = 0;  // 1: an allocation of a graph warmup (to its pool), 2: of a capture
    MempoolId pool_id{};
    for (auto capture = d.captures.rbegin(); capture != d.captures.rend(); ++capture) {
        if (capture->filter(stream)) {
            phase = capture->warmup ? 1 : 2;
            pool_id = capture->id;
            break;
        }
    }
    if (phase == 2) {
        auto alias = capture_stream_aliases.find(stream);
        if (alias != capture_stream_aliases.end()) stream = alias->second;
    }
    if (!phase && device == scratch.device && stream == scratch.stream && !weights_scope && !long_lived &&
            !in_pressure_callback && d.captures.empty() && size >= ordinary_threshold) {
        for (size_t i = 0; i < scratch.count; ++i) {
            MempoolId id{scratch.ids[2 * i], scratch.ids[2 * i + 1]};
            ptr = alloc_pool(d, id, size, stream, true);
            if (ptr) {
                pool_id = id;
                break;
            }
        }
    }
    bool to_pool = phase != 0 || ptr;
    // A warmup runs eagerly: while no capture records, its allocations get the recoveries of ordinary ones (the memory the device has
    // finished with, then what the application frees), and its pool spills into system RAM only after them, as ordinary allocations do.
    // A capture's take only memory that needs neither: a capture that runs short ends, and is made again once the memory is freed.
    bool eager = !to_pool || (phase == 1 && !legacy_graph_shortages && !capture_running()), spill_later = to_pool && eager && spill;
    auto allocate = [&](bool last) {
        if (!to_pool) return alloc_ordinary_shared(d, size, stream);
        pool_spill_later = phase == 2 ? capture_spill_later : spill_later && !last;
        void* p = graph_output_plan && graph_output_plan->device == device && graph_output_plan->pool == pool_id
            ? planned_graph_allocation(d, pool_id, size, stream) : alloc_pool(d, pool_id, size, stream);
        pool_spill_later = false;
        return p;
    };
    if (!ptr) ptr = allocate(false);
    if (!ptr && to_pool && eager) {  // as alloc_ordinary_shared's recovery: what the device has finished with goes back to the driver
        ++d.recoveries;
        cu.CtxSynchronize();
        release_cached_memory(d);
        ptr = allocate(false);
    }
    if (!ptr && eager && pressure_callback && !in_pressure_callback && recovery_allowed()) {
        // the application may free memory it can do without (model blocks it keeps in VRAM) before the allocation spills or fails: called
        // without the lock, as its frees come back here, then the allocation is tried again
        auto callback = pressure_callback;
        guard.unlock();
        in_pressure_callback = true;
        int64_t freed = callback(size, device);
        in_pressure_callback = false;
        guard.lock();
        if (freed > 0) ptr = allocate(false);
    }
    int64_t kind = to_pool ? 4 : size >= ordinary_threshold ? 0 : 1;
    if (!ptr && eager && d.refusal == REFUSED_BY_GPU && recovery_allowed()) {
        // before spilling, as PyTorch's allocator: this process' budget has room, the VRAM missing is used by other processes
        d.beyond_gpu = true;
        ptr = allocate(false);
        d.beyond_gpu = false;
    }
    if (!ptr && spill_later) ptr = allocate(true);  // the warmup's pool maps chunks of system RAM (take_pool_chunks)
    if (!ptr && spill && !to_pool) {  // a graph pool spills chunks of its own instead (take_pool_chunks)
        ptr = alloc_spilled(d, size, stream);
        if (ptr) kind = 3;
    }
    if (!ptr && driver_spill && !to_pool && d.refusal != REFUSED_BY_LIMIT) {  // the VRAM limit emulates a smaller GPU: it stays hard
        ptr = alloc_driver(d, size, stream);
        if (ptr) kind = 5;
    }
    if (!ptr) {
        if (threshold) {
            debug_flush(d);
            debug_snapshot(d, d.debug_oom, static_cast<int64_t>(size));
        }
        out_of_memory(d, size, device, phase);
    }
    if (to_pool) {
        auto block = d.pools[pool_id].blocks.find(reinterpret_cast<CUdeviceptr>(ptr));
        if (block != d.pools[pool_id].blocks.end()) block->second.requested = static_cast<int64_t>(size);
    }
    bool weight = weights_scope && (!to_pool || d.pools[pool_id].weights);
    if (weight) d.weights += static_cast<int64_t>(size);  // before count: a weight never raises the probe's peak
    count(d, static_cast<int64_t>(size));
    if (weight) mark_weight(d, reinterpret_cast<CUdeviceptr>(ptr), static_cast<int64_t>(size));
    if (threshold) debug_allocated(d, ptr, size, origin, kind, threshold);
    if (chunk_log_on.load(std::memory_order_relaxed)) {
        log_chunk(0, to_pool ? "alloc in graph pool" : "alloc ordinary", nullptr, -1, reinterpret_cast<uint64_t>(ptr), size);
        const char* reason = chunk_log_violation;
        if (!reason && std::find(chunk_log_watched.begin(), chunk_log_watched.end(), size) != chunk_log_watched.end()) reason = to_pool ? "watched size in a graph pool" : "watched size";
        chunk_log_violation = nullptr;
        if (reason) {
            guard.unlock();
            chunk_log_callback(reason, reinterpret_cast<uint64_t>(ptr), size);
        }
    }
    return ptr;
}

EXPORT void vmm_free(void* ptr, size_t size, int device, CUstream stream) {
    if (!ptr) return;
    std::lock_guard<std::mutex> guard(lock);
    Device& d = devices.at(device);
    bind_context(d);
    CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
    log_chunk(0, "free", nullptr, -1, dptr, size);
    RelaxedCapture relaxed(any_capture());
    if (debug_threshold.load(std::memory_order_relaxed)) debug_freed(d, dptr);
    auto pooled = d.pool_of.find(dptr);
    if (pooled != d.pool_of.end()) {  // capture scratch follows graph order; escaped warmup outputs also honor record_stream
        MempoolId id = pooled->second;
        Pool& pool = d.pools.at(id);
        if (pool.suspended) {  // its bytes left the counts at the pool's suspension (release_graph takes its weight from them)
            const PoolBlock& block = pool.blocks.at(dptr);
            pool.hidden_allocated -= block.requested;
            pool.hidden_weights -= block.weight;
            d.weights += block.weight;
        } else count(d, -static_cast<int64_t>(size));
        release_graph(d, dptr, id);
        return;
    }
    count(d, -static_cast<int64_t>(size));
    if (!d.captures.empty()) {  // no event may be recorded on a capturing stream
        bool any_capturing = capturing(stream);
        auto uses = d.stream_uses.find(dptr);
        if (uses != d.stream_uses.end())
            for (CUstream other : uses->second) any_capturing = any_capturing || capturing(other);
        if (any_capturing) {
            d.deferred.push_back(dptr);
            return;
        }
    }
    release(d, dptr);
}

EXPORT void vmm_record_stream(void* ptr, CUstream stream) {
    std::lock_guard<std::mutex> guard(lock);
    CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
    for (auto& entry : devices) {
        Device& d = entry.second;
        if (d.pool_of.count(dptr)) {
            auto& block = d.pools.at(d.pool_of.at(dptr)).blocks.at(dptr);
            if (stream != block.stream) {
                auto& uses = d.stream_uses[dptr];
                if (std::find(uses.begin(), uses.end(), stream) == uses.end()) uses.push_back(stream);
            }
            return;
        }
        auto it = d.live.find(dptr);
        auto small = d.live_small.find(dptr);
        auto spilled = d.live_spilled.find(dptr);
        if (it == d.live.end() && small == d.live_small.end() && spilled == d.live_spilled.end()) continue;
        CUstream own = it != d.live.end() ? it->second.stream : small != d.live_small.end() ? small->second.stream : spilled->second.stream;
        auto& uses = d.stream_uses[dptr];
        if (stream != own && std::find(uses.begin(), uses.end(), stream) == uses.end()) uses.push_back(stream);
        return;
    }
}

EXPORT int vmm_prepare_reuse(void* ptr, CUstream stream, int order) {
    // Explicit live-buffer handoff by the graph manager. No ordinary allocation/free calls this function.
    std::lock_guard<std::mutex> guard(lock);
    CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
    for (auto& entry : devices) {
        Device& d = entry.second;
        CUstream owner;
        auto pool = d.pool_of.find(dptr);
        auto large = d.live.find(dptr);
        auto small = d.live_small.find(dptr);
        if (pool != d.pool_of.end()) owner = d.pools.at(pool->second).blocks.at(dptr).stream;
        else if (large != d.live.end()) owner = large->second.stream;
        else if (small != d.live_small.end()) owner = small->second.stream;
        else continue;  // externally owned or spilled storage is never adopted
        if (!order) return 1;
        bind_context(d);
        if (owner != stream) stream_wait(stream, record_event(owner));
        auto uses = d.stream_uses.find(dptr);
        if (uses != d.stream_uses.end()) {
            for (CUstream other : uses->second) if (other != stream && other != owner) stream_wait(stream, record_event(other));
            uses->second.clear();
        }
        if (owner != stream) d.stream_uses[dptr].push_back(stream);
        return 1;
    }
    return 0;
}

// A capture input's address remains owned by its static tensor. A separate DLPack storage tracks the lifetime of the
// execution's views: after the last view dies, later operations in this execution may alias its physical pages.
// This interface is only used while planning graph execution; ordinary allocations and frees are unchanged.
struct LifetimeDLDevice { int type, id; };
struct LifetimeDLType { uint8_t code, bits; uint16_t lanes; };
struct LifetimeDLTensor {
    void* data;
    LifetimeDLDevice device;
    int ndim;
    LifetimeDLType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
};
struct LifetimeDLManaged {
    LifetimeDLTensor tensor;
    void* context;
    void (*deleter)(LifetimeDLManaged*);
};
struct GraphLifetime {
    LifetimeDLManaged managed;
    LifetimeDLManaged* owner;
    CUdeviceptr ptr;
    MempoolId pool;
    int device, refs = 2;
    size_t bytes;
    bool ended = false, released = false;
    DebugEntry debug{};
    bool debug_saved = false;
};

void use_lifetime(Device& d, GraphLifetime& lifetime, bool acquire) {
    if (debug_threshold.load(std::memory_order_relaxed)) {
        RelaxedCapture relaxed(any_capture());
        debug_flush(d);
        if (!acquire) {
            auto entry = d.debug_live.find(lifetime.ptr);
            if (entry != d.debug_live.end()) {
                lifetime.debug = entry->second;
                lifetime.debug_saved = true;
                d.debug_live.erase(entry);
            }
        } else if (lifetime.debug_saved) {
            d.debug_live[lifetime.ptr] = lifetime.debug;
        }
    }
    Pool& pool = d.pools.at(lifetime.pool);
    log_chunk(0, acquire ? "lifetime acquire" : "lifetime release", &pool, pool.ordinary, lifetime.ptr, lifetime.bytes);
    auto large = pool.large_ranges.find(lifetime.ptr);
    if (large != pool.large_ranges.end()) {
        for (size_t i = 0; i < large->second.chunks.size(); ++i)
            use_pool_chunk(pool, large->second.chunks[i], lifetime.ptr + i * chunk_size, acquire);
    } else {
        const PoolBlock& block = pool.blocks.at(lifetime.ptr);
        use_pool_arena(pool, pool.arenas[block.small ? 0 : 1], lifetime.ptr, block.size, acquire);
    }
    count(d, acquire ? static_cast<int64_t>(lifetime.bytes) : -static_cast<int64_t>(lifetime.bytes));
    if (acquire && debug_threshold.load(std::memory_order_relaxed) && d.allocated > d.debug_peaks[debug_phase].header.allocated) {
        d.debug_peaks[debug_phase].header.allocated = d.allocated;
        d.debug_pending = true;
    }
}

bool lifetime_available(const Device& d, CUdeviceptr ptr) {
    auto allocation = d.pool_of.find(ptr);
    auto uses = d.stream_uses.find(ptr);
    return allocation != d.pool_of.end() && !d.pools.at(allocation->second).ordinary &&
           (uses == d.stream_uses.end() || uses->second.empty());
}

EXPORT int vmm_lifetime_available(void* pointer, int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto state = devices.find(device);
    return state != devices.end() && lifetime_available(state->second, reinterpret_cast<CUdeviceptr>(pointer));
}

void delete_lifetime_view(LifetimeDLManaged* managed) {
    auto* lifetime = static_cast<GraphLifetime*>(managed->context);
    auto* owner = lifetime->owner;
    {
        std::lock_guard<std::mutex> guard(lock);
        if (!lifetime->ended && lifetime_available(devices.at(lifetime->device), lifetime->ptr)) {
            use_lifetime(devices.at(lifetime->device), *lifetime, false);
            lifetime->released = true;
        }
        if (--lifetime->refs == 0) delete lifetime;
    }
    // The original DLPack owner keeps the allocation valid even if a view escapes an interrupted call.
    owner->deleter(owner);
}

EXPORT void* vmm_lifetime_wrap(void* dlpack, size_t bytes) {
    auto* owner = static_cast<LifetimeDLManaged*>(dlpack);
    if (owner->tensor.device.type != 2 || bytes < chunk_size) return nullptr;
    std::lock_guard<std::mutex> guard(lock);
    auto device = devices.find(owner->tensor.device.id);
    if (device == devices.end() || device->second.captures.empty()) return nullptr;
    CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(owner->tensor.data) + owner->tensor.byte_offset;
    if (!lifetime_available(device->second, ptr)) return nullptr;
    auto allocation = device->second.pool_of.find(ptr);
    if (allocation == device->second.pool_of.end() || device->second.pools.at(allocation->second).ordinary) return nullptr;
    auto* lifetime = new GraphLifetime{};
    lifetime->managed = {owner->tensor, lifetime, delete_lifetime_view};
    lifetime->owner = owner;
    lifetime->ptr = ptr;
    lifetime->pool = allocation->second;
    lifetime->device = owner->tensor.device.id;
    lifetime->bytes = bytes;
    return &lifetime->managed;
}

EXPORT int vmm_lifetime_end(void* managed) {
    std::lock_guard<std::mutex> guard(lock);
    auto* lifetime = static_cast<GraphLifetime*>(static_cast<LifetimeDLManaged*>(managed)->context);
    lifetime->ended = true;
    bool released = lifetime->released;
    if (released) use_lifetime(devices.at(lifetime->device), *lifetime, true);
    if (--lifetime->refs == 0) delete lifetime;
    return released;
}

EXPORT void vmm_lifetime_discard(void* managed) {
    delete_lifetime_view(static_cast<LifetimeDLManaged*>(managed));
}

EXPORT void* vmm_output_plan_begin(int device, unsigned long long first, unsigned long long second) {
    auto* plan = new GraphOutputPlan{};
    plan->device = device;
    plan->pool = {first, second};
    graph_output_plan = plan;
    return plan;
}

EXPORT void vmm_output_plan_pause() { graph_output_plan = nullptr; }

EXPORT void vmm_output_plan_bind(void* token, void* pointer) {
    std::lock_guard<std::mutex> guard(lock);
    auto& plan = *static_cast<GraphOutputPlan*>(token);
    CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(pointer);
    auto birth = plan.births.find(ptr);
    auto& d = devices.at(plan.device);
    auto owner = d.pool_of.find(ptr);
    if (birth != plan.births.end() && owner != d.pool_of.end() && owner->second == plan.pool &&
            d.pools.at(plan.pool).large_ranges.count(ptr) && lifetime_available(d, ptr))
        plan.outputs[birth->second] = ptr;
}

EXPORT void vmm_output_plan_bind_to(void* token, void* warmup, void* target) {
    // the allocation of the warmup's output at `warmup` is made, in the capture, on the memory of `target`: a buffer of the same pool and
    // size that the output goes to (a static buffer already in use by other graphs), lent for the capture as a bound output
    std::lock_guard<std::mutex> guard(lock);
    auto& plan = *static_cast<GraphOutputPlan*>(token);
    CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(target);
    auto birth = plan.births.find(reinterpret_cast<CUdeviceptr>(warmup));
    auto& d = devices.at(plan.device);
    auto owner = d.pool_of.find(ptr);
    if (birth == plan.births.end() || owner == d.pool_of.end() || owner->second != plan.pool) return;
    const Pool& pool = d.pools.at(plan.pool);
    auto range = pool.large_ranges.find(ptr);
    size_t bytes = (plan.sizes[birth->second] + chunk_size - 1) / chunk_size * chunk_size;
    if (range != pool.large_ranges.end() && range->second.size == bytes && lifetime_available(d, ptr))
        plan.outputs[birth->second] = ptr;
}

EXPORT void vmm_output_plan_capture(void* token) {
    std::lock_guard<std::mutex> guard(lock);
    auto& plan = *static_cast<GraphOutputPlan*>(token);
    if (plan.outputs.empty()) return;
    auto& d = devices.at(plan.device);
    for (auto& output : plan.outputs) {
        auto* loan = new GraphLifetime{};
        loan->ptr = output.second;
        loan->pool = plan.pool;
        loan->device = plan.device;
        loan->bytes = plan.sizes[output.first];
        use_lifetime(d, *loan, false);
        plan.loans.push_back(loan);
    }
    plan.capture = true;
    plan.index = 0;
    graph_output_plan = &plan;
}

EXPORT int vmm_output_plan_finish(void* token) {
    std::lock_guard<std::mutex> guard(lock);
    auto& plan = *static_cast<GraphOutputPlan*>(token);
    graph_output_plan = nullptr;
    for (auto* loan : plan.loans) {
        use_lifetime(devices.at(plan.device), *loan, true);
        delete loan;
    }
    plan.loans.clear();
    return !plan.failed && (!plan.capture || plan.index >= (plan.outputs.rbegin()->first + 1));
}

EXPORT void vmm_output_plan_delete(void* token) { delete static_cast<GraphOutputPlan*>(token); }

EXPORT int vmm_same_graph_storage(void* first, void* second, int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto& d = devices.at(device);
    CUdeviceptr a = reinterpret_cast<CUdeviceptr>(first), b = reinterpret_cast<CUdeviceptr>(second);
    auto pa = d.pool_of.find(a), pb = d.pool_of.find(b);
    if (pa == d.pool_of.end() || pb == d.pool_of.end() || pa->second != pb->second) return 0;
    auto& pool = d.pools.at(pa->second);
    auto ra = pool.large_ranges.find(a), rb = pool.large_ranges.find(b);
    return ra != pool.large_ranges.end() && rb != pool.large_ranges.end() && ra->second.chunks == rb->second.chunks;
}

EXPORT int vmm_graph_storage_overlaps(void* first, void* second, int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto& d = devices.at(device);
    CUdeviceptr a = reinterpret_cast<CUdeviceptr>(first), b = reinterpret_cast<CUdeviceptr>(second);
    auto pa = d.pool_of.find(a), pb = d.pool_of.find(b);
    if (pa == d.pool_of.end() || pb == d.pool_of.end() || pa->second != pb->second) return 0;
    auto& pool = d.pools.at(pa->second);
    auto chunks = [&](CUdeviceptr ptr) -> std::vector<CUmemGenericAllocationHandle> {
        auto large = pool.large_ranges.find(ptr);
        if (large != pool.large_ranges.end()) return large->second.chunks;
        auto block = pool.blocks.find(ptr);
        if (block == pool.blocks.end()) return {};
        auto& arena = pool.arenas[block->second.small ? 0 : 1];
        size_t begin = (ptr - arena.va) / chunk_size;
        size_t end = (ptr - arena.va + block->second.size + chunk_size - 1) / chunk_size;
        return {arena.chunks.begin() + begin, arena.chunks.begin() + end};
    };
    auto left = chunks(a), right = chunks(b);
    return std::any_of(left.begin(), left.end(), [&](auto handle) { return std::find(right.begin(), right.end(), handle) != right.end(); });
}

EXPORT void vmm_begin_allocate_to_pool(int device, MempoolId id, CaptureFilter filter) {
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    ++d.pools[id].use_count;
    d.captures.push_back({id, std::move(filter), &thread_tag, 0});
}

EXPORT void vmm_end_allocate_to_pool(int device, MempoolId id) {
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    for (auto capture = d.captures.rbegin(); capture != d.captures.rend(); ++capture) {
        if (capture->id == id && !capture->warmup) {  // PyTorch's end: its capture, never a warmup of the same pool
            end_capture(d, std::next(capture).base());
            return;
        }
    }
}

EXPORT unsigned long long vmm_begin_warmup(int device, unsigned long long first, unsigned long long second, CUstream stream) {
    static unsigned long long warmups = 0;
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    ++d.pools[{first, second}].use_count;
    log_chunk(0, "warmup begin", &d.pools[{first, second}], 0, first, second);
    // the allocations of this thread on this stream: the default stream has the same handle in every thread
    const void* thread = &thread_tag;
    d.captures.push_back({{first, second}, [stream, thread](CUstream current) { return !warmup_paused && current == stream && &thread_tag == thread; },
                          thread, ++warmups, stream});
    return warmups;
}

// An invalidated capture never reaches PyTorch's end_allocate_to_pool or its matching release_pool. Drop both the routing
// entry and the reference taken by vmm_begin_allocate_to_pool. A completed graph has already removed its entry and owns its reference.
void drop_failed_captures(Device& d, size_t warmup) {
    const void* thread = d.captures[warmup].thread;
    for (size_t i = d.captures.size(); i-- > warmup + 1;) {
        const auto& capture = d.captures[i];
        if (capture.warmup || capture.thread != thread) continue;
        --d.pools.at(capture.id).use_count;
        d.captures.erase(d.captures.begin() + static_cast<std::ptrdiff_t>(i));
    }
}

EXPORT void vmm_end_warmup(int device, unsigned long long first, unsigned long long second, unsigned long long token) {
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    // With the warmup go the entries its thread began after it: the captures run inside it have ended, and an entry left is that of a capture
    // whose end failed (PyTorch's capture_end raises before ending its allocation to the pool when the capture was invalidated). Left in
    // place, it would keep the device in capture mode: no memory pressure callback, recovery nor pool release until the process exits.
    log_chunk(0, "warmup end", nullptr, -1, first, second);
    auto warmup = std::find_if(d.captures.begin(), d.captures.end(), [token](const Capture& capture) { return capture.warmup == token; });
    drop_failed_captures(d, warmup - d.captures.begin());
    end_capture(d, warmup);
    auto pool = d.pools.find({first, second});
    if (--pool->second.use_count <= 0 && pool->second.live == 0) {
        RelaxedCapture relaxed(any_capture());
        release_pool_memory(d, pool);
    }
}

EXPORT int vmm_long_lived(int on) {  // this thread's next allocations stay, among the default stream's memory (long_lived_allocations)
    int previous = long_lived;
    long_lived = on != 0;
    return previous;
}

EXPORT void vmm_drop_captures(int device, unsigned long long token) {
    // After a capture of this thread failed inside the warmup `token`: PyTorch does not end its allocation to the pool when the capture was
    // invalidated, and its entry would keep the device in capture mode (no recovery nor memory pressure callback) until the warmup ends
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    auto warmup = std::find_if(d.captures.begin(), d.captures.end(), [token](const Capture& capture) { return capture.warmup == token; });
    if (warmup == d.captures.end()) return;
    drop_failed_captures(d, warmup - d.captures.begin());
    captures_ended(d);
}

EXPORT int vmm_capture_spill_later(int on) {  // this thread's captures spill into system RAM (0) or fail instead (1); returns the previous setting
    int previous = capture_spill_later;
    capture_spill_later = on != 0;
    return previous;
}

EXPORT void vmm_alias_capture_stream(CUstream body, CUstream outer) {  // body's capture allocations as outer's (null outer: no longer)
    std::lock_guard<std::mutex> guard(lock);
    if (outer) capture_stream_aliases[body] = outer;
    else capture_stream_aliases.erase(body);
}

EXPORT int vmm_capture_running() {  // a capture records on some device (a warmup alone runs eagerly)
    std::lock_guard<std::mutex> guard(lock);
    return capture_running();
}

EXPORT int64_t vmm_last_oom(int device) {  // the size of the last allocation that failed on this device, 0 if none
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    return found == devices.end() ? 0 : found->second.last_oom;
}

EXPORT int vmm_pause_warmup(int paused) {
    int previous = warmup_paused;
    warmup_paused = paused != 0;
    return previous;
}

EXPORT void vmm_release_pool(int device, MempoolId id) {
    std::lock_guard<std::mutex> guard(lock);
    log_chunk(0, "pool release asked", nullptr, -1, id.first, id.second);
    Device& d = device_state(device);
    auto pool = d.pools.find(id);
    if (pool == d.pools.end()) return;
    if (--pool->second.use_count <= 0 && pool->second.live == 0) {
        RelaxedCapture relaxed(any_capture());
        release_pool_memory(d, pool);
    }
}

EXPORT void vmm_pool_weights(int device, unsigned long long first, unsigned long long second) {  // the pool holds model weights
    std::lock_guard<std::mutex> guard(lock);
    device_state(device).pools[{first, second}].weights = true;
}

EXPORT void vmm_pool_trim(int device, unsigned long long first, unsigned long long second) {  // a weights pool gives its free memory back
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    auto pool = d.pools.find({first, second});
    if (pool == d.pools.end() || !pool->second.weights || pool->second.available_chunks.empty() || capture_running()) return;
    if (!pool->second.suspended) {
        cu.CtxSynchronize();  // the work queued may still read the buffers freed
        std::unique_lock<std::mutex> unmapped(retired_lock);
        retired_unmapped.wait(unmapped, [] { return unmaps_pending == 0; });
    }
    trim_weights_pool(d, pool->second);
}

EXPORT int vmm_pool_suspend(int device, unsigned long long first, unsigned long long second) {  // 1 once the idle pool holds no memory
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    auto pool = d.pools.find({first, second});
    return pool != d.pools.end() && suspend_pool(d, pool->second, pool->first);
}

EXPORT int vmm_pool_resume(int device, unsigned long long first, unsigned long long second, CUstream stream) {  // 1 once mapped again
    std::unique_lock<std::mutex> guard(lock);
    Device& d = device_state(device);
    MempoolId id{first, second};
    auto pool = d.pools.find(id);
    // a pool that never held memory has nothing to map again; one released while suspended lost its addresses (restoring its contents would write to freed ones)
    if (pool == d.pools.end()) return d.destroyed_suspended.erase(id) ? 0 : 1;
    if (!pool->second.suspended) return 1;
    RelaxedCapture relaxed(any_capture());
    if (!in_pressure_callback) d.refusal = 0, d.spill_tried = false, d.spill_mapping = 0;
    // as vmm_alloc: what the device has finished with goes back to the driver, then what the application frees (model blocks it keeps)
    if (resume_pool(d, d.pools.at(id), id, stream)) return 1;
    if (!recovery_allowed()) return 0;
    ++d.recoveries;
    cu.CtxSynchronize();
    release_cached_memory(d);
    if (resume_pool(d, d.pools.at(id), id, stream)) return 1;
    if (!pressure_callback || in_pressure_callback) return 0;
    auto callback = pressure_callback;
    guard.unlock();
    in_pressure_callback = true;
    int64_t freed = callback(d.pools.at(id).chunks.size() * chunk_size, device);
    in_pressure_callback = false;
    guard.lock();
    if (freed <= 0) return 0;
    if (resume_pool(d, d.pools.at(id), id, stream)) return 1;
    // what the application freed (ordinary blocks) went to the caches of ordinary allocations: a pool maps memory of its own
    cu.CtxSynchronize();
    release_cached_memory(d);
    return resume_pool(d, d.pools.at(id), id, stream);
}

bool map_held(Device& d, CUdeviceptr va) {  // the memory of a suspended (or new) held buffer, at its addresses
    Held& held = d.held.at(va);
    if (held.handle) return true;
    if (vram_short(d, held.size)) return false;
    CUmemGenericAllocationHandle handle = 0;
    CUresult result = cu.MemCreate(&handle, held.size, &d.prop, 0);
    if (result != CUDA_SUCCESS) {
        refuse(d, REFUSED_BY_DRIVER, held.size, vram_headroom, result);
        return false;
    }
    if ((result = cu.MemMap(va, held.size, 0, handle, 0)) != CUDA_SUCCESS) {
        cu.MemRelease(handle);
        refuse(d, REFUSED_MAPPING, held.size, 0, result);
        return false;
    }
    if ((result = cu.MemSetAccess(va, held.size, &d.access, 1)) != CUDA_SUCCESS) {
        cu.MemUnmap(va, held.size);
        cu.MemRelease(handle);
        refuse(d, REFUSED_MAPPING, held.size, 0, result);
        return false;
    }
    held.handle = handle;
    d.held_bytes += static_cast<int64_t>(held.size);
    count(d, held.requested);
    if (held.weight) d.weights += held.requested;
    d.peak_reserved = std::max(d.peak_reserved, reserved_now(d));
    return true;
}

void unmap_held(Device& d, CUdeviceptr va) {  // the work queued on the device is done
    Held& held = d.held.at(va);
    if (!held.handle) return;
    cu.MemUnmap(va, held.size);
    cu.MemRelease(held.handle);
    held.handle = 0;
    d.held_bytes -= static_cast<int64_t>(held.size);
    count(d, -held.requested);
    if (held.weight) d.weights -= held.requested;
}

bool map_held_recovering(std::unique_lock<std::mutex>& guard, Device& d, CUdeviceptr va, int device) {
    // as vmm_alloc: what the device has finished with goes back to the driver, then what the application frees (model blocks it keeps)
    RelaxedCapture relaxed(any_capture());
    if (!in_pressure_callback) d.refusal = 0, d.spill_tried = false, d.spill_mapping = 0;
    auto attempt = [&] { return d.held.count(va) && map_held(d, va); };
    if (attempt()) return true;
    if (!recovery_allowed()) return false;
    ++d.recoveries;
    cu.CtxSynchronize();
    release_cached_memory(d);
    if (attempt()) return true;
    if (!pressure_callback || in_pressure_callback) return false;
    auto callback = pressure_callback;
    size_t size = d.held.at(va).size;
    guard.unlock();
    in_pressure_callback = true;
    int64_t freed = callback(size, device);
    in_pressure_callback = false;
    guard.lock();
    if (freed <= 0) return false;
    if (attempt()) return true;
    // what the application freed (ordinary blocks) went to the caches of ordinary allocations: a held buffer maps memory of its own
    cu.CtxSynchronize();
    release_cached_memory(d);
    return attempt();
}

EXPORT void* vmm_held_alloc(size_t size, int device, int weight) {  // a held buffer of size bytes, mapped; null when VRAM has no room
    std::unique_lock<std::mutex> guard(lock);
    Device& d = device_state(device);
    if (!d.held_granularity && cu.MemGetAllocationGranularity(&d.held_granularity, &d.prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return nullptr;
    size_t bytes = (std::max<size_t>(size, 1) + d.held_granularity - 1) / d.held_granularity * d.held_granularity;
    CUdeviceptr va = 0;
    CUresult result = cu.MemAddressReserve(&va, bytes, d.held_granularity, 0, 0);
    if (result != CUDA_SUCCESS) {
        refuse(d, REFUSED_ADDRESS_RANGE, bytes, 0, result);
        return nullptr;
    }
    // A weight address in a packed kernel argument can look like two small
    // integers (graph_relocate.cpp). For a held weight crossing into the first
    // 16 MiB of a 4 GiB window, try a wider virtual reservation. Map exactly
    // the original pages, starting past the ambiguous interval. On VA pressure
    // keep the original range and the graph walker's conservative fallback.
    constexpr size_t window = 1ull << 32;
    const size_t low = std::max<size_t>(1ull << 24, d.held_granularity);
    const size_t offset = static_cast<uint32_t>(va);
    Held held;
    held.reservation = va;
    held.capacity = bytes;
    if (weight && low < window && bytes <= window - low && (offset < low || bytes > window - offset)) {
        const size_t capacity = 2 * bytes + low;
        CUdeviceptr other = 0;
        if (cu.MemAddressReserve(&other, capacity, d.held_granularity, 0, 0) == CUDA_SUCCESS) {
            cu.MemAddressFree(va, bytes);
            held.reservation = other;
            held.capacity = capacity;
            const size_t at = static_cast<uint32_t>(other);
            va = at < low ? other + low - at : bytes > window - at ? other + window - at + low : other;
        }
    }
    held.size = bytes;
    held.requested = static_cast<int64_t>(size);
    held.weight = weight != 0;
    d.held.emplace(va, held);
    if (map_held_recovering(guard, d, va, device)) return reinterpret_cast<void*>(va);
    d.held.erase(va);
    cu.MemAddressFree(held.reservation, held.capacity);
    d.last_oom = static_cast<int64_t>(size);
    return nullptr;
}

EXPORT int vmm_held_suspend(void* ptr, int device) {  // its memory goes back to the driver once the device has done its work; 1 if held
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    auto va = reinterpret_cast<CUdeviceptr>(ptr);
    if (!d.held.count(va)) return 0;
    if (d.held.at(va).handle) {
        cu.CtxSynchronize();
        unmap_held(d, va);
    }
    return 1;
}

EXPORT int vmm_held_resume(void* ptr, int device) {  // mapped again at its addresses (contents undefined); 0 when VRAM has no room
    std::unique_lock<std::mutex> guard(lock);
    Device& d = device_state(device);
    auto va = reinterpret_cast<CUdeviceptr>(ptr);
    return d.held.count(va) && map_held_recovering(guard, d, va, device);
}

EXPORT int vmm_held_mapped(void* ptr, int device) {  // 1 mapped, 0 suspended, -1 not a held buffer
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    auto found = d.held.find(reinterpret_cast<CUdeviceptr>(ptr));
    return found == d.held.end() ? -1 : found->second.handle != 0;
}

EXPORT void vmm_held_free(void* ptr, int device) {  // freed once the device has done its work
    std::lock_guard<std::mutex> guard(lock);
    Device& d = device_state(device);
    auto va = reinterpret_cast<CUdeviceptr>(ptr);
    auto found = d.held.find(va);
    if (found == d.held.end()) return;
    if (found->second.handle) {
        cu.CtxSynchronize();
        unmap_held(d, va);
    }
    cu.MemAddressFree(found->second.reservation, found->second.capacity);
    d.held.erase(found);
}

EXPORT int64_t vmm_graph_pools(int device) {  // graph pools in use: every CUDA graph, warmup and allocation of theirs holds one
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    int64_t count = 0;
    for (auto& entry : found->second.pools) count += !entry.second.ordinary && (entry.second.use_count > 0 || entry.second.live > 0);
    return count;
}

EXPORT int64_t vmm_pool_blocks(int device, unsigned long long first, unsigned long long second, unsigned long long* addresses, int64_t* sizes, int64_t max) {
    // the live allocations of a pool (address, bytes asked for), up to max; returns their number
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    auto pool = found->second.pools.find({first, second});
    if (pool == found->second.pools.end()) return 0;
    int64_t count = 0;
    for (const auto& block : pool->second.blocks) {
        if (block.second.free) continue;
        if (count < max) {
            addresses[count] = block.first;
            sizes[count] = block.second.requested ? block.second.requested : static_cast<int64_t>(block.second.size);
        }
        ++count;
    }
    return count;
}

EXPORT int64_t vmm_pool_live(int device, unsigned long long first, unsigned long long second) {  // allocations alive in a graph pool
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    auto pool = found->second.pools.find({first, second});
    return pool == found->second.pools.end() ? 0 : static_cast<int64_t>(pool->second.live);
}

// Promote one exclusive large input before the first graph warmup. Keep the mapping, its stream
// order and the original deleter. Reclassify the pages without changing the total reservation.
EXPORT int vmm_adopt_input(void* ptr, size_t bytes, int device, unsigned long long first, unsigned long long second, CUstream stream) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end() || bytes < large_threshold || first == ~0ull || !(first || second)) return 0;
    Device& d = found->second;
    const auto address = reinterpret_cast<CUdeviceptr>(ptr);
    const MempoolId id{first, second};
    auto owner = d.pool_of.find(address);
    if (owner == d.pool_of.end() || !d.captures.empty() || d.stream_uses.count(address) || d.destroyed_suspended.count(id)) return 0;
    Pool& src = d.pools.at(owner->second);
    if (!src.ordinary || src.suspended || src.weights) return 0;
    auto range = src.large_ranges.find(address);
    auto block = src.blocks.find(address);
    if (range == src.large_ranges.end() || block == src.blocks.end() || block->second.free || block->second.weight ||
        block->second.stream != stream || block->second.requested != static_cast<int64_t>(bytes)) return 0;
    // Even an unused alias in an arena or cached range would outlive the transfer. Requiring
    // exclusive mappings also keeps the source pool valid when the graph suspends its pages.
    const auto& pages = range->second.chunks;
    for (size_t i = 0; i < pages.size(); ++i) {
        auto handle = pages[i];
        const auto& use = src.uses.at(handle);
        if (use.refs != 1 || use.mapping != address + i * chunk_size || use.reserved ||
            src.host_chunks.count(handle) || src.arenas[0].mapped.count(handle) || src.arenas[1].mapped.count(handle)) return 0;
    }
    std::unordered_set<CUmemGenericAllocationHandle> moving(pages.begin(), pages.end());
    for (const auto& other : src.large_ranges) {
        if (other.first == address) continue;
        for (auto handle : other.second.chunks) if (moving.count(handle)) return 0;
    }
    Pool& dst = d.pools[id];
    if (dst.ordinary || dst.suspended || dst.weights) return 0;
    dst.chunks.reserve(dst.chunks.size() + pages.size());
    dst.uses.reserve(dst.uses.size() + pages.size());
    for (auto handle : pages) {
        dst.chunks.push_back(handle);
        dst.uses.insert(src.uses.extract(handle));
    }
    src.chunks.erase(std::remove_if(src.chunks.begin(), src.chunks.end(),
        [&](auto handle) { return moving.count(handle) != 0; }), src.chunks.end());
    dst.large_ranges.insert(src.large_ranges.extract(range));
    dst.blocks.insert(src.blocks.extract(block));
    --src.live;
    ++dst.live;
    owner->second = id;
    d.chunks_total -= static_cast<int64_t>(moving.size());
    d.pools_bytes += static_cast<int64_t>(moving.size() * chunk_size);
    auto tracked = d.debug_live.find(address);
    if (tracked != d.debug_live.end()) tracked->second.kind = 4;  // graph pool, same allocation and origin
    return 1;
}

EXPORT int vmm_in_pool(void* ptr, int device, unsigned long long first, unsigned long long second) {  // ptr starts a live allocation of that pool
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    auto pool = found->second.pool_of.find(reinterpret_cast<CUdeviceptr>(ptr));
    return pool != found->second.pool_of.end() && pool->second == MempoolId{first, second};
}

EXPORT void vmm_configure(size_t large, size_t chunk, int spill_modes) {  // spill_modes: 1 pinned system RAM, 2 the driver's allocation
    std::lock_guard<std::mutex> guard(lock);
    large_threshold = large;
    chunk_size = chunk;
    spill = (spill_modes & 1) != 0;
    driver_spill = (spill_modes & 2) != 0;
}

// Whether a live allocation has a chunk that another live allocation uses at another address: the allocation had lent it (an output plan, a
// lifetime view) and took it back while memory allocated meanwhile stays on it. use_pool_chunk keeps the mapping of the chunk's first user.
EXPORT int vmm_storage_shared(void* ptr, int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
    auto owner = found->second.pool_of.find(dptr);
    if (owner == found->second.pool_of.end()) return 0;
    Pool& pool = found->second.pools.at(owner->second);
    auto large = pool.large_ranges.find(dptr);
    if (large != pool.large_ranges.end()) {
        for (size_t i = 0; i < large->second.chunks.size(); ++i)
            if (pool.uses.at(large->second.chunks[i]).mapping != dptr + i * chunk_size) return 1;
        return 0;
    }
    const PoolBlock& block = pool.blocks.at(dptr);
    const PoolArena& arena = pool.arenas[block.small ? 0 : 1];
    size_t first = (dptr - arena.va) / chunk_size, last = (dptr + block.size - 1 - arena.va) / chunk_size;
    for (size_t i = first; i <= last; ++i)
        if (arena.chunks[i] && pool.uses.at(arena.chunks[i]).mapping != arena.va + i * chunk_size) return 1;
    return 0;
}

EXPORT void vmm_chunk_log_start(void (*callback)(const char*, uint64_t, uint64_t), const size_t* watched, int count) {
    std::lock_guard<std::mutex> guard(lock);
    chunk_log_callback = callback;
    chunk_log_watched.assign(watched, watched + count);
    chunk_log_on.store(true);
}

// Every pool of a device: what it holds, and the sizes of its live blocks.
EXPORT void vmm_chunk_log_pools(int device, const char* path, const char* label) {
    std::lock_guard<std::mutex> guard(lock);
    FILE* out = fopen(path, "a");
    if (!out) return;
    Device& d = devices.at(device);
    fprintf(out, "\n=== %s: allocated %lld, chunks %lld, spare %zu, small cached %lld\n", label, (long long)d.allocated, (long long)d.chunks_total, d.spare.size(), (long long)d.small_cached);
    for (auto& entry : d.pools) {
        Pool& pool = entry.second;
        fprintf(out, "pool (%llx, %llx) ordinary %d use_count %d live %zu chunks %zu available %zu; live blocks:", (unsigned long long)entry.first.first, (unsigned long long)entry.first.second, pool.ordinary, pool.use_count, pool.live, pool.chunks.size(), pool.available_chunks.size());
        size_t free_bytes = 0, free_blocks = 0, large_bytes = 0;
        for (auto& block : pool.blocks) {
            if (!block.second.free) fprintf(out, " %zu", block.second.size);
            else if (!pool.large_ranges.count(block.first)) free_bytes += block.second.size, ++free_blocks;
        }
        for (auto& range : pool.large_ranges) large_bytes += range.second.size;
        fprintf(out, "\n  arenas %zu + %zu bytes (free %zu in %zu blocks), large ranges %zu (%zu bytes, %zu free, %zu released), grown %zu / %zu / %zu, refused %zu", pool.arenas[0].size, pool.arenas[1].size,
                free_bytes, free_blocks, pool.large_ranges.size(), large_bytes, pool.free_virtual, pool.trimmed, pool.grown[0], pool.grown[1], pool.grown[2], pool.refused);
        fprintf(out, "\n");
    }
    fclose(out);
}

// The chunk behind an address, or of the last violation: its owners and mappings now, its whole history, every violation and the end of the log.
EXPORT void vmm_chunk_log_report(void* pointer, int device, const char* path) {
    std::lock_guard<std::mutex> guard(lock);
    std::lock_guard<std::mutex> events(chunk_log_lock);
    FILE* out = fopen(path, "a");
    if (!out) return;
    Device& d = devices.at(device);
    CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(pointer);
    uint64_t handle = pointer ? 0 : chunk_log_violating;
    auto print_event = [&](const ChunkEvent& event) {
        fprintf(out, "%llu %.4f %llx %s pool=%p ord=%d a=%llx b=%llx thread=%p\n", (unsigned long long)event.seq, event.time, (unsigned long long)event.handle, event.what, event.pool, event.ordinary, (unsigned long long)event.a, (unsigned long long)event.b, event.thread);
    };
    fprintf(out, "\n=== report for address %llx, chunk size %zu, log %zu events\n", (unsigned long long)ptr, chunk_size, chunk_log.size());
    for (auto& entry : d.pools) {
        Pool& pool = entry.second;
        for (auto& range : pool.large_ranges) {
            if (range.first <= ptr && ptr < range.first + range.second.size) {
                handle = (uint64_t)range.second.chunks[(ptr - range.first) / chunk_size];
                auto block = pool.blocks.find(range.first);
                fprintf(out, "address is in a large range %llx size %zu chunk index %zu of pool %p (%llx, %llx) ordinary %d, block free %d\n", (unsigned long long)range.first, range.second.size, (size_t)((ptr - range.first) / chunk_size), (void*)&pool,
                        (unsigned long long)entry.first.first, (unsigned long long)entry.first.second, pool.ordinary, block == pool.blocks.end() ? -1 : (int)block->second.free);
            }
        }
        for (int a = 0; a < 2; ++a) {
            PoolArena& arena = pool.arenas[a];
            if (arena.va && arena.va <= ptr && ptr < arena.va + arena.size) {
                handle = (uint64_t)arena.chunks[(ptr - arena.va) / chunk_size];
                fprintf(out, "address is in arena %d of pool %p (%llx, %llx) ordinary %d slot %zu\n", a, (void*)&pool, (unsigned long long)entry.first.first, (unsigned long long)entry.first.second, pool.ordinary, (size_t)((ptr - arena.va) / chunk_size));
            }
        }
    }
    fprintf(out, "chunk %llx\n", (unsigned long long)handle);
    for (auto& entry : d.pools) {
        Pool& pool = entry.second;
        auto use = pool.uses.find((CUmemGenericAllocationHandle)handle);
        fprintf(out, "pool %p (%llx, %llx) ordinary %d use_count %d live %zu chunks %zu available %zu", (void*)&pool, (unsigned long long)entry.first.first, (unsigned long long)entry.first.second, pool.ordinary, pool.use_count, pool.live, pool.chunks.size(), pool.available_chunks.size());
        if (use != pool.uses.end()) fprintf(out, " OWNS IT: refs %zu mapping %llx available %d", use->second.refs, (unsigned long long)use->second.mapping, (int)pool.available_chunks.count((CUmemGenericAllocationHandle)handle));
        fprintf(out, "\n");
        for (auto& range : pool.large_ranges) {
            for (size_t i = 0; i < range.second.chunks.size(); ++i) {
                if ((uint64_t)range.second.chunks[i] != handle) continue;
                auto block = pool.blocks.find(range.first);
                fprintf(out, "   mapped in large range %llx size %zu index %zu block free %d\n", (unsigned long long)range.first, range.second.size, i, block == pool.blocks.end() ? -1 : (int)block->second.free);
            }
        }
        for (int a = 0; a < 2; ++a) {
            PoolArena& arena = pool.arenas[a];
            for (size_t i = 0; i < arena.chunks.size(); ++i) {
                if ((uint64_t)arena.chunks[i] != handle) continue;
                CUdeviceptr low = arena.va + i * chunk_size, high = low + chunk_size;
                fprintf(out, "   mapped in arena %d slot %zu va %llx; live blocks there:", a, i, (unsigned long long)low);
                for (auto& block : pool.blocks)
                    if (!block.second.free && block.second.segment == arena.va && block.first < high && block.first + block.second.size > low) fprintf(out, " [%llx size %zu]", (unsigned long long)block.first, block.second.size);
                fprintf(out, "\n");
            }
        }
    }
    for (auto& spare : d.spare) if ((uint64_t)spare.handle == handle) fprintf(out, "chunk is in the spare list\n");
    fprintf(out, "--- history of this chunk (seq, time, chunk, what, pool, ordinary, a, b, thread)\n");
    for (auto& event : chunk_log) if (event.handle == handle) print_event(event);
    fprintf(out, "--- every violation\n");
    for (auto& event : chunk_log) if (strncmp(event.what, "VIOLATION", 9) == 0) print_event(event);
    fprintf(out, "--- the last 2500 events of the log\n");
    for (size_t i = chunk_log.size() > 2500 ? chunk_log.size() - 2500 : 0; i < chunk_log.size(); ++i) print_event(chunk_log[i]);
    fclose(out);
}

EXPORT void vmm_set_vram_limit(int64_t bytes) {  // the VRAM this process may reserve on each device, 0 for no limit but the GPU's
    std::lock_guard<std::mutex> guard(lock);
    vram_limit = bytes;
}

EXPORT void vmm_stats(int device, int64_t* out) {  // allocated, reserved, peak allocated, peak reserved, chunks, cached ranges, stale ranges, live large, small cached, graph pools, spilled, recoveries, driver spilled
    std::lock_guard<std::mutex> guard(lock);
    for (int i = 0; i < 13; ++i) out[i] = 0;
    auto found = devices.find(device);
    if (found == devices.end()) return;
    Device& d = found->second;
    RelaxedCapture relaxed(any_capture());  // queried by hooks during captures: the pool query would invalidate them
    out[0] = d.allocated;
    out[1] = reserved_now(d);
    out[2] = d.peak_allocated;
    out[3] = std::max(d.peak_reserved, out[1]);
    out[4] = d.chunks_total;
    out[5] = static_cast<int64_t>(d.cached.size());
    {
        std::lock_guard<std::mutex> retired_guard(retired_lock);
        out[6] = static_cast<int64_t>(retired.size());
    }
    out[7] = static_cast<int64_t>(d.live.size());
    out[8] = d.small_cached;
    out[9] = d.pools_bytes;
    out[10] = d.spilled_bytes;
    out[11] = d.recoveries;
    out[12] = d.driver_spilled;
}

// The large address ranges of the ordinary pools since the library loaded: reserved anew, their bytes, the microseconds reserving and
// mapping them took in the allocating threads, reused as they were, released beyond the budget (trim_free_ranges); the ranges and
// arena slots the thread unmapped (every device) and its microseconds; now: free ranges, the bytes of address space they hold, ranges
// waiting for the thread, the budget in free ranges (-1: none)
EXPORT void vmm_range_stats(int device, int64_t* out) {
    std::lock_guard<std::mutex> guard(lock);
    for (int i = 0; i < 11; ++i) out[i] = 0;
    auto found = devices.find(device);
    if (found == devices.end()) return;
    Device& d = found->second;
    out[0] = d.ranges_created;
    out[1] = d.ranges_created_bytes;
    out[2] = d.ranges_reserve_us;
    out[3] = d.ranges_reused;
    out[4] = d.ranges_released;
    out[5] = unmapped_ranges.load();
    out[6] = unmap_us.load();
    for (auto& entry : d.pools) {
        out[7] += static_cast<int64_t>(entry.second.free_by_age.size());
        out[8] += static_cast<int64_t>(entry.second.free_virtual);
    }
    {
        std::lock_guard<std::mutex> retired_guard(retired_lock);
        out[9] = static_cast<int64_t>(unmaps_pending);
    }
    out[10] = d.range_budget == ~size_t(0) ? -1 : static_cast<int64_t>(d.range_budget);
}

EXPORT void vmm_reset_peaks(int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return;
    RelaxedCapture relaxed(any_capture());
    found->second.peak_allocated = found->second.allocated;
    found->second.peak_reserved = reserved_now(found->second);
}

EXPORT void vmm_set_pressure_callback(int64_t (*callback)(size_t, int)) {  // callback(size, device) -> bytes freed (see vmm_alloc); nullptr removes it
    std::lock_guard<std::mutex> guard(lock);
    pressure_callback = callback;
}

EXPORT void vmm_set_ram_release(void (*release)()) {  // the RAM allocator's ra_release, called before a spill is refused for lack of RAM
    std::lock_guard<std::mutex> guard(lock);
    ram_release = release;
}

EXPORT void vmm_set_oom_thrower(void (*thrower)(const char*)) {  // throws c10::OutOfMemoryError(message), see oom_error.cpp; nullptr removes it
    std::lock_guard<std::mutex> guard(lock);
    oom_thrower = thrower;
}

EXPORT void vmm_mark_reset(int device) {  // starts a phase whose peak of allocated memory vmm_mark_peak returns
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found != devices.end()) found->second.mark_peak = found->second.allocated;
}

EXPORT int64_t vmm_mark_peak(int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    return found == devices.end() ? 0 : found->second.mark_peak;
}

EXPORT void vmm_probe_reset(int device) {  // starts a phase whose peak of allocated memory but the weights vmm_probe_peak returns, apart from vmm_mark_reset's
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found != devices.end()) found->second.probe_peak = found->second.allocated - found->second.weights;
}

EXPORT int64_t vmm_probe_peak(int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    return found == devices.end() ? 0 : found->second.probe_peak;
}

EXPORT void vmm_work_reset(int device) {  // starts a phase whose peak of allocated memory but the weights vmm_work_peak returns, apart from the others
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found != devices.end()) found->second.work_peak = found->second.allocated - found->second.weights;
}

EXPORT int64_t vmm_work_peak(int device) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    return found == devices.end() ? 0 : found->second.work_peak;
}

EXPORT int64_t vmm_probe_now(int device) {  // the allocated memory but the weights, as vmm_probe_peak counts it
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    return found == devices.end() ? 0 : found->second.allocated - found->second.weights;
}

EXPORT int64_t vmm_weights(int device) {  // live allocations made in weights scopes
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    return found == devices.end() ? 0 : found->second.weights;
}

EXPORT int vmm_weights_scope(int on) {  // this thread's next ordinary allocations are weights (counted apart from the probe); returns the previous state
    int previous = weights_scope;
    weights_scope = on != 0;
    return previous;
}

EXPORT int64_t vmm_room(int device) {  // VRAM that new memory may still take (see vram_short), the headroom not deducted
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    bind_context(found->second);
    RelaxedCapture relaxed(any_capture());
    return room_now(found->second);
}

EXPORT int vmm_gpu_memory(int device, int64_t* out) {  // out: the whole GPU's total and free VRAM (NVML, read now), the VRAM this process holds (process_usage); 0 when NVML does not answer
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    NvmlMemory gpu;
    if (found == devices.end() || !found->second.nvml_device || nvml.DeviceGetMemoryInfo(found->second.nvml_device, &gpu) != 0) return 0;
    bind_context(found->second);
    RelaxedCapture relaxed(any_capture());
    out[0] = static_cast<int64_t>(gpu.total);
    out[1] = static_cast<int64_t>(gpu.free);
    out[2] = process_usage(found->second);
    return 1;
}

EXPORT void vmm_empty_cache() {  // on every device: the freed ranges, spare chunks, cached small blocks and freed spills are given back
    std::lock_guard<std::mutex> guard(lock);
    if (!recovery_allowed()) return;  // a warmup alone runs eagerly: its synchronization is harmless
    CUcontext current = nullptr;
    cu.CtxGetCurrent(&current);
    for (auto& entry : devices) {
        if (entry.second.context != current) cu.CtxSetCurrent(entry.second.context);
        cu.CtxSynchronize();
        release_cached_memory(entry.second);
        release_spill_cache(entry.second);
    }
    if (!devices.empty()) cu.CtxSetCurrent(current);
}

// ------------------------------------------------------------------ debug mode, driven by mmgp/allocator/debug.py
EXPORT void vmm_debug_start(size_t threshold, int64_t (*origin)(size_t, int)) {
    std::lock_guard<std::mutex> guard(lock);
    debug_threshold.store(0);
    for (auto& entry : devices) debug_clear(entry.second, false);
    debug_origin = origin;
    debug_phase = debug_seq = 0;
    debug_t0 = std::chrono::steady_clock::now();
    debug_threshold.store(threshold);
}

EXPORT void vmm_debug_stop() {
    std::lock_guard<std::mutex> guard(lock);
    debug_threshold.store(0);
    for (auto& entry : devices) debug_clear(entry.second, false);
}

EXPORT void vmm_debug_reset() {  // new peaks and totals; the live records stay
    std::lock_guard<std::mutex> guard(lock);
    for (auto& entry : devices) debug_clear(entry.second, true);
}

EXPORT void vmm_debug_mark(int64_t phase) {  // the allocations that follow count for this phase's peak
    std::lock_guard<std::mutex> guard(lock);
    for (auto& entry : devices) debug_flush(entry.second);
    debug_phase = phase;
}

EXPORT int64_t vmm_debug_seq(void* ptr) {  // sequence number of the recorded allocation at ptr, -1 when not recorded
    std::lock_guard<std::mutex> guard(lock);
    for (auto& entry : devices) {
        auto found = entry.second.debug_live.find(reinterpret_cast<CUdeviceptr>(ptr));
        if (found != entry.second.debug_live.end()) return found->second.seq;
    }
    return -1;
}

EXPORT int64_t vmm_debug_phases(int device, int64_t* phases, int64_t max) {  // the phases whose peak was copied
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    debug_flush(found->second);
    int64_t n = 0;
    for (auto& peak : found->second.debug_peaks)
        if (peak.second.header.time > 0 && n < max) phases[n++] = peak.first;
    return n;
}

EXPORT int64_t vmm_debug_snapshot(int device, int64_t phase, DebugHeader* header, DebugEntry* entries, int64_t max) {
    // the peak of a phase, or with phase -1 the state when an allocation last failed; returns its number of entries
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    Device& d = found->second;
    debug_flush(d);
    const DebugSnapshot* snapshot = &d.debug_oom;
    if (phase >= 0) {
        auto peak = d.debug_peaks.find(phase);
        if (peak == d.debug_peaks.end()) return 0;
        snapshot = &peak->second;
    }
    *header = snapshot->header;
    return copy_entries(snapshot->entries, entries, max);
}

EXPORT int64_t vmm_debug_live(int device, DebugEntry* entries, int64_t max) {  // the recorded allocations alive now
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    std::vector<DebugEntry> live;
    for (auto& entry : found->second.debug_live) live.push_back(entry.second);
    return copy_entries(live, entries, max);
}

EXPORT int64_t vmm_debug_reserved_snapshot(int device, int64_t phase, DebugHeader* header, DebugEntry* entries, int64_t max) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    auto peak = found->second.debug_reserved_peaks.find(phase);
    if (peak == found->second.debug_reserved_peaks.end()) return 0;
    *header = peak->second.header;
    return copy_entries(peak->second.entries, entries, max);
}

EXPORT int64_t vmm_debug_heaps(int device, int64_t phase, int reserved, int64_t* out, int64_t max) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    const DebugSnapshot* snapshot = &found->second.debug_oom;
    if (phase >= 0) {
        auto& peaks = reserved ? found->second.debug_reserved_peaks : found->second.debug_peaks;
        auto peak = peaks.find(phase);
        if (peak == peaks.end()) return 0;
        snapshot = &peak->second;
    }
    const auto& heaps = snapshot->heaps;
    for (int64_t i = 0; i < std::min<int64_t>(max, heaps.size()); ++i)
        std::copy(heaps[i].begin(), heaps[i].end(), out + 13 * i);
    return static_cast<int64_t>(heaps.size());
}

EXPORT int64_t vmm_debug_origins(int device, int64_t* out, int64_t max) {  // 6 values per origin, see OriginTotals; returns the number of origins
    std::lock_guard<std::mutex> guard(lock);
    auto found = devices.find(device);
    if (found == devices.end()) return 0;
    int64_t n = 0;
    for (auto& entry : found->second.debug_origins) {
        if (n < max) {
            int64_t* row = out + 6 * n;
            row[0] = entry.first;
            row[1] = entry.second.count;
            row[2] = entry.second.bytes;
            row[3] = entry.second.max_size;
            row[4] = entry.second.freed;
            row[5] = entry.second.life_us;
        }
        ++n;
    }
    return n;
}
