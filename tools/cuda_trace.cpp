// External CUDA 13.5 CUPTI injector. Always run the ordinary release binary.
// This tool does not link to the simulation or insert timing code into it.
#include <cupti.h>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

namespace {
FILE *out;
CUpti_SubscriberHandle subscriber;
const char *modules;
void CUPTIAPI callback(void *, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void *payload) {
    if (domain != CUPTI_CB_DOMAIN_RESOURCE || id != CUPTI_CBID_RESOURCE_MODULE_LOADED) return;
    const auto *event = static_cast<const CUpti_ResourceData *>(payload);
    const auto *module = static_cast<const CUpti_ModuleResourceData *>(event->resourceDescriptor);
    if (!module || !module->pCubin || module->cubinSize == 0) std::abort();
    // Copy within the callback. Resource descriptors are borrowed and module
    // numbers can belong to distinct devices and contexts.
    static std::atomic<unsigned> next{0};
    char name[4096];
    int n = std::snprintf(name, sizeof(name), "%s/%u-%u.cubin", modules, next.fetch_add(1), module->moduleId);
    if (n < 0 || static_cast<size_t>(n) >= sizeof(name)) std::abort();
    auto *f = std::fopen(name, "wbx");
    if (!f) {
        std::perror(name);
        std::abort();
    }
    if (std::fwrite(module->pCubin, 1, module->cubinSize, f) != module->cubinSize ||
        std::fclose(f) != 0) std::abort();
}

void checked(CUptiResult rc, const char *what) {
    if (rc != CUPTI_SUCCESS) {
        const char *reason = "unknown";
        cuptiGetResultString(rc, &reason);
        std::fprintf(stderr, "CUPTI %s failed (%d) %s\n", what, rc, reason);
        std::abort();
    }
}

void write(const char *kind, const char *name, uint64_t start, uint64_t end,
           uint32_t corr, int device = -1, int stream = -1, uint64_t bytes = 0,
           int blocks = 0, int threads = 0, int registers = 0, unsigned local = 0,
           uint64_t node = 0, uint64_t address = 0) {
    std::fprintf(out, "%s,%s,%" PRIu64 ",%" PRIu64 ",%u,%d,%d,%" PRIu64
                 ",%d,%d,%d,%u,%" PRIu64 ",%" PRIu64 "\n",
                 kind, name, start, end, corr, device, stream, bytes, blocks, threads,
                 registers, local, node, address);
}

const char *transfer(unsigned value) {
    switch (value) {
        case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: return "HtoD";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: return "DtoH";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: return "DtoD";
        case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: return "PtoP";
        default: return "other";
    }
}

void record(CUpti_Activity *event) {
    switch (event->kind) {
        case CUPTI_ACTIVITY_KIND_KERNEL:
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            auto *x = reinterpret_cast<CUpti_ActivityKernel13 *>(event);
            write("kernel", x->name, x->start, x->end, x->correlationId,
                  x->deviceId, x->streamId, 0, x->gridX * x->gridY * x->gridZ,
                  x->blockX * x->blockY * x->blockZ, x->registersPerThread,
                  x->localMemoryPerThread, x->graphNodeId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_DRIVER: {
            auto *x = reinterpret_cast<CUpti_ActivityAPI *>(event);
            const char *name = nullptr;
            checked(cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API, x->cbid, &name), "driver API name");
            write("api", name, x->start, x->end, x->correlationId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY: {
            auto *x = reinterpret_cast<CUpti_ActivityMemcpy7 *>(event);
            write("copy", transfer(x->copyKind), x->start, x->end, x->correlationId,
                  x->deviceId, x->streamId, x->bytes, 0, 0, 0, 0, x->graphNodeId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY2: {
            auto *x = reinterpret_cast<CUpti_ActivityMemcpyPtoP4 *>(event);
            write("copy", "PtoP", x->start, x->end, x->correlationId,
                  x->dstDeviceId, x->streamId, x->bytes, 0, 0, 0, 0, x->graphNodeId, x->srcDeviceId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMSET: {
            auto *x = reinterpret_cast<CUpti_ActivityMemset5 *>(event);
            write("set", "memset", x->start, x->end, x->correlationId, x->deviceId,
                  x->streamId, x->bytes, 0, 0, 0, 0, x->graphNodeId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMORY2: {
            auto *x = reinterpret_cast<CUpti_ActivityMemory4 *>(event);
            if (x->memoryKind == CUPTI_ACTIVITY_MEMORY_KIND_DEVICE) {
                bool alloc = x->memoryOperationType == CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_ALLOCATION;
                write("memory", alloc ? "allocate" : "release", x->timestamp, x->timestamp,
                      x->correlationId, x->deviceId, x->streamId, x->bytes, 0, 0, 0, 0, 0, x->address);
            }
            break;
        }
        case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: {
            auto *x = reinterpret_cast<CUpti_ActivitySynchronization2 *>(event);
            const char *kind = "other";
            switch (x->type) {
                case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_EVENT_SYNCHRONIZE: kind = "event"; break;
                case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_WAIT_EVENT: kind = "wait"; break;
                case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_SYNCHRONIZE: kind = "stream"; break;
                case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_CONTEXT_SYNCHRONIZE: kind = "context"; break;
                default: break;
            }
            write("sync", kind, x->start, x->end, x->correlationId, -1, x->streamId);
            break;
        }
        default: break;
    }
}

void CUPTIAPI request(uint8_t **data, size_t *bytes, size_t *limit, CUpti_BufferCallbackRequestInfo *) {
    *bytes = 8U << 20;
    *data = static_cast<uint8_t *>(std::malloc(*bytes));
    if (!*data) std::abort();
    *limit = 0;
}

void CUPTIAPI complete(uint8_t *data, size_t, size_t valid, CUpti_BufferCallbackCompleteInfo *) {
    if (valid) {
        CUpti_Activity *event = nullptr;
        flockfile(out);
        for (;;) {
            auto rc = cuptiActivityGetNextRecord_v2(subscriber, data, valid, &event);
            if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
            checked(rc, "activity record");
            record(event);
        }
        funlockfile(out);
        size_t dropped = 0;
        checked(cuptiActivityGetNumDroppedRecords_v2(subscriber, nullptr, 0, &dropped), "dropped count");
        if (dropped) {
            std::fprintf(stderr, "CUPTI dropped %zu records\n", dropped);
            std::abort();
        }
    }
    std::free(data);
}

CUpti_ActivityKind kinds[] = {
        CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMCPY2,
        CUPTI_ACTIVITY_KIND_SYNCHRONIZATION, CUPTI_ACTIVITY_KIND_MEMSET, CUPTI_ACTIVITY_KIND_MEMORY2,
        CUPTI_ACTIVITY_KIND_DRIVER
    };
void finish() {
    checked(cuptiGetLastError(), "last error");
    for (auto k : kinds) checked(cuptiActivityDisable_v2(subscriber, k, nullptr), "disable");
    checked(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "final flush");
    if (std::fflush(out) != 0 || std::ferror(out)) std::abort();
}
}  // namespace

extern "C" int InitializeInjection() {
    const char *path = std::getenv("RMD_CUDA_TRACE");
    if (!path) return 0;
    out = std::fopen(path, "wx");
    if (!out) {
        std::perror(path);
        std::abort();
    }
    std::fprintf(out, "kind,name,start_ns,end_ns,corr,device,stream,bytes,blocks,threads,regs,local,node,address\n");
    CUpti_SubscriberParams params{};
    params.structSize = sizeof(params);
    checked(cuptiSubscribe_v2(&subscriber, callback, nullptr, &params), "subscribe");
    modules = std::getenv("RMD_CUDA_MODULES");
    if (modules) checked(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE,
        CUPTI_CBID_RESOURCE_MODULE_LOADED), "enable module capture");
    checked(cuptiActivityRegisterCallbacks_v2(subscriber, request, complete), "register");
    for (auto k : kinds) checked(cuptiActivityEnable_v2(subscriber, k, nullptr), "enable");
    if (std::atexit(finish) != 0) std::abort();
    return 1;
}
