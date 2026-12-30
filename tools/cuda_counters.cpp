// Optional host-side CUPTI measurements for cuda_counters.py. Only the
// benchmark's phase boundaries call this file. No model or state access.
#include <cuda.h>
#include <cupti.h>
#include <cupti_pcsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_range_profiler.h>
#include <range_profiling.h> // NVIDIA CUDA 13.5 CUPTI sample helper
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
void require(bool ok, const std::string &message) {
    if (!ok) {
        std::cerr << "CUDA counters: " << message << '\n';
        std::exit(2);
    }
}
void checked(CUptiResult rc, const char *op) {
    if (rc == CUPTI_SUCCESS) return;
    const char *msg = nullptr;
    cuptiGetResultString(rc, &msg);
    require(false, std::string(op) + " failed: " + (msg ? msg : std::to_string(rc)));
}
#define PROFILE(expr) checked((expr), #expr)
#define INIT(type, name)                                                                                     \
    type name{};                                                                                             \
    name.structSize = type##_STRUCT_SIZE
#define PC(type, name)                                                                                       \
    type name{};                                                                                             \
    name.size = type##Size;                                                                                  \
    name.ctx = context
using Bytes = std::vector<uint8_t>;
CUcontext context;
std::string prefix;
bool sample;

void save(const std::string &extension, const Bytes &buffer) {
    auto path = prefix + extension;
    auto *file = std::fopen(path.c_str(), "wbx");
    require(file && !buffer.empty(), "cannot create " + path);
    require(std::fwrite(buffer.data(), 1, buffer.size(), file) == buffer.size() && std::fclose(file) == 0,
            "cannot write " + path);
}

// Each process collects one pass, either over the measured interval or
// over individual launches from the beginning of warmup.
struct Counters {
    std::vector<std::string> tokens;
    std::vector<const char *> names;
    Bytes availability, config, image;
    std::unique_ptr<RangeProfilerTarget> target;
    CUpti_Profiler_Host_Object *host = nullptr;

    size_t nodes = 0;

    void start(int device, const std::string &list, size_t count) {
        nodes = count;
        std::stringstream stream(list);
        std::string token;
        while (std::getline(stream, token, ','))
            tokens.push_back(token);
        require(!tokens.empty(), "missing metric names");
        for (const auto &t : tokens)
            names.push_back(t.c_str());
        RangeProfilerConfig options{nodes + 1, 1, 1};
        target = std::make_unique<RangeProfilerTarget>(context, options);
        std::string chip;
        PROFILE(RangeProfilerTarget::GetChipName(device, chip));
        PROFILE(RangeProfilerTarget::GetCounterAvailabilityImage(context, availability));
        INIT(CUpti_Profiler_Host_Initialize_Params, init);
        init.profilerType = CUPTI_PROFILER_TYPE_RANGE_PROFILER;
        init.pChipName = chip.c_str();
        init.pCounterAvailabilityImage = availability.data();
        PROFILE(cuptiProfilerHostInitialize(&init));
        host = init.pHostObject;
        INIT(CUpti_Profiler_Host_ConfigAddMetrics_Params, add);
        add.pHostObject = host;
        add.ppMetricNames = names.data();
        add.numMetrics = names.size();
        PROFILE(cuptiProfilerHostConfigAddMetrics(&add));
        INIT(CUpti_Profiler_Host_GetConfigImageSize_Params, len);
        len.pHostObject = host;
        PROFILE(cuptiProfilerHostGetConfigImageSize(&len));
        config.resize(len.configImageSize);
        INIT(CUpti_Profiler_Host_GetConfigImage_Params, data);
        data.pHostObject = host;
        data.pConfigImage = config.data();
        data.configImageSize = config.size();
        PROFILE(cuptiProfilerHostGetConfigImage(&data));
        INIT(CUpti_Profiler_Host_GetNumOfPasses_Params, passes);
        passes.pConfigImage = config.data();
        passes.configImageSize = config.size();
        PROFILE(cuptiProfilerHostGetNumOfPasses(&passes));
        std::cerr << "profiler," << device << ',' << chip << ',' << passes.numOfPasses << '\n';
        require(passes.numOfPasses == 1, "split this group into separate passes");
        PROFILE(target->EnableRangeProfiler("none"));
        PROFILE(target->CreateCounterDataImage(names, image));
        PROFILE(target->SetConfig(nodes ? CUPTI_AutoRange : CUPTI_UserRange,
                                  nodes ? CUPTI_KernelReplay : CUPTI_UserReplay, config, image));
        PROFILE(target->StartRangeProfiler());
        if (!nodes) PROFILE(target->PushRange("timesteps"));
    }

    void stop() {
        if (!nodes) PROFILE(target->PopRange());
        PROFILE(target->StopRangeProfiler());
        require(target->IsAllPassSubmitted(), "incomplete GPU metric pass");
        PROFILE(target->DecodeCounterData());
        save(".available", availability);
        save(".config", config);
        save(".data", image);
        INIT(CUpti_RangeProfiler_GetCounterDataInfo_Params, info);
        info.pCounterDataImage = image.data();
        info.counterDataImageSize = image.size();
        PROFILE(cuptiRangeProfilerGetCounterDataInfo(&info));
        require(info.numTotalRanges == (nodes ? nodes : 1), "unexpected range count");
        std::vector<double> values(names.size());
        INIT(CUpti_Profiler_Host_EvaluateToGpuValues_Params, ev);
        ev.pHostObject = host;
        ev.pCounterDataImage = image.data();
        ev.counterDataImageSize = image.size();
        ev.ppMetricNames = names.data();
        ev.numMetrics = names.size();
        ev.pMetricValues = values.data();
        std::ostringstream result;
        result << std::setprecision(17);
        for (size_t n = 0; n < info.numTotalRanges; ++n) {
            if (nodes) {
                INIT(CUpti_RangeProfiler_CounterData_GetRangeInfo_Params, label);
                label.pCounterDataImage = image.data();
                label.counterDataImageSize = image.size();
                label.rangeIndex = n;
                label.rangeDelimiter = "/";
                PROFILE(cuptiRangeProfilerCounterDataGetRangeInfo(&label));
                result << "node," << n << ',' << label.rangeName << '\n';
            }
            ev.rangeIndex = n;
            PROFILE(cuptiProfilerHostEvaluateToGpuValues(&ev));
            for (size_t i = 0; i < values.size(); ++i) {
                require(std::isfinite(values[i]), "invalid metric result: " + tokens[i]);
                result << "measured," << tokens[i] << ',' << values[i] << '\n';
            }
        }
        std::cerr << result.str();
        INIT(CUpti_Profiler_Host_Deinitialize_Params, finish);
        finish.pHostObject = host;
        PROFILE(cuptiProfilerHostDeinitialize(&finish));
        PROFILE(target->DisableRangeProfiler());
        target.reset();
    }
} counters;

// The configuration and the final read require separate, live storage.
struct Buffer {
    CUpti_PCSamplingData samples{};
    std::vector<CUpti_PCSamplingPCData> pcs;
    std::vector<CUpti_PCSamplingStallReason> stalls;
    void init(size_t reasons) {
        pcs.resize(100000);
        stalls.resize(pcs.size() * reasons);
        for (size_t i = 0; i < pcs.size(); ++i)
            pcs[i].stallReason = &stalls[i * reasons];
        samples.size = sizeof(samples);
        samples.collectNumPcs = pcs.size();
        samples.pPcData = pcs.data();
    }
};
struct Sampler {
    Buffer scratch, report;
    std::map<unsigned, std::string> labels;
    void start() {
        PC(CUpti_PCSamplingEnableParams, en);
        PROFILE(cuptiPCSamplingEnable(&en));
        size_t n = 0;
        PC(CUpti_PCSamplingGetNumStallReasonsParams, total);
        total.numStallReasons = &n;
        PROFILE(cuptiPCSamplingGetNumStallReasons(&total));
        require(n > 0 && n <= 256, "unexpected stall reason count");
        std::vector<uint32_t> ids(n);
        std::vector<char> buf(n * CUPTI_STALL_REASON_STRING_SIZE);
        std::vector<char *> reason(n);
        for (size_t i = 0; i < n; ++i)
            reason[i] = &buf[i * CUPTI_STALL_REASON_STRING_SIZE];
        PC(CUpti_PCSamplingGetStallReasonsParams, reasons);
        reasons.numStallReasons = n;
        reasons.stallReasonIndex = ids.data();
        reasons.stallReasons = reason.data();
        PROFILE(cuptiPCSamplingGetStallReasons(&reasons));
        for (size_t i = 0; i < n; ++i)
            require(labels.emplace(ids[i], reason[i]).second, "duplicate stall reason");
        scratch.init(n);
        report.init(n);
        CUpti_PCSamplingConfigurationInfo op[2]{};
        op[0].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
        op[0].attributeData.enableStartStopControlData.enableStartStopControl = 1;
        op[1].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
        op[1].attributeData.samplingDataBufferData.samplingDataBuffer = &scratch.samples;
        PC(CUpti_PCSamplingConfigurationInfoParams, params);
        params.numAttributes = 2;
        params.pPCSamplingConfigurationInfo = op;
        PROFILE(cuptiPCSamplingSetConfigurationAttribute(&params));
        PC(CUpti_PCSamplingStartParams, start);
        PROFILE(cuptiPCSamplingStart(&start));
    }

    void stop() {
        DRIVER_API_CALL(cuCtxSynchronize());
        PC(CUpti_PCSamplingStopParams, end);
        PROFILE(cuptiPCSamplingStop(&end));
        PC(CUpti_PCSamplingGetDataParams, read);
        auto &r = report.samples;
        read.pcSamplingData = &r;
        PROFILE(cuptiPCSamplingGetData(&read));
        std::cerr << "samples," << r.totalSamples << ',' << r.totalNumPcs << ',' << r.remainingNumPcs << ','
                  << r.droppedSamples << ',' << r.nonUsrKernelsTotalSamples << '\n';
        require(r.totalNumPcs && !r.remainingNumPcs && !r.droppedSamples && !r.hardwareBufferFull &&
                    r.nonUsrKernelsTotalSamples < r.totalSamples,
                "incomplete PC data, try a shorter isolated run");
        auto *out = std::fopen((prefix + ".csv").c_str(), "wx");
        require(out, "cannot create PC file");
        std::fprintf(out, "crc,kernel,offset,reason,count\n");
        for (size_t i = 0; i < r.totalNumPcs; ++i) {
            auto &pc = r.pPcData[i];
            for (size_t j = 0; j < pc.stallReasonCount; ++j) {
                auto stall = pc.stallReason[j];
                if (stall.samples)
                    std::fprintf(out, "%zu,%s,%zu,%s,%u\n", size_t(pc.cubinCrc), pc.functionName,
                                 size_t(pc.pcOffset), labels.at(stall.pcSamplingStallReasonIndex).c_str(),
                                 stall.samples);
            }
        }
        require(!std::ferror(out) && std::fclose(out) == 0, "writing PC data");
        PC(CUpti_PCSamplingDisableParams, disable);
        PROFILE(cuptiPCSamplingDisable(&disable));
        // CUPTI can share one name pointer among many records.
        std::set<char *> names;
        for (auto *b : {&report.samples, &scratch.samples})
            for (size_t i = 0; i < b->totalNumPcs; ++i)
                names.insert(b->pPcData[i].functionName);
        for (auto *name : names)
            std::free(name);
    }
} sampler;
} // namespace

// Called from the Rust benchmark thread. The C++ profiler never
// unwinds into the client. In the activity pass only, an otherwise
// unused driver call marks each phase in the launch correlation order.
// It does not enqueue device work or require a second CUPTI subscriber.
extern "C" void measure_cuda_stamp(size_t phase) noexcept {
    unsigned version = 0;
    CUcontext current = nullptr;
    DRIVER_API_CALL(cuCtxGetCurrent(&current));
    DRIVER_API_CALL(cuCtxGetApiVersion(current, &version));
    std::cerr << "phase," << phase << ',' << version << '\n';
}
extern "C" void measure_cuda_begin(size_t nodes) noexcept {
    const char *mode = std::getenv("RMD_COUNTER_GATE");
    const char *stem = std::getenv("RMD_COUNTER_RAW");
    DRIVER_API_CALL(cuCtxGetCurrent(&context));
    require(context && stem && mode, "missing context or profiler arguments");
    prefix = stem;
    int device = -1;
    DRIVER_API_CALL(cuCtxGetDevice(&device));
    std::cerr << "device," << device << '\n';
    sample = std::string(mode) == "pc";
    if (sample)
        sampler.start();
    else
        counters.start(device, mode, nodes);
}
extern "C" void measure_cuda_end() noexcept {
    CUcontext current = nullptr;
    DRIVER_API_CALL(cuCtxGetCurrent(&current));
    require(current == context, "CUDA context changed");
    if (sample)
        sampler.stop();
    else
        counters.stop();
}
