"""Compute launch resource limits for kernels seen by CUPTI.

Reads the same embedded PTX as the production executable and loads it with
cuModuleLoadData on each requested CUDA-visible device. All rusty-md launches
use zero dynamic shared memory. The occupancy figures are upper bounds from
the driver and grid geometry. They do not measure achieved utilization.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import ctypes as c
from pathlib import Path
from statistics import median

from check_cuda_binary import module
from cuda_memory import check
import cuda_selection as gpu


def number(function, *args):
    value = c.c_int()
    check(function, c.byref(value), *args)
    return value.value


@contextmanager
def activated(driver, ordinal, image):
    device = number(driver.cuDeviceGet, ordinal)
    context = c.c_void_p()
    check(driver.cuDevicePrimaryCtxRetain, c.byref(context), device)
    try:
        check(driver.cuCtxSetCurrent, context)
        loaded = c.c_void_p()
        check(driver.cuModuleLoadData, c.byref(loaded), c.c_char_p(image))
        try:
            yield device, loaded
        finally:
            check(driver.cuModuleUnload, loaded)
    finally:
        check(driver.cuCtxSetCurrent, None)
        check(driver.cuDevicePrimaryCtxRelease_v2, device)


def analyze(driver, ordinal, image, records):
    with activated(driver, ordinal, image) as (dev, loaded):
        # CUdevice_attribute and CUfunction_attribute in cuda.h.
        warp = number(driver.cuDeviceGetAttribute, 10, dev)
        sms = number(driver.cuDeviceGetAttribute, 16, dev)
        max_warps = number(driver.cuDeviceGetAttribute, 39, dev) // warp
        for (trace, name, blocks, threads, regs, local), times in sorted(records.items()):
            function = c.c_void_p()
            check(driver.cuModuleGetFunction, c.byref(function), loaded, name.encode())
            compiled = number(driver.cuFuncGetAttribute, 4, function)
            private = number(driver.cuFuncGetAttribute, 3, function)
            # CUPTI may report zero local memory even when the loaded
            # function has a stack frame. Retain the two records separately.
            shared = number(driver.cuFuncGetAttribute, 1, function)
            active = number(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                            function, threads, c.c_size_t(0))
            warps = (threads + warp - 1) // warp
            limit = active * warps / max_warps
            grid = min(limit, blocks * warps / (max_warps * sms))
            yield dict(trace=trace, device=ordinal, name=name, launches=len(times),
                       median_us=median(times), total_us=sum(times), sms=sms,
                       grid_blocks=blocks, threads_per_block=threads, regs_per_thread=compiled,
                       local_bytes_per_thread=private, shared_bytes_per_block=shared,
                       cupti_regs=regs, cupti_local_bytes=local,
                       max_warps_per_sm=max_warps, active_blocks_per_sm=active,
                       resource_limit_pct=100 * limit, grid_limit_pct=100 * grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--cubin", type=Path, help="query the packaged native image")
    parser.add_argument("--devices", required=True)
    opt = parser.parse_args()
    ids = gpu.ordinals(opt.devices)
    native = opt.cubin.read_bytes() if opt.cubin else None
    ptx = module(opt.binary, native)
    image = native if native is not None else ptx
    groups = {device: defaultdict(list) for device in ids}
    for path in opt.traces:
        seen = set()
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["kind"] != "kernel":
                    continue
                device = int(r["device"])
                if device not in groups:
                    raise ValueError(f"{path} contains unexpected device {device}")
                seen.add(device)
                key = (str(path), r["name"], *(int(r[k]) for k in ("blocks", "threads", "regs", "local")))
                duration = (int(r["end_ns"]) - int(r["start_ns"])) / 1000
                if duration <= 0 or min(key[2:4]) < 1:
                    raise ValueError(f"invalid kernel record {r}")
                groups[device][key].append(duration)
        if sorted(seen) != ids:
            raise ValueError(f"{path} expected devices {ids}, observed {sorted(seen)}")
    driver = c.CDLL("libcuda.so.1")
    check(driver.cuInit, 0)
    rows = [r for device in ids for r in analyze(driver, device, image, groups[device])]
    with opt.out.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} launch configurations on {ids} matched to loaded functions")
    for actual, recorded in [("regs_per_thread", "cupti_regs"),
                             ("local_bytes_per_thread", "cupti_local_bytes")]:
        different = sorted({row["name"] for row in rows if row[actual] != row[recorded]})
        if different:
            print(f"{actual} differs from {recorded} on {', '.join(different)}")


if __name__ == "__main__":
    main()
