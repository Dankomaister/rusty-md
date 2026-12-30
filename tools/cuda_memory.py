"""Sample the per-process NVML footprint in a separate diagnostic replay.

Run on Linux with the release executable as the direct child. Resolve
CUDA-visible ordinals by UUID so the selection also works after masking.
The high-water mark is a sampled lower bound including context and module
memory. Use CUPTI separately for exact explicit allocation sizes.
"""
import argparse
import csv
import ctypes as c
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

import cuda_selection as gpu


class Process(c.Structure):
    # nvmlProcessInfo_t for nvmlDeviceGetComputeRunningProcesses_v3
    _fields_ = [("pid", c.c_uint), ("bytes", c.c_ulonglong),
                ("gpu", c.c_uint), ("compute", c.c_uint)]


class Temperature(c.Structure):
    _fields_ = [("version", c.c_uint), ("sensor", c.c_uint), ("degrees", c.c_int)]


def check(function, *args):
    code = function(*args)
    if code != 0:
        raise RuntimeError(f"{function.__name__} returned {code}")


def handles(nvml, devices):
    driver = c.CDLL("libcuda.so.1")
    check(driver.cuInit, 0)
    count = c.c_int()
    check(driver.cuDeviceGetCount, c.byref(count))
    for device in gpu.ordinals(devices):
        if device >= count.value:
            raise ValueError(f"GPU {device} unavailable ({count.value} visible)")
        index = c.c_int()
        check(driver.cuDeviceGet, c.byref(index), device)
        identifier = (c.c_ubyte * 16)()
        check(driver.cuDeviceGetUuid_v2, c.byref(identifier), index)
        name = f"GPU-{uuid.UUID(bytes=bytes(identifier))}"
        handle = c.c_void_p()
        check(nvml.nvmlDeviceGetHandleByUUID, name.encode(), c.byref(handle))
        yield device, name, handle


def memory(nvml, handle, pid):
    capacity = 16
    while True:
        rows = (Process * capacity)()
        count = c.c_uint(capacity)
        rc = nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle, c.byref(count), rows)
        if rc == 7:  # NVML_ERROR_INSUFFICIENT_SIZE
            capacity = max(capacity * 2, count.value)
            continue
        if rc != 0:
            raise RuntimeError(f"NVML compute process query returned {rc}")
        for i in range(count.value):
            if rows[i].pid == pid:
                used = rows[i].bytes
                if used == 2**64 - 1:
                    raise RuntimeError(f"NVML memory unavailable for PID {pid}")
                return used
        return 0


def record(nvml, opt):
    selected = list(handles(nvml, opt.devices))
    peaks = {device: 0 for device, _, _ in selected}
    print(shlex.join(opt.command), file=sys.stderr)
    with opt.out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("elapsed_ns ordinal uuid pid used_bytes sm_mhz temperature_c".split())
        start = time.perf_counter_ns()
        with subprocess.Popen(opt.command) as proc:
            while proc.poll() is None:
                for device, name, handle in selected:
                    used = memory(nvml, handle, proc.pid)
                    mhz = c.c_uint()
                    temp = Temperature(c.sizeof(Temperature) | (1 << 24), 0, 0)
                    check(nvml.nvmlDeviceGetClockInfo, handle, 1, c.byref(mhz))
                    check(nvml.nvmlDeviceGetTemperatureV, handle, c.byref(temp))
                    peaks[device] = max(peaks[device], used)
                    writer.writerow([time.perf_counter_ns() - start, device, name,
                                     proc.pid, used, mhz.value, temp.degrees])
                try:
                    proc.wait(timeout=opt.interval_ms / 1000)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, opt.command)
    for device, peak in peaks.items():
        if not peak:
            raise ValueError(f"no resident bytes observed on GPU {device}")
        print(f"GPU {device} sampled peak {peak} bytes ({peak / 2**20:.3f} MiB)", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--interval-ms", type=int, default=10)
    parser.add_argument("out", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    opt = parser.parse_args()
    if not opt.command or opt.interval_ms < 1:
        parser.error("provide a positive interval and an executable with arguments")
    nvml = c.CDLL("libnvidia-ml.so.1")
    check(nvml.nvmlInit_v2)
    try:
        record(nvml, opt)
    finally:
        check(nvml.nvmlShutdown)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
