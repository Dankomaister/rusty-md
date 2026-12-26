"""Linux x86-64 userspace counters for a child rmd-bench, outside Cargo.

Example from the project root (seven independent measurement windows):
  RMD_CPUS=0 python3 tools/counters.py --events zen5-width -- \
    target/release/rmd-bench nep:C avx512 1 800 7 50 nve

Events cover the interval between two pipe rendezvous with the benchmark.
This includes a little extra scheduling and worker spin time at each end.
All counts are per thread, never summed with the parent. Linux must permit
perf_event_open on our child. No elevated access is required or requested.
"""
import argparse
import csv
import ctypes
import fcntl
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

# perf_event_attr type, config. Raw events are for AMD Zen 5 only.
# Source: Linux tools/perf/pmu-events/arch/x86/amdzen5/{floating-point,load-store}.json
EVENTS = {
    "basic": dict(cycles=(0, 0), instructions=(0, 1),
                  branches=(0, 4), branch_misses=(0, 5)),
    "zen5-width": dict(fp_scalar=(4, 0x0408), fp128=(4, 0x0808),
                       fp256=(4, 0x1008), fp512=(4, 0x2008)),
    "zen5-math": dict(fp_all=(4, 0x0F03), fp_mac=(4, 0x0803)),
    "zen5-memory": dict(loads=(4, 0x0129), stores=(4, 0x0229),
                        fills=(4, 0xFF43), from_l2=(4, 0x0143)),
}
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.syscall.restype = ctypes.c_long


def open_event(tid, kind, config):
    # perf_event_attr from linux/perf_event.h. Read count, time enabled and
    # time running. Start disabled, exclude kernel and hypervisor events.
    attr = ctypes.create_string_buffer(128)
    struct.pack_into("=IIQQQQQ", attr, 0, kind, 128, config, 0, 0, 3, 0x61)
    fd = LIBC.syscall(298, attr, tid, -1, -1, 0)
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, f"perf_event_open: {os.strerror(code)}")
    return fd


def wait(child, label):
    # Profile builds write timing summaries after each completed window.
    # Forward ordinary diagnostics and keep the two markers in strict order.
    for msg in child.stderr:
        if msg.startswith("rmd-counter "):
            if msg.strip() != f"rmd-counter {label}":
                raise RuntimeError(f"expected a {label} marker, got {msg!r}")
            return
        sys.stderr.write(msg)
    raise RuntimeError(f"benchmark exited before the {label} marker")


def resume(child):
    child.stdin.buffer.write(b"\x01")
    child.stdin.flush()


def trial(child, events):
    wait(child, "ready")
    # Use the same assignment indices as the trace and the affinity list.
    # Linux can recycle or wrap thread IDs.
    workers = []
    for path in Path(f"/proc/{child.pid}/task").glob("*/schedstat"):
        index = 0
        if int(path.parent.name) != child.pid:
            name = path.with_name("comm").read_text().strip()
            if not name.startswith("rusty-md-"):
                raise RuntimeError(f"unexpected worker thread {name!r}")
            index = int(name.removeprefix("rusty-md-"))
        workers.append((index, path))
    workers.sort()
    if not workers or any(i != index for i, (index, _) in enumerate(workers)):
        raise RuntimeError(f"cannot identify worker threads: {workers}")
    stats = [path for _, path in workers]
    fds = {}
    try:
        for i, status in enumerate(stats):
            for event, encoding in events.items():
                fds[i, event] = open_event(int(status.parent.name), *encoding)
        before = [list(map(int, stat.read_text().split())) for stat in stats]
        for fd in fds.values():
            fcntl.ioctl(fd, 0x2400, 0)  # PERF_EVENT_IOC_ENABLE
        resume(child)
        wait(child, "done")
        for fd in fds.values():
            fcntl.ioctl(fd, 0x2401, 0)  # PERF_EVENT_IOC_DISABLE
        rows = []
        for i, status in enumerate(stats):
            current = map(int, status.read_text().split())
            run, delay, slices = (x-y for x, y in zip(current, before[i], strict=True))
            row = dict(worker=i, runtime_ns=run, runqueue_ns=delay, slices=slices)
            for name in events:
                count, enabled, running = struct.unpack("=QQQ", os.read(fds[i, name], 24))
                # A parked helper can spend the entire window off CPU.
                # Accept zero enabled time only with a zero event count
                # and positive evidence of an unchanged scheduling record.
                idle = (i != 0 and before[i][0] > 0 and before[i][2] > 0
                        and run == delay == slices == 0)
                if running != enabled or (not enabled and (count or not idle)):
                    raise RuntimeError(f"worker {i} counter {name} ran for {running}/{enabled} ns, "
                                       "counters multiplexed or stopped")
                row[name] = count
            rows.append(row)
        resume(child)
        return rows
    finally:
        for fd in fds.values():
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", choices=EVENTS, default="basic")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if len(cmd) < 6:
        parser.error("pass -- PROGRAM CASE BACKEND WORKERS STEPS REPEATS ...")
    if int(cmd[5]) < 1:
        parser.error("repeats must be positive")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("perf_event_open system call number requires x86-64 Linux")
    if args.events.startswith("zen5") and "AuthenticAMD" not in Path("/proc/cpuinfo").read_text():
        parser.error("use the raw event sets only on AMD Zen 5")
    env = dict(os.environ, RMD_COUNTER_GATE="1")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=sys.stderr,
                          stderr=subprocess.PIPE, env=env, text=True) as child:
        try:
            writer = None
            for rep in range(1, int(cmd[5]) + 1):
                rows = trial(child, EVENTS[args.events])
                if len(rows) != int(cmd[3]):
                    raise RuntimeError("worker count mismatch")
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=["rep", *rows[0]])
                    writer.writeheader()
                for row in rows:
                    writer.writerow(dict(rep=rep, **row))
            _, err = child.communicate()
            sys.stderr.write(err)
            if child.returncode:
                raise RuntimeError("rmd-bench failed")
        finally:
            if child.poll() is None:
                child.kill()


if __name__ == "__main__":
    main()
