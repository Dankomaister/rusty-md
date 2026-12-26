"""Sample user-space instruction pointers in the measured part of rmd-bench.

Requires Linux perf with record --control, binutils and a binary with line tables.
Use an ordinary release build. Set RMD_CPUS to pin the benchmark as usual.
Install llvm-addr2line for reproducible attribution of inlined functions.

  RMD_CPUS=0 python3 tools/pmu_samples.py --event cycles:u --period 1000003 -- \\
    target/release/rmd-bench nep:C portable 1 800 7 50 nve > samples.csv

The output preserves task IDs and unresolved samples for denominator checks.
Each row represents one sampled instruction pointer in a worker or main thread.
The inner and callers columns include only resolved rusty_md frames. Addresses
can skid past the triggering instruction. Use tools/counters.py for per-thread
counts and phase_report.py for wall times in an instrumented build.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess as sp
import sys
import tempfile

from counters import wait, resume


def toggle(pipe, ack, message):
    os.write(pipe, message)
    if not select.select([ack], [], [], 10)[0] or os.read(ack, 256).rstrip(b"\0\n") != b"ack":
        raise RuntimeError(f"perf did not acknowledge {message!r}")


def record(path, event, count, cmd):
    # Start disabled. Count the same rendezvous windows as counters.py.
    control, send = os.pipe()
    ack, reply = os.pipe()
    args = ["perf", "record", "-B", "-e", event, "-c", str(count), "-m", "128",
            "-D", "-1", f"--control=fd:{control},{reply}", "-o", str(path), "--", *cmd]
    try:
        with sp.Popen(args, stdin=sp.PIPE, stdout=sys.stderr, stderr=sp.PIPE, text=True,
                      pass_fds=(control, reply), start_new_session=True,
                      env=dict(os.environ, RMD_COUNTER_GATE="1")) as child:
            try:
                for _ in range(int(cmd[5])):
                    wait(child, "ready")
                    toggle(send, ack, b"enable\n")
                    resume(child)
                    wait(child, "done")
                    toggle(send, ack, b"disable\n")
                    resume(child)
                _, err = child.communicate(timeout=10)
                sys.stderr.write(err)
                if child.returncode:
                    raise RuntimeError("perf record failed")
            finally:
                # perf launches rmd-bench as a grandchild. On protocol failure
                # stop both, including a benchmark awaiting a resume byte.
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
    finally:
        for fd in (control, send, ack, reply):
            os.close(fd)


def locations(program, offsets):
    """ELF executable mapping offsets to virtual addresses, then inline frames."""
    headers = sp.check_output(["objdump", "-h", program], text=True)
    sections = [line.split() for line in headers.splitlines() if ".text " in line]
    (section,) = sections
    size, vma, _, start = [int(x, 16) for x in section[2:6]]
    targets = {v: v-start+vma for v in offsets if start <= v < start + size}
    query = "".join(f"0x{x:x}\n" for x in targets.values())
    # GNU addr2line 2.47 sometimes omits outer frames depending on
    # query order. Preserve unresolved samples even in that case.
    resolver = shutil.which("llvm-addr2line")
    if resolver is None:
        print("using addr2line, some inline frames may be missing", file=sys.stderr)
    back = sp.run([resolver or "addr2line", "-aifC", "-e", program], text=True, input=query,
                  stdout=sp.PIPE, check=True).stdout
    frames = {}
    for part in re.split("^0x", back, flags=re.MULTILINE)[1:]:
        pc, *lines = part.splitlines()
        offset = int(pc, 16) - vma + start
        stack = list(zip(lines[::2], lines[1::2], strict=True))
        frames[offset] = [(sym, file) for sym, file in stack if "rusty_md::" in sym]
    if frames.keys() != targets.keys():
        raise RuntimeError("incomplete addr2line output")
    return frames


def analyze(path, program):
    args = ["perf", "script", "-i", path, "--no-demangle", "-F", "tid,ip,dso,dsoff"]
    report = sp.run(args, text=True, capture_output=True, check=True)
    if report.stderr:
        sys.stderr.write(report.stderr)
        if "lost" in report.stderr.lower():
            raise RuntimeError("lost perf samples")
    samples = []
    programs = {}
    for line in report.stdout.splitlines():
        task, _, dso = line.split(maxsplit=2)
        file, _, offset = dso.removeprefix("(").removesuffix(")").rpartition("+0x")
        if file not in programs:
            programs[file] = bool(file) and Path(file).resolve() == program
        addr = int(offset, 16) if programs[file] else -1
        samples.append((task, addr))
    locations_by_offset = locations(program, sorted({v for _, v in samples}))
    out = csv.writer(sys.stdout)
    out.writerow(["tid", "offset", "inner", "file", "callers"])
    located = 0
    for task, addr in samples:
        stack = locations_by_offset.get(addr, [])
        located += bool(stack)
        func, source = stack[0] if stack else ("", "")
        out.writerow([task, addr, func, source, " ".join(f[0] for f in stack[1:])])
    print(f"{located} of {len(samples)} samples in rusty_md", file=sys.stderr)
    if not located:
        raise RuntimeError("no resolved library addresses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", default="cycles:u")
    parser.add_argument("--period", type=int, default=1000003)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    cmd = opts.command[1:] if opts.command[:1] == ["--"] else opts.command
    if len(cmd) < 6 or not cmd[5].isdigit() or int(cmd[5]) < 1:
        parser.error("pass -- PROGRAM CASE BACKEND WORKERS STEPS REPEATS ...")
    cmd[0] = str(Path(cmd[0]).resolve())
    if not Path(cmd[0]).is_file():
        parser.error("supply the path to rmd-bench")
    if not opts.event.endswith(":u") or opts.period < 1:
        parser.error("use a user-mode event and positive sample period")
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "data"
        record(path, opts.event, opts.period, cmd)
        analyze(path, Path(cmd[0]))


if __name__ == "__main__":
    main()
