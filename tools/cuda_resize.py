"""Recover completed steps from a single-device rmd-bench trace with list growth.

A queued CUDA graph may have submitted more timesteps than actually ran.
A direct kick after graph execution completes the interrupted step. Trace
RMD_REBUILD_STEPS on an identical, step-at-a-time replay to locate that
step. Keep unused launches in the timeline and charge them to the resize.
"""
from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True)
class Recovery:
    step: int
    target: int
    kick: int
    allocated: int
    released: int
    uploaded: int
    downloaded: int
    replay_downloaded: int

    @property
    def masked(self):
        return self.target - self.step


def plan(steps, warmup, interval, submitted, replayed):
    """Match interrupted batches to the absolute sample or run boundary."""
    if steps <= 0 or warmup < 0 or interval < 0:
        raise ValueError("invalid run length or output interval")
    if len(replayed) != len(submitted):
        raise ValueError("the two traces show different numbers of storage expansions")
    result = []
    previous = skipped = 0
    for raw, step in zip(submitted, replayed, strict=True):
        if not previous < step <= warmup + steps:
            raise ValueError(f"invalid resumed step {step}")
        if step <= warmup:
            target = warmup
        elif interval:
            target = min(warmup + steps, step + (-step) % interval)
        else:
            target = warmup + steps
        if raw != target + skipped:
            raise ValueError(f"resumed step {step} at submission {raw}, expected {target + skipped}")
        result.append((step, target))
        skipped += target - step
        previous = step
    return result


def expansions(rows):
    kernels = [r for r in rows if r["kind"] == "kernel"]
    devices = {r["device"] for r in kernels}
    if len(devices) != 1:
        raise ValueError("resize accounting requires a single-device graph trace")
    drifts = []
    resumed = {}
    regular = 0
    last_graph = 0
    for i, r in enumerate(kernels):
        if i and r["start_ns"] <= kernels[i - 1]["start_ns"]:
            raise ValueError("ambiguous kernel order in a fixed-system graph trace")
        name = r["name"]
        if name == "drift":
            if not r["node"] or regular != len(drifts):
                raise ValueError("expected one graph kick per submitted drift")
            drifts.append(i)
        if r["node"]:
            last_graph = r["end_ns"]
        if name != "kick":
            continue
        if (i + 1 == len(kernels)
                or kernels[i + 1]["name"] not in {"finish", "finish_nve"}
                or bool(kernels[i + 1]["node"]) != bool(r["node"])):
            raise ValueError("missing completion for a kick")
        if r["node"]:
            if regular + 1 != len(drifts):
                raise ValueError("graph kick without its drift")
            regular += 1
            continue
        if not regular or regular != len(drifts) or regular in resumed:
            raise ValueError("unexpected direct kick in a fixed-system graph trace")
        # No kernel issues a launch on the host. A capacity request is
        # serviced only after the last graph in this batch has finished.
        events = [e for e in rows if last_graph <= e["start_ns"] < r["start_ns"]
                  and e["kind"] in {"copy", "memory"}]
        volumes = tuple(sum(e["bytes"] for e in events if e["name"] == label)
                        for label in ("allocate", "release", "HtoD", "DtoH"))
        if not (volumes[0] > volumes[1] > 0 and min(volumes[2:]) > 0):
            raise ValueError("missing storage growth before direct kick")
        resumed[regular] = (i, volumes)
    if regular != len(drifts):
        raise ValueError("incomplete drift and kick records")
    return devices, drifts, resumed


def reconcile(rows, diagnostic, warmup, steps, interval, rebuilds):
    device, raw, submitted = expansions(rows)
    other, serial, replayed = expansions(diagnostic)
    if device != other or len(serial) != warmup + steps:
        raise ValueError("the stepwise trace has a different GPU or step count")
    setting = str(interval)
    full = setting.startswith("full:")
    period = int(setting.removeprefix("full:"))
    if full and period == 0:
        raise ValueError("the full sample period must be positive")
    pairs = plan(steps, warmup, period, list(submitted), list(replayed))
    suppressed = set()
    growth = {}
    for (step, target), (n, (kick, sizes)) in zip(pairs, submitted.items(), strict=True):
        reference = replayed[step][1]
        if sizes[:3] != reference[:3] or step not in rebuilds:
            raise ValueError(f"storage growth at step {step} differs from the stepwise replay")
        # advance(1) asks for status. A run_samples boundary also
        # requests the prefix of Observation up to the virial, or the
        # complete record including all nine components. None of the
        # returned sample is published until the queue reaches target.
        requested = step > warmup and period and target % period == 0
        extra = (16 if full else 7) * 8 if requested else 0
        if sizes[3] != reference[3] + extra:
            raise ValueError(f"unexpected download length at step {step}")
        recovery = Recovery(step, target, kick, *sizes, reference[3])
        growth[step] = recovery
        # n is the one-based index of the last submitted drift. The
        # interrupted drift at n - masked ran. Later drifts returned early.
        suppressed.update(range(n - recovery.masked, n))
    kept = [d for i, d in enumerate(raw) if i not in suppressed]
    if len(kept) != warmup + steps:
        raise ValueError(f"{len(kept)} completed steps after removing masked launches")
    for step, event in growth.items():
        if bisect_left(kept, event.kick) != step:
            raise ValueError("resumed kick is outside the interrupted step")
    return kept, growth
