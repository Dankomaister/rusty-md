"""Recover completed steps from a single-device rmd-bench trace with list growth.

A queued CUDA graph may have submitted more timesteps than actually ran.
A direct kick after graph execution completes the interrupted step. Trace
RMD_REBUILD_STEPS on an identical, step-at-a-time replay to locate that
step. Keep unused launches in the timeline and charge them to the resize.
"""
from bisect import bisect_left
from dataclasses import dataclass

KICKS = ("kick", "nep_kick", "lennard_jones_kick", "morse_kick",
         "lennard_jones_sample_kick", "morse_sample_kick")
JOINED = ("finish_drift_nhc", "finish_drift_nve", "finish_drift_svr")
DRIFTS = ("drift", "drift_nhc", *JOINED)
FINISHES = ("finish", "finish_nve", "finish_nhc", "finish_scale_nhc", *JOINED)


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


# The current single-device run_samples batches aligned groups of
# period-one observations. Older releases read every record singly.
HISTORY = 16


def history_target(steps, warmup, previous, step):
    """Warmup, interrupted blocks and the final tail can leave a partial group."""
    start = ((step - 1) // HISTORY) * HISTORY
    if start < max(previous, warmup) or start + HISTORY > warmup + steps:
        return None
    return start + HISTORY


def plan(steps, warmup, interval, submitted, replayed, buffered=False):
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
        elif buffered:
            target = history_target(steps, warmup, previous, step) or step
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


def drift_indices(kernels):
    indices = []
    for i, current in enumerate(kernels):
        if current["name"] in JOINED:
            # The same node must have completed the previous kick inside
            # this graph launch, even for masked steps and script traces.
            if (not i or kernels[i - 1]["name"] not in KICKS or not current["node"]
                    or not kernels[i - 1]["node"] or not current["corr"]
                    or kernels[i - 1]["corr"] != current["corr"]):
                raise ValueError("combined drift without a kick in the same graph")
        if current["name"] in DRIFTS:
            indices.append(i)
    return indices


def expansions(rows):
    kernels = [r for r in rows if r["kind"] == "kernel"]
    devices = {r["device"] for r in kernels}
    if len(devices) != 1:
        raise ValueError("resize accounting requires a single-device graph trace")
    drifts = drift_indices(kernels)
    submitted = 0
    resumed = {}
    regular = 0
    last_graph = 0
    for i, r in enumerate(kernels):
        if i and r["start_ns"] <= kernels[i - 1]["start_ns"]:
            raise ValueError("ambiguous kernel order in a fixed-system graph trace")
        name = r["name"]
        if name in DRIFTS:
            if not r["node"] or regular != submitted:
                raise ValueError("expected one graph kick per submitted drift")
            submitted += 1
        if r["node"]:
            last_graph = r["end_ns"]
        if name not in KICKS:
            continue
        if (i + 1 == len(kernels)
                or kernels[i + 1]["name"] not in FINISHES
                or bool(kernels[i + 1]["node"]) != bool(r["node"])):
            raise ValueError("missing completion for a kick")
        if r["node"]:
            if regular + 1 != submitted:
                raise ValueError("graph kick without its drift")
            regular += 1
            continue
        if not regular or regular != submitted or regular in resumed:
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


def serial_steps(rows):
    if any(x["kind"] == "kernel" and x["name"] in JOINED for x in rows):
        raise ValueError("a diagnostic graph cannot combine consecutive steps")
    return expansions(rows)


def diagnostic_steps(rows, total, rebuilds):
    """A traced advance(1) attributes resumption to the current step."""
    _, drifts, resumed = serial_steps(rows)
    launches = sum(x["kind"] == "api" and x["name"] == "cuGraphLaunch" for x in rows)
    if len(drifts) != total or launches != total:
        raise ValueError("the diagnostic must launch exactly one graph per completed step")
    if not set(resumed) <= rebuilds:
        raise ValueError("a direct kick must resume a rebuild step")
    return drifts, {s: Recovery(s, s, kick, *sizes, sizes[3])
                    for s, (kick, sizes) in resumed.items()}


def reconcile(rows, diagnostic, warmup, steps, interval, rebuilds):
    device, raw, submitted = expansions(rows)
    other, serial, replayed = serial_steps(diagnostic)
    if device != other or len(serial) != warmup + steps:
        raise ValueError("the stepwise trace has a different GPU or step count")
    setting = str(interval)
    full = setting.startswith("full:")
    period = int(setting.removeprefix("full:"))
    if full and period == 0:
        raise ValueError("the full sample period must be positive")
    record = 128 if full else 56
    buffered = period == 1 and any(
        r["kind"] == "copy" and r["name"] == "DtoH" and r["bytes"] == 16 + HISTORY * record
        for r in rows)
    pairs = plan(steps, warmup, period, list(submitted), list(replayed), buffered)
    previous = 0
    suppressed = set()
    growth = {}
    for (step, target), (n, (kick, sizes)) in zip(pairs, submitted.items(), strict=True):
        reference = replayed[step][1]
        if sizes[:3] != reference[:3] or step not in rebuilds:
            raise ValueError(f"storage growth at step {step} differs from the stepwise replay")
        # advance(1) asks for status. A run_samples boundary also
        # requests the prefix of Observation up to the virial, or the
        # complete record including all nine components. An interrupted
        # block reads all slots but publishes only the successful prefix.
        requested = step > warmup and period and target % period == 0
        extra = record if requested else 0
        if buffered and history_target(steps, warmup, previous, step) is not None:
            extra = HISTORY * record
        previous = step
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
