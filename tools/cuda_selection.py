"""Verify the complete selected set in frame replays and benchmark rows."""


def ordinals(devices):
    ids = sorted(map(int, devices.split(",")))
    if not ids or ids[0] < 0 or ids[-1] >= 64 or len(set(ids)) != len(ids):
        raise ValueError(f"expected distinct visible device ordinals in 0..64, got {devices!r}")
    return ids


def label(devices):
    return f"Cuda({ordinals(devices)})"


def fields(line):
    """Preserve spaces within the Rust debug representation of a GPU list."""
    name, marker, rest = line.rpartition(" Cuda(")
    if marker:
        selection, _, results = rest.partition(") ")
        return [name, "Cuda(" + selection + ")", *results.split()]
    return line.split()


def require(row, devices):
    ids = ordinals(devices)
    if row["backend"] != label(devices) or int(row["active"]) != len(ids):
        raise ValueError(f"expected every device in {ids}, got {row}")


def argument(selection):
    """Recover the driver argument from a benchmark CSV backend column."""
    if selection.startswith("Cuda([") and selection.endswith("])"):
        devices = selection[6:-2].replace(" ", "")
        if label(devices) != selection:
            raise ValueError(f"unrecognized device list {selection!r}")
        return "cuda:" + devices
    if selection not in {"Portable", "Avx512"}:
        raise ValueError(f"unrecognized backend {selection!r}")
    return selection.lower()


def requested(parser, devices, backends):
    if devices is not None and "cuda" not in backends:
        parser.error("--devices requires --backend cuda")
    if "cuda" in backends:
        try:
            return "cuda:" + ",".join(map(str, ordinals("0" if devices is None else devices)))
        except ValueError as exc:
            parser.error(str(exc))
    return None
