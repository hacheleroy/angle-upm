#!/usr/bin/env python3
"""Inspect or partially download Open-H-RF (zea HDF5) files from the Hugging Face Hub.

The files are 100-600 GB each, but they are chunked one frame per chunk, so
a few hundred frames can be read over HTTP without downloading the rest.

  # metadata only (angles in firing order, steering from t0_delays, depth range, ...)
  python scripts/fetch_open_h_rf.py info ulmshare/data/mouse_43_acquisition_1_zea.hdf5

  # copy frames [start, start + frames) and all scan/probe parameters to a local file
  python scripts/fetch_open_h_rf.py fetch ulmshare/data/mouse_43_acquisition_1_zea.hdf5 \\
      --start 60000 --frames 800 --out ~/data/open-h-rf/mouse_43_s60000_n800.h5

Needs: pip install huggingface_hub hdf5plugin   (hdf5plugin decodes the blosc chunks)
Dataset: nvidia/Open-H-RF (CC BY 4.0). Use --local to read a local file instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

REPO = "datasets/nvidia/Open-H-RF"


def open_source(path: str, local: bool, block_mb: int):
    if local:
        return open(Path(path).expanduser(), "rb")
    import hdf5plugin  # noqa: F401  (registers the blosc filter)  # pyflakes: ignore
    from huggingface_hub import HfFileSystem
    return HfFileSystem().open(f"{REPO}/{path}", "rb", block_size=block_mb * 2**20, cache_type="readahead")


def track(f):
    return f["tracks"]["track_0"] if "tracks" in f else f


def read_scalar(x):
    v = x[()]
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray) and v.dtype.kind in "SO":
        return [s.decode(errors="replace") if isinstance(s, bytes) else str(s) for s in v.ravel()]
    return v


def read_group(g):
    out = {}
    for k, v in g.items():
        if isinstance(v, h5py.Dataset):
            out[k] = read_scalar(v)
    return out


def steering_from_t0(t0, apod, x_el, c):
    """Effective steering angle (deg) of each transmit from a linear fit of its element fire times."""
    ang = []
    for k in range(t0.shape[0]):
        on = apod[k] > 0 if apod is not None else np.ones(t0.shape[1], bool)
        a, _ = np.polyfit(x_el[on], t0[k, on], 1)
        ang.append(np.degrees(np.arcsin(np.clip(a * c, -1, 1))))
    return np.array(ang)


def describe(f, path):
    g = track(f)
    scan = read_group(g["scan"])
    probe = read_group(f["probe"]) if "probe" in f else {}
    custom = read_group(f["custom"]) if "custom" in f else {}
    raw = g["data"]["raw_data"]
    c = float(scan.get("sound_speed", 1540.0))
    fs = float(scan["sampling_frequency"])
    geom = np.asarray(probe.get("probe_geometry"))
    x_el = geom[:, 0]
    pol = np.degrees(np.asarray(scan["polar_angles"], float))
    eff = steering_from_t0(np.asarray(scan["t0_delays"], float), np.asarray(scan.get("tx_apodizations")), x_el, c)
    it = np.asarray(scan["initial_times"], float)
    n_ax = raw.shape[2]
    z0, z1 = it.min() * c / 2, (it.max() + n_ax / fs) * c / 2
    info = {
        "path": path, "raw_shape": list(raw.shape), "raw_dtype": str(raw.dtype), "chunks": list(raw.chunks or []),
        "compression": str(raw.compression), "probe": probe.get("name"), "n_el": int(geom.shape[0]),
        "pitch_mm": float(np.median(np.diff(x_el)) * 1e3), "aperture_mm": float((x_el[-1] - x_el[0]) * 1e3),
        "center_frequency_MHz": float(scan["center_frequency"]) / 1e6,
        "demodulation_frequency_MHz": float(scan.get("demodulation_frequency", np.nan)) / 1e6,
        "sampling_frequency_MHz": fs / 1e6, "sound_speed": c,
        "polar_angles_deg_firing_order": np.round(pol, 3).tolist(),
        "steering_from_t0_deg_firing_order": np.round(eff, 3).tolist(),
        "initial_times_us": np.round(it * 1e6, 3).tolist(),
        "depth_range_mm": [round(float(z0) * 1e3, 2), round(float(z1) * 1e3, 2)],
        "frame_rate_hz": custom.get("frame_rate_hz"),
        "custom": {k: v for k, v in custom.items() if not isinstance(v, np.ndarray)},
    }
    return info, scan, probe, custom


def cmd_info(args):
    for path in args.paths:
        t = time.perf_counter()
        with open_source(path, args.local, args.block_mb) as fo, h5py.File(fo, "r") as f:
            info, *_ = describe(f, path)
        for k, v in info.items():
            print(f"  {k}: {v}")
        print(f"({time.perf_counter() - t:.1f} s)\n", flush=True)


def cmd_fetch(args):
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with open_source(args.path, args.local, args.block_mb) as fo, h5py.File(fo, "r") as f:
        info, scan, probe, custom = describe(f, args.path)
        raw = track(f)["data"]["raw_data"]
        selected = np.arange(raw.shape[1])
        if args.angles:
            requested = np.asarray([float(v) for v in args.angles.split(',')])
            actual = np.degrees(np.asarray(scan['polar_angles'], dtype=float))
            selected = np.flatnonzero(np.any(np.isclose(np.abs(actual[:, None]), requested[None, :], atol=.03), axis=1))
            if len(selected) == 0 or not np.allclose(np.sort(actual[selected]), -np.sort(actual[selected])[::-1], atol=.03):
                raise ValueError('Requested transmits must include symmetric steering pairs.')
            for key in ('polar_angles', 't0_delays', 'tx_apodizations', 'initial_times', 'focus_distances', 'transmit_origins'):
                if key in scan and isinstance(scan[key], np.ndarray) and scan[key].ndim and scan[key].shape[0] == raw.shape[1]:
                    scan[key] = scan[key][selected]
        n_tot = raw.shape[0]
        a = max(0, min(args.start, n_tot - 1))
        b = min(n_tot, a + args.frames)
        print(f"{args.path}: frames {a}..{b - 1} of {n_tot}, frame shape {raw.shape[1:]}", flush=True)
        output_shape = (b - a, len(selected)) + raw.shape[2:]
        resumed = args.resume and out.exists()
        with h5py.File(out, "a" if resumed else "w") as g:
            if resumed:
                d = g['raw_data']
                if (d.shape != output_shape or int(g.attrs['first_frame']) != a
                        or g.attrs.get('source') != f'{REPO}/{args.path}'
                        or json.loads(g.attrs['source_transmit_indices']) != selected.tolist()):
                    raise ValueError('Existing download has different frames or transmits.')
                completed = int(g.attrs.get('frames_downloaded', 0))
            else:
                d = g.create_dataset("raw_data", shape=output_shape, dtype=raw.dtype,
                                     chunks=(1,) + output_shape[1:], compression="lzf")
                completed = 0
                g.attrs['first_frame'] = a
                g.attrs['source'] = f'{REPO}/{args.path}'
                g.attrs['source_transmit_indices'] = json.dumps(selected.tolist())
            step = max(1, args.batch)
            for i in range(a + completed, b, step):
                j = min(b, i + step)
                d[i - a:j - a] = raw[i:j, selected.tolist(), ...]
                done = j - a
                g.attrs['frames_downloaded'] = done
                g.flush()
                rate = done / max(time.perf_counter() - t, 1e-9)
                print(f"  {done}/{b - a} frames ({rate:.1f} frames/s)", flush=True)
            for name, grp in (("scan", scan), ("probe", probe)):
                if name in g:
                    continue
                gg = g.create_group(name)
                for k, v in grp.items():
                    try:
                        gg.create_dataset(k, data=v)
                    except TypeError:
                        gg.attrs[k] = json.dumps(v, default=str)
            g.attrs["source"] = f"{REPO}/{args.path}"
            g.attrs["first_frame"] = a
            g.attrs["info"] = json.dumps(info, default=str)
            g.attrs["custom"] = json.dumps(custom, default=str)
            g.attrs['download_complete'] = True
    print(f"Wrote {out} ({out.stat().st_size / 2**20:.0f} MB) in {time.perf_counter() - t:.0f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--local", action="store_true", help="paths are local files, not Hub paths")
    p.add_argument("--block-mb", type=int, default=32, help="HTTP read-ahead block size")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("info", help="print acquisition metadata")
    pi.add_argument("paths", nargs="+")
    pf = sub.add_parser("fetch", help="copy a range of frames and the parameters to a local HDF5 file")
    pf.add_argument("path")
    pf.add_argument("--start", type=int, default=0)
    pf.add_argument("--frames", type=int, default=800)
    pf.add_argument("--batch", type=int, default=50, help="frames read per request batch")
    pf.add_argument("--out", required=True)
    pf.add_argument("--angles", help="Keep selected |steering angles| in degrees, e.g. '0,11'.")
    pf.add_argument("--resume", action="store_true", help="Resume a matching partial frame download.")
    args = p.parse_args()
    {"info": cmd_info, "fetch": cmd_fetch}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
