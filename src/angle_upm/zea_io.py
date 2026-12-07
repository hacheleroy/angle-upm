"""Load a local Open-H-RF / zea subset (written by scripts/fetch_open_h_rf.py) for the pipeline.

Returns the IQ (or RF) data in the pipeline layout (samples, elements, transmits,
frames) and an Acquisition carrying the zea transmit description, so that the
beamformer reproduces zea's time-of-flight model:
    tx(pixel) = min_e [t0_delays_e + |pixel - element_e| / c] - initial_time + t_peak
and, for IQ data, the phase rotation exp(+i 2 pi f_demod (tx + rx)).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from .beamform import Acquisition


def is_zea_subset(path) -> bool:
    path = Path(path).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        return False
    with h5py.File(path, "r") as f:
        return "raw_data" in f and "scan" in f


def load_zea_subset(path, max_frames: int | None = None, q_delay: str = "auto", f_number: float = 1.0,
                    upsample: int | None = None):
    """Return (data, acq, meta). data: complex64 (n_ax, n_el, n_tx, n_frames) for IQ, float32 for RF.

    q_delay: 'auto' (correct the quarter-period I/Q offset of Verasonics BS100BW/BS50BW
    data for ULMShare files, see the Open-H-RF ulmshare data card), 'on' or 'off'.
    """
    path = Path(path).expanduser()
    with h5py.File(path, "r") as f:
        raw = f["raw_data"]
        n_t = raw.shape[0] if max_frames is None else min(raw.shape[0], int(max_frames))
        scan = {k: f["scan"][k][()] for k in f["scan"]}
        probe = {k: f["probe"][k][()] for k in f["probe"]} if "probe" in f else {}
        attrs = dict(f.attrs)
        n_tx, n_ax, n_el, n_ch = raw.shape[1:]
        iq = n_ch == 2
        data = np.empty((n_ax, n_el, n_tx, n_t), dtype=np.complex64 if iq else np.float32)
        for a in range(0, n_t, 50):
            b = min(n_t, a + 50)
            r = raw[a:b].astype(np.float32)                      # (frames, tx, ax, el, ch)
            v = r[..., 0] + 1j * r[..., 1] if iq else r[..., 0]
            data[..., a:b] = np.transpose(v, (2, 3, 1, 0))
    custom = json.loads(attrs.get("custom", "{}"))
    source = str(attrs.get("source", path.name))
    c = float(scan.get("sound_speed", 1540.0))
    fc = float(scan["center_frequency"])
    fs = float(scan["sampling_frequency"])
    geom = np.asarray(probe["probe_geometry"], dtype=float)
    x_el = geom[:, 0]
    angles = np.degrees(np.asarray(scan["polar_angles"], dtype=float))
    if q_delay == "auto":
        q_on = iq and "ulmshare" in source
    else:
        q_on = q_delay == "on"
    up = upsample if upsample else (int(np.ceil(4 * fc / fs)) if iq else 1)
    acq = Acquisition(
        fc=fc, fs=fs, c0=c, pitch=float(np.median(np.diff(x_el))), n_elements=n_el, f_number=f_number,
        rx_start_s=0.0, angles_deg=angles, element_positions=x_el, iq=iq,
        demod_frequency=float(scan.get("demodulation_frequency", fc)),
        t0_delays=np.asarray(scan["t0_delays"], dtype=float),
        tx_apodizations=np.asarray(scan.get("tx_apodizations", np.ones((n_tx, n_el))), dtype=float),
        initial_times=np.asarray(scan.get("initial_times", np.zeros(n_tx)), dtype=float),
        t_peak=float(np.ravel(scan["t_peak"])[0]) if "t_peak" in scan else 1.0 / fc,   # zea default
        upsample=up, q_delay_s=(0.25 / fc) if q_on else 0.0)
    fr = custom.get("frame_rate_hz")
    it = acq.initial_times
    meta = {"source": source, "first_frame": int(attrs.get("first_frame", 0)), "frames": n_t,
            "depth_range_mm": [float(it.min() * c / 2 * 1e3), float((it.max() + n_ax / fs) * c / 2 * 1e3)],
            "frame_rate_hz": float(fr) if fr not in (None, "None", "") else None,
            "iq": iq, "q_delay_corrected": q_on, "upsample": up,
            "aperture_mm": float((x_el.max() - x_el.min()) * 1e3)}
    return data, acq, meta
