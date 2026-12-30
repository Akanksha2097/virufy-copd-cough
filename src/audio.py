"""Verify CC v1, describe every recording and produce one vector per folder."""
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
from pathlib import Path
import re
import struct
import warnings

import numpy as np
import pandas as pd
from scipy.fft import dct, rfft
from scipy.io import wavfile
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

# Hash relative UTF-8 paths and file digests in lexicographic path order.
MANIFEST = "3f110f2add41539650c854dd9e209309458e790a4e24c6aa9cb6cfe937288e7c"
FS, WIN, HOP, NFFT, BANDS = 16000, 400, 160, 512, 40
AUDIO = [f"mfcc{i:02}_{stat}" for stat in ("mean", "sd") for i in range(1, 14)]


@lru_cache(maxsize=1)
def filterbank():
    """Triangular filters with equally spaced mel centers, 50 Hz to 7.6 kHz."""
    mel = 2595 * np.log10(1 + np.array([50, 7600]) / 700)
    edges = 700 * (10 ** (np.linspace(*mel, BANDS + 2) / 2595) - 1)
    hz = np.fft.rfftfreq(NFFT, 1 / FS)[:, None]
    up = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
    return np.maximum(0, np.minimum(up, down))


def acoustic(pcm):
    """Energy gate is relative to each clip. No training-set statistics are used."""
    x = pcm.astype(np.float64).mean(axis=1) / 32768
    x = resample_poly(x - x.mean(), up=1, down=3)
    if len(x) < WIN or np.max(np.abs(x)) == 0:
        raise ValueError("Short or silent audio")
    x /= np.max(np.abs(x))
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]
    power = np.mean(frames ** 2, axis=1)
    active = power >= power.max() * 10 ** (-25 / 10)
    spectrum = np.abs(rfft(frames[active] * np.hanning(WIN), n=NFFT, axis=1)) ** 2
    logmel = np.log(np.maximum(spectrum @ filterbank(), 1e-12))
    # Omit c0, the coefficient most directly tied to overall log energy.
    cepstra = dct(logmel, type=2, axis=1, norm="ortho")[:, 1:14]
    vector = np.r_[cepstra.mean(axis=0), cepstra.std(axis=0)]
    if not np.isfinite(vector).all():
        raise ValueError("Nonfinite audio feature")
    return dict(zip(AUDIO, vector, strict=True)), float(active.mean())


def decode(blob):
    """Accept only the observed 44-byte overstatement or a consistent WAV.

    Retain complete frames actually present. Do not invent a missing tail.
    """
    start = blob.index(b"data", 12, 80) + 8
    offsets = (struct.unpack_from("<I", blob, 4)[0] + 8 - len(blob),
               struct.unpack_from("<I", blob, start - 4)[0] + start - len(blob))
    if offsets not in {(0, 0), (44, 44)} or (len(blob) - start) % 4:
        raise ValueError(f"Unexpected header or partial stereo frame: {offsets}")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        rate, pcm = wavfile.read(io.BytesIO(blob))
    for item in seen:
        if offsets != (44, 44) or "Reached EOF prematurely" not in str(item.message):
            raise ValueError(str(item.message))
    if (rate != 48000 or pcm.dtype != np.int16 or pcm.ndim != 2 or
            pcm.shape[1] != 2 or pcm.nbytes != len(blob) - start):
        raise ValueError("Unexpected audio format or unread samples")
    return pcm, start, offsets[0]


def audit_folders(d):
    """Fail closed if an exact duplicate or source stem could cross folds."""
    if d.pcm_hash.duplicated().any():
        raise ValueError("Duplicate waveform. Resolve before splitting.")
    if d.groupby("stem").folder.nunique().max() > 1:
        raise ValueError("Recording stem shared by multiple folders")
    invariants = ["label", "batch", "same_channels", "header_bytes", "overrun"]
    if (d.groupby("folder")[invariants].nunique() != 1).any().any():
        raise ValueError("Conflicting labels or recording conditions within a folder")


def collapse(d):
    audit_folders(d)
    grouped = d.groupby("folder", sort=True)
    g = grouped[AUDIO].median()
    g.insert(0, "clips", grouped.size())
    g = grouped[["label", "batch", "same_channels", "header_bytes"]].first().join(g)
    # The random ordering is deterministic. No raw names or dates are published.
    g = g.sample(frac=1, random_state=73).reset_index(drop=True)
    g.insert(0, "group", [f"G{i:03d}" for i in range(1, len(g) + 1)])
    return g


def extract(root: Path):
    paths = sorted(root.rglob("*.wav"), key=lambda p: p.relative_to(root).as_posix())
    if len(paths) != 853:
        raise ValueError(f"Expected 853 CC v1 files at {root}, found {len(paths)}")
    manifest, rows = hashlib.sha256(), []
    with threadpool_limits(limits=1):
        for path in paths:
            rel = path.relative_to(root)
            label, folder, name = rel.parts
            if label not in {"COPD", "Healthy"}:
                raise ValueError("Read the label from the class directory only")
            # A coarse batch proxy, never a verified recording date or patient ID.
            stem = re.match(r"^\d{13}", name).group()
            batch = datetime.fromtimestamp(int(stem) / 1000, tz=timezone.utc).year
            blob = path.read_bytes()
            manifest.update(rel.as_posix().encode("utf8") + b"\0")
            manifest.update(hashlib.sha256(blob).digest())
            pcm, header, overrun = decode(blob)
            features, active = acoustic(pcm)
            rows.append(dict(
                label=label, folder=folder, stem=stem, batch=batch,
                pcm_hash=hashlib.sha256(pcm.tobytes()).hexdigest(),
                same_channels=int(np.array_equal(pcm[:, 0], pcm[:, 1])),
                header_bytes=header, overrun=overrun, seconds=len(pcm) / 48000,
                at_rail=int((pcm == -32768).any() or (pcm == 32767).any()),
                active=active, **features))
    if manifest.hexdigest() != MANIFEST:
        raise ValueError("These paths or audio bytes differ from the verified v1 extraction")
    d = pd.DataFrame(rows)
    g = collapse(d)
    if g.label.value_counts().to_dict() != {"Healthy": 211, "COPD": 78}:
        raise ValueError("Unexpected folder inventory")
    return d, g


def summarize(d):
    """Only class-level descriptive information leaves the raw audio step."""
    return (d.groupby("label").agg(
        recordings=("pcm_hash", "size"), unique_pcm=("pcm_hash", "nunique"),
        unique_stems=("stem", "nunique"), folders=("folder", "nunique"),
        minutes=("seconds", lambda x: x.sum() / 60),
        min_s=("seconds", "min"), q25_s=("seconds", lambda x: x.quantile(.25)),
        median_s=("seconds", "median"), q75_s=("seconds", lambda x: x.quantile(.75)),
        max_s=("seconds", "max"), header_overstates=("overrun", lambda x: (x == 44).sum()),
        same_channels=("same_channels", "sum"), any_full_scale_sample=("at_rail", "sum"),
        median_active_fraction=("active", "median")).reset_index())
