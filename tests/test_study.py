"""Exercise actual inputs plus synthetic audio. No network or raw release needed."""
from io import BytesIO
from pathlib import Path
import struct
import unittest

import numpy as np
import pandas as pd
from scipy.io import wavfile

from src.audio import AUDIO, acoustic, audit_folders, decode
from src.study import PROCESS, bootstrap_auc, designs, predictions, prepare, summarize

ROOT = Path(__file__).resolve().parents[1]


class AudioChecks(unittest.TestCase):
    def setUp(self):
        t = np.arange(48000) / 48000
        signal = (5000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
        self.pcm = np.column_stack([signal, signal])

    def test_known_header_error_preserves_all_samples(self):
        stream = BytesIO()
        wavfile.write(stream, 48000, self.pcm)
        blob = bytearray(stream.getvalue())
        for offset in (4, 40):
            n = struct.unpack_from("<I", blob, offset)[0]
            struct.pack_into("<I", blob, offset, n + 44)
        pcm, size, overrun = decode(bytes(blob))
        self.assertEqual((size, overrun), (44, 44))
        np.testing.assert_array_equal(self.pcm, pcm)
        with self.assertRaises(ValueError):
            decode(bytes(blob[:-1]))

    def test_amplitude_invariance_and_silence(self):
        a, _ = acoustic(self.pcm)
        b, _ = acoustic(self.pcm * 2)
        self.assertEqual(list(a), AUDIO)
        np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1e-6)
        with self.assertRaises(ValueError):
            acoustic(np.zeros_like(self.pcm))

    def test_leakage_guards(self):
        d = pd.DataFrame(dict(folder=["a", "b"], pcm_hash=["x", "y"], stem=[1, 1]))
        with self.assertRaisesRegex(ValueError, "stem"):
            audit_folders(d)
        with self.assertRaisesRegex(ValueError, "waveform"):
            audit_folders(d.assign(pcm_hash="x"))


class StudyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = pd.read_csv(ROOT / "inputs/folder_features.csv")

    def test_inventory_and_feature_boundary(self):
        self.assertEqual(self.g.groupby("label").clips.sum().to_dict(), {"COPD": 221, "Healthy": 632})
        self.assertTrue(self.g.group.is_unique)
        self.assertEqual(len(AUDIO), 26)
        self.assertFalse(set(PROCESS) & set(AUDIO))
        self.assertTrue(all(f.startswith("mfcc") for f in AUDIO))
        with self.assertRaises(ValueError):
            prepare(pd.concat([self.g, self.g.iloc[[0]]]))

    def test_split_coverage(self):
        g = prepare(self.g)
        seen = {"all": [], "restricted": [], "transfer": []}
        for design, _, tr, te in designs(g):
            self.assertFalse(set(tr) & set(te))
            seen[design].extend(te)
            if design == "transfer":
                self.assertTrue((g.loc[tr].batch == 2022).all())
                self.assertTrue((g.loc[te].batch == 2023).all())
            if design == "restricted":
                subset = g.loc[np.r_[tr, te]]
                self.assertTrue((subset.clips == 3).all())
                self.assertTrue((subset.batch == 2022).all())
                self.assertTrue((subset.header_bytes == 44).all())
        for name, n in zip(seen, (289, 225, 46)):
            self.assertEqual(len(set(seen[name])), n)
            self.assertEqual(len(seen[name]), n)

    def test_bootstrap_ties_and_pairing(self):
        y = np.array([0, 1, 0, 1])
        result = bootstrap_auc(y, {"ties": y * 0, "perfect": y, "same": y.copy()}, 10)
        np.testing.assert_allclose(result["ties"], .5)
        np.testing.assert_allclose(result["perfect"], 1)
        np.testing.assert_array_equal(result["perfect"], result["same"])

    def test_regression_against_published_scores(self):
        held = predictions(self.g)
        expected = pd.read_csv(ROOT / "results/predictions.csv", dtype={"constant": float})
        pd.testing.assert_frame_equal(held, expected, rtol=1e-5, atol=1e-6)
        table, _, _ = summarize(held)
        auc = table.loc[table.model == "audio", "auc"]
        np.testing.assert_allclose(auc, [.613926358, .595610243, .477855478], atol=1e-5)
        self.assertTrue((table.tn + table.fp + table.fn + table.tp == table.n).all())


if __name__ == "__main__":
    unittest.main()
