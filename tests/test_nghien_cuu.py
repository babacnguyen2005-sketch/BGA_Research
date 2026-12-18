import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/nghien_cuu_cuoi"))
from xu_ly_ket_qua import lock, verify
from kiem_chung_bo_sung import clustered_bootstrap
import pandas as pd
import numpy as np


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        (self.folder/"folds").mkdir()
        (self.folder/"folds/example.txt").write_text("panel", encoding="utf-8")
        lock(self.folder)

    def tearDown(self):
        self.temp.cleanup()

    def change_key(self, key):
        path = self.folder/"checkpoint.json"
        cp = json.loads(path.read_text(encoding="utf-8"))
        cp["SHA256"] = {key: next(iter(cp["SHA256"].values()))}
        path.write_text(json.dumps(cp), encoding="utf-8")

    def test_portable(self):
        self.assertIn("folds/example.txt", verify(self.folder)["SHA256"])
        self.change_key("folds\\example.txt")
        verify(self.folder)

    def test_tampering(self):
        (self.folder/"folds/example.txt").write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            verify(self.folder)

    def test_escape(self):
        self.change_key("../example.txt")
        with self.assertRaises(ValueError):
            verify(self.folder)

    def test_bootstrap_many_classes(self):
        labels = [str(i) for i in range(26)]
        frame = pd.DataFrame({"truth": labels*2, "pred": labels*2, "family": [0]*26+[1]*26})
        result = clustered_bootstrap(frame,"family","truth",["pred"],labels,B=20)[0]
        np.testing.assert_allclose(result, 1)


if __name__ == "__main__":
    unittest.main()

