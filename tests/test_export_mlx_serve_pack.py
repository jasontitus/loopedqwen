"""Regression tests for `scripts/export_mlx_serve_pack.py` (stdlib only, no model download).

Re-exporting over a pack made by an older exporter must not write through the
symlinks that export left behind. Older packs linked `generation_config.json`
to the base model, and `Path.write_text` follows the link, so the new
temperature=0.6 config overwrote the base model's own file.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "scripts" / "export_mlx_serve_pack.py"

BASE_GEN = {"do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95}


def _write_safetensors(path: Path, name: str) -> None:
    header = json.dumps({name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)


def _make_base(root: Path) -> Path:
    base = root / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "temperature": 1.0}))
    (base / "generation_config.json").write_text(json.dumps(BASE_GEN))
    _write_safetensors(base / "model-00001-of-00001.safetensors", "lm_head.weight")
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}})
    )
    (base / "tokenizer.json").write_text("{}")
    return base


def _export(base: Path, ckpt: Path, out: Path) -> None:
    subprocess.run(
        [sys.executable, str(EXPORTER), "--base-model", str(base), "--checkpoint", str(ckpt),
         "--no-mtp", "--out", str(out)],
        check=True, capture_output=True, text=True,
    )


class ExportOverOldPackTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.base = _make_base(root)
        self.ckpt = root / "ckpt.safetensors"
        _write_safetensors(self.ckpt, "core_steps.0.mixer.gamma")
        self.out = root / "pack"
        self.out.mkdir()
        # What an older export left behind: pack files linked straight to the base model.
        for name in ("generation_config.json", "config.json", "model.safetensors.index.json"):
            (self.out / name).symlink_to(self.base / name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_base_files_untouched(self) -> None:
        before = {p.name: p.read_bytes() for p in self.base.iterdir()}
        _export(self.base, self.ckpt, self.out)
        after = {p.name: p.read_bytes() for p in self.base.iterdir()}
        self.assertEqual(before, after)

    def test_pack_files_are_real_and_tuned(self) -> None:
        _export(self.base, self.ckpt, self.out)
        for name in ("generation_config.json", "config.json", "model.safetensors.index.json"):
            self.assertFalse((self.out / name).is_symlink(), name)
        gen = json.loads((self.out / "generation_config.json").read_text())
        self.assertEqual(gen["temperature"], 0.6)
        cfg = json.loads((self.out / "config.json").read_text())
        self.assertIn("looped_qwen", cfg)
        self.assertNotIn("looped_qwen", json.loads((self.base / "config.json").read_text()))


if __name__ == "__main__":
    unittest.main()
