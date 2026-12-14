#!/usr/bin/env python3
"""决赛候选补丁生成器与本地校验器的单元测试。"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PATCH_DIR = REPO / 'spacemit/experiments/finals-candidate-patches'


def load_prepare():
    spec = importlib.util.spec_from_file_location('finals_prepare', HERE / 'prepare.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FinalsPrepareTest(unittest.TestCase):
    def test_index_and_manifests_match_patch_files(self):
        mod = load_prepare()
        index_path = PATCH_DIR / 'index.json'
        self.assertTrue(index_path.is_file())
        index = json.loads(index_path.read_text(encoding='utf-8'))
        self.assertEqual(index['base_source_commit'], 'k1-final-20261128-r1')
        self.assertEqual(len(index['patches']), 6)
        for name, entry in index['patches'].items():
            patch_path = PATCH_DIR / entry['patch_file']
            manifest_path = PATCH_DIR / f'{name}.manifest.json'
            self.assertTrue(patch_path.is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(mod.sha256_bytes(patch_path.read_bytes()), entry['patch_sha256'])
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(manifest['patch_sha256'], entry['patch_sha256'])
            self.assertGreater(len(manifest['files']), 0)

    def test_tampered_base_file_is_rejected(self):
        mod = load_prepare()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in mod.BASE_FILES:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('tampered\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                mod.load_and_verify_base(root)

    def test_replace_once_rejects_missing_or_duplicate_target(self):
        mod = load_prepare()
        with self.assertRaises(ValueError):
            mod.replace_once('abc', 'xyz', '123', 'missing')
        with self.assertRaises(ValueError):
            mod.replace_once('aa', 'a', 'b', 'dup')

    def test_roundtrip_generation_against_clean_source(self):
        mod = load_prepare()
        if not mod.DEFAULT_SOURCE.is_dir():
            self.skipTest('final-release/runtime/source 不在当前检出目录')
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'patches'
            result = mod.generate(mod.DEFAULT_SOURCE, out_dir)
            committed = json.loads((PATCH_DIR / 'index.json').read_text(encoding='utf-8'))
            self.assertEqual(result['patches'].keys(), committed['patches'].keys())
            for name, entry in result['patches'].items():
                self.assertEqual(entry['patch_sha256'], committed['patches'][name]['patch_sha256'])


if __name__ == '__main__':
    unittest.main()
