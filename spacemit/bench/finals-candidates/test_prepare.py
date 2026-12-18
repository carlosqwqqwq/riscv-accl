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
        self.assertEqual(len(index['patches']), 8)
        for name, entry in index['patches'].items():
            patch_path = PATCH_DIR / entry['patch_file']
            manifest_path = PATCH_DIR / f'{name}.manifest.json'
            self.assertTrue(patch_path.is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(mod.sha256_bytes(patch_path.read_bytes()), entry['patch_sha256'])
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(manifest['patch_sha256'], entry['patch_sha256'])
            self.assertGreater(len(manifest['files']), 0)

    def test_merged_patch_bakes_defaults(self):
        mod = load_prepare()
        index = json.loads((PATCH_DIR / 'index.json').read_text(encoding='utf-8'))
        merged = index['patches']['merged-finals-r1']
        self.assertIn('ggml/include/spine-k1-defaults.h', merged['files'])
        self.assertIn('ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp', merged['files'])
        combined = index['patches']['combined-finals-r1']
        changed = set(merged['files']) - set(combined['files'])
        self.assertEqual(changed, {'ggml/include/spine-k1-defaults.h'})
        patch_text = (PATCH_DIR / merged['patch_file']).read_text(encoding='utf-8')
        for line in (
            '+#define SPINE_K1_DEFAULT_THREADS 8',
            '+#define SPINE_K1_DEFAULT_FUSE_V2 1',
            '+#define SPINE_K1_DEFAULT_SYNC_ELIDE 1',
            '+#define SPINE_K1_DEFAULT_FA_GQA_V2 1',
            '+#define SPINE_K1_DEFAULT_NATIVE_POOL 1',
            '+#define SPINE_K1_DEFAULT_NATIVE_TCM 1',
            '+#define SPINE_K1_DEFAULT_GEMM_ROUTE 1',
            '+#define SPINE_K1_DEFAULT_TCM_FAST_BARRIER 1',
            '+#define SPINE_K1_DEFAULT_TCM_TILE_MULT 2',
            '+    if (strcmp(name, "SPINE_K1_FUSE_V2") == 0) return SPINE_K1_DEFAULT_FUSE_V2;',
            '+    if (std::strcmp(name, "SPINE_K1_NATIVE_POOL") == 0) return SPINE_K1_DEFAULT_NATIVE_POOL;',
            '+    if (std::strcmp(name, "SPINE_K1_NATIVE_TCM") == 0) return SPINE_K1_DEFAULT_NATIVE_TCM;',
            '+            return native_on ? SPINE_K1_DEFAULT_GEMM_ROUTE : 3;',
            '+                return SPINE_K1_DEFAULT_TCM_TILE_MULT;',
            '+                return SPINE_K1_DEFAULT_TCM_FAST_BARRIER != 0;',
        ):
            self.assertIn(line, patch_text)
        self.assertNotIn('+#define SPINE_K1_DEFAULT_THREADS 4', patch_text)

    def test_merged_gate_rejects_bad_metrics_and_header(self):
        import sys
        sys.path.insert(0, str(HERE))
        try:
            import verify_local
        finally:
            sys.path.pop(0)
        good = {
            'p5_tcm_null_ok': True,
            'p6_pair_barrier_ok': True,
            'p6_tiling_ok': True,
            'merged_defaults_ok': True,
            'merged_defaults_base_syncs': 1,
            'merged_defaults_syncs': 0,
            'merged_defaults_elide_base_syncs': 1,
            'merged_defaults_elide_syncs': 0,
            'merged_defaults_native_reqs': 0,
            'merged_defaults_mask': 15,
            'merged_defaults_max_abs_diff': 2.38418579e-07,
        }
        verify_local.validate_merged_metrics(good)
        for key, value in (
            ('p5_tcm_null_ok', False),
            ('p6_pair_barrier_ok', False),
            ('p6_tiling_ok', False),
            ('merged_defaults_ok', False),
            ('merged_defaults_syncs', 1),
            ('merged_defaults_elide_syncs', 1),
            ('merged_defaults_native_reqs', 1),
            ('merged_defaults_mask', 7),
            ('merged_defaults_max_abs_diff', verify_local.MERGED_DEFAULTS_MAX_ABS_DIFF),
        ):
            bad = dict(good)
            bad[key] = value
            with self.assertRaises(RuntimeError):
                verify_local.validate_merged_metrics(bad)
        header = '\n'.join(verify_local.MERGED_DEFAULT_DEFINES)
        verify_local.validate_defaults_header(header)
        for missing in verify_local.MERGED_DEFAULT_DEFINES:
            broken = '\n'.join(item for item in verify_local.MERGED_DEFAULT_DEFINES if item != missing)
            with self.assertRaises(RuntimeError):
                verify_local.validate_defaults_header(broken)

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
