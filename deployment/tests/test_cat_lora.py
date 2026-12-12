"""Unit tests for CAT-LoRA serving overlay and TP2 cat-dump CLI wiring."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from configuration import cat_dump_args, launch_args
from runtime import Pair

CONFIG = {
    'schema': 1,
    'name': 'dsv41-test',
    'head': {
        'data_root': '/srv/dsv41/head',
        'rails': [
            {'hca': 'rocep1s0f0', 'interface': 'enp1s0f0np0', 'address': '192.168.100.10'},
            {'hca': 'roceP2p1s0f0', 'interface': 'enP2p1s0f0np0', 'address': '192.168.101.10'},
        ],
    },
    'worker': {
        'data_root': '/srv/dsv41/worker',
        'rails': [
            {'hca': 'rocep1s0f0', 'interface': 'enp1s0f0np0', 'address': '192.168.100.11'},
            {'hca': 'roceP2p1s0f0', 'interface': 'enP2p1s0f0np0', 'address': '192.168.101.11'},
        ],
        'ssh': 'user@192.168.101.11',
    },
    'api': {'bind': '127.0.0.1', 'port': 8000, 'allow_unauthenticated_lan': False},
    'master_port': 29591,
    'allow_temporary_drm': True,
}
DEP_ID = '11111111-2222-3333-4444-555555555555'
RAILS_HEAD = [dict(r, gid_index=3) for r in CONFIG['head']['rails']]
RAILS_WORKER = [dict(r, gid_index=3) for r in CONFIG['worker']['rails']]


class CatLoraOverlayTests(unittest.TestCase):
    def test_launch_args_default_omits_lora_overlay(self):
        for host, rails in (('head', RAILS_HEAD), ('worker', RAILS_WORKER)):
            args = launch_args(CONFIG, host, DEP_ID, 'img:test', rails, weight_variant='keys')
            self.assertNotIn('TF_DS_LORA_OVERLAY=/lora-overlay/adapter.safetensors', args)
            self.assertFalse(any('/lora-overlay/' in a for a in args))

    def test_launch_args_with_lora_overlay_mounts_readonly_on_both_ranks(self):
        for host, rails in (('head', RAILS_HEAD), ('worker', RAILS_WORKER)):
            staged = f'/srv/dsv41/{host}/state/cat-lora/adapter.safetensors'
            args = launch_args(CONFIG, host, DEP_ID, 'img:test', rails,
                               weight_variant='keys', lora_overlay=staged)
            self.assertIn('TF_DS_LORA_OVERLAY=/lora-overlay/adapter.safetensors', args)
            self.assertIn('TF_DS_WEIGHT_OVERLAY=/weight-overlay', args)
            self.assertIn(f'{staged}:/lora-overlay/adapter.safetensors:ro', args)

    def test_launch_args_rejects_unsafe_lora_paths(self):
        for bad in ('relative/adapter.safetensors', '/tmp/../etc/passwd', '/tmp/a:b.safetensors'):
            with self.assertRaises(ValueError):
                launch_args(CONFIG, 'head', DEP_ID, 'img:test', RAILS_HEAD, lora_overlay=bad)

    def test_cat_dump_args_renders_matching_tp2_ranks(self):
        r0 = cat_dump_args(
            CONFIG, 'head', DEP_ID, 'img:test', RAILS_HEAD,
            cut_layer=24, manifest_path='/srv/dsv41/head/state/cat-dump/manifest.jsonl',
            out_dir='/srv/cat_out', pool=4096, weight_variant='keys',
            lora_overlay='/srv/dsv41/head/state/cat-dump/adapter.safetensors',
        )
        r1 = cat_dump_args(
            CONFIG, 'worker', DEP_ID, 'img:test', RAILS_WORKER,
            cut_layer=24, manifest_path='/srv/dsv41/worker/state/cat-dump/manifest.jsonl',
            out_dir=None, pool=4096, weight_variant='keys',
            lora_overlay='/srv/dsv41/worker/state/cat-dump/adapter.safetensors',
        )
        self.assertIn('/opt/tensorfold/bin/tf-dsv41-cat-dump', r0)
        self.assertIn('/opt/tensorfold/bin/tf-dsv41-cat-dump', r1)
        self.assertIn('TF_DS_WEIGHT_OVERLAY=/weight-overlay', r0)
        self.assertIn('TF_DS_LORA_OVERLAY=/lora-overlay/adapter.safetensors', r1)
        self.assertIn('--out-dir', r0)
        self.assertNotIn('--out-dir', r1)
        self.assertIn('--rdma', r0)
        self.assertIn('--rdma', r1)

    def test_cat_dump_args_rejects_invalid_cut_layer(self):
        with self.assertRaises(ValueError):
            cat_dump_args(CONFIG, 'head', DEP_ID, 'img:test', RAILS_HEAD,
                          cut_layer=20, manifest_path='/srv/m.jsonl', out_dir='/srv/out')

    def test_cat_dump_validates_pool_before_side_effects(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = json.loads(json.dumps(CONFIG))
            cfg['head']['data_root'] = td
            state = Path(td) / 'state'
            state.mkdir()
            (state / 'build.json').write_text(json.dumps({'id': 'sha256:img', 'revision': 'rev1'}))
            pair = Pair.__new__(Pair)
            pair.config = cfg
            pair.state = state
            pair.ownership = mock.MagicMock(return_value=DEP_ID)
            pair.containers = mock.MagicMock(return_value=[])
            pair._verify_native_caches = mock.MagicMock()
            pair._stage_file = mock.MagicMock()
            pair.docker = mock.MagicMock()
            pair.run = mock.MagicMock()
            with mock.patch('runtime.source_revision', return_value='rev1'):
                with self.assertRaises(ValueError):
                    pair.cat_dump('/tmp/m.jsonl', str(Path(td) / 'out'), cut_layer=24, pool=0, weight_variant='stock')
            pair._verify_native_caches.assert_not_called()
            pair._stage_file.assert_not_called()
            pair.docker.assert_not_called()
            pair.run.assert_not_called()

    def test_stage_file_rejects_destination_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'head'
            state = root / 'state' / 'cat-lora'
            state.mkdir(parents=True)
            victim = Path(td) / 'victim.txt'
            victim.write_text('untouched')
            (state / 'adapter.safetensors').symlink_to(victim)
            src = Path(td) / 'new_adapter.safetensors'
            src.write_bytes(b'payload')

            cfg = json.loads(json.dumps(CONFIG))
            cfg['head']['data_root'] = str(root)
            pair = Pair.__new__(Pair)
            pair.config = cfg
            with self.assertRaises(subprocess.CalledProcessError):
                pair._stage_file(str(src), 'cat-lora/adapter.safetensors')
            self.assertEqual(victim.read_text(), 'untouched')

    def test_switch_preserves_lora_overlay_on_switch_and_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / 'state'
            state.mkdir()
            (state / 'build.json').write_text(json.dumps({'id': 'sha256:img', 'revision': 'rev1'}))
            (state / 'launch.json').write_text(json.dumps({
                'variant': 'keys',
                'drop_reasoning_history': True,
                'profile': {'environment': {'TF_DS_ROUND_ROWS': '48'}},
                'containers': {'head': 'cid-h', 'worker': 'cid-w'},
                'lora_overlay': '/srv/adapters/penance.safetensors',
            }))
            pair = Pair.__new__(Pair)
            pair.config = CONFIG
            pair.state = state
            pair.containers = mock.MagicMock(side_effect=lambda h: [{
                'Id': 'cid-h' if h == 'head' else 'cid-w',
                'Image': 'sha256:img',
                'State': {'Running': True},
            }])
            pair.get = mock.MagicMock(return_value={
                'status': 'ok',
                'ready': True,
                'active_requests': 0,
                'native': {'round_rows': 48, 'weight_overlay_entries': 78},
            })
            pair.stop = mock.MagicMock()

            # 1. Successful switch carries lora_overlay forward.
            pair.start = mock.MagicMock()
            with mock.patch('runtime.source_revision', return_value='rev1'), \
                 mock.patch('engine_health.healthy', return_value=True), \
                 mock.patch('engine_health.busy', return_value=False):
                pair.switch('stock')
            pair.start.assert_called_once_with(
                'stock', drop_reasoning_history=True, round_rows=48,
                lora_overlay='/srv/adapters/penance.safetensors',
            )

            # 2. Failed switch rolls back with lora_overlay preserved.
            calls = []
            def _fail_then_recover(*args, **kwargs):
                calls.append((args, kwargs))
                if len(calls) == 1:
                    raise RuntimeError('boom')
            pair.start = mock.MagicMock(side_effect=_fail_then_recover)
            with mock.patch('runtime.source_revision', return_value='rev1'), \
                 mock.patch('engine_health.healthy', return_value=True), \
                 mock.patch('engine_health.busy', return_value=False):
                with self.assertRaises(RuntimeError):
                    pair.switch('stock')
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1][0], ('keys',))
            self.assertEqual(calls[1][1]['lora_overlay'], '/srv/adapters/penance.safetensors')

    def test_keys_penance_profile_and_launch_args(self):
        from configuration import profile
        p = profile('keys-penance')
        self.assertTrue(p['keys_overlay'])
        self.assertTrue(p['penance_overlay'])
        self.assertEqual(p['weight_variant'], 'keys-penance')

        staged = '/srv/dsv41/head/overlays/penance-1017/source/final_lora.safetensors'
        args = launch_args(CONFIG, 'head', DEP_ID, 'img:test', RAILS_HEAD,
                           weight_variant='keys-penance', lora_overlay=staged)
        self.assertIn('TF_DS_WEIGHT_OVERLAY=/weight-overlay', args)
        self.assertIn('/srv/dsv41/head/overlays/keys-1017/prepared:/weight-overlay:ro', args)
        self.assertIn('TF_DS_LORA_OVERLAY=/lora-overlay/adapter.safetensors', args)
        self.assertIn(f'{staged}:/lora-overlay/adapter.safetensors:ro', args)

    def test_start_rejects_keys_penance_with_explicit_lora_overlay(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / 'state'
            state.mkdir()
            (state / 'build.json').write_text(json.dumps({'id': 'sha256:img', 'revision': 'rev1'}))
            pair = Pair.__new__(Pair)
            pair.config = CONFIG
            pair.state = state
            pair.ownership = mock.MagicMock(return_value=DEP_ID)
            pair.containers = mock.MagicMock(return_value=[])
            with mock.patch('runtime.source_revision', return_value='rev1'):
                with self.assertRaises(ValueError):
                    pair.start('keys-penance', lora_overlay='/tmp/custom.safetensors')

    def test_switch_to_and_from_keys_penance(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / 'state'
            state.mkdir()
            (state / 'build.json').write_text(json.dumps({'id': 'sha256:img', 'revision': 'rev1'}))
            (state / 'launch.json').write_text(json.dumps({
                'variant': 'keys',
                'drop_reasoning_history': False,
                'profile': {'environment': {'TF_DS_ROUND_ROWS': '64'}},
                'containers': {'head': 'cid-h', 'worker': 'cid-w'},
                'lora_overlay': '/srv/adapters/custom.safetensors',
            }))
            pair = Pair.__new__(Pair)
            pair.config = CONFIG
            pair.state = state
            pair.containers = mock.MagicMock(side_effect=lambda h: [{
                'Id': 'cid-h' if h == 'head' else 'cid-w',
                'Image': 'sha256:img',
                'State': {'Running': True},
            }])
            pair.get = mock.MagicMock(return_value={
                'status': 'ok',
                'ready': True,
                'active_requests': 0,
                'native': {'round_rows': 64, 'weight_overlay_entries': 78},
            })
            pair.stop = mock.MagicMock()

            # Unverified penance must fail BEFORE stopping the running pair.
            with mock.patch('runtime.source_revision', return_value='rev1'), \
                 mock.patch('keys_overlay.verify', return_value={}), \
                 mock.patch('penance_overlay.verify', side_effect=ValueError('Run setup-penance')):
                with self.assertRaises(ValueError):
                    pair.switch('keys-penance')
            pair.stop.assert_not_called()

            # Switching from keys+custom to keys-penance omits custom lora_overlay on target,
            # but preserves custom lora_overlay if rolling back to keys.
            calls = []
            def _fail_first(*args, **kwargs):
                calls.append((args, kwargs))
                if len(calls) == 1:
                    raise RuntimeError('boom')
            pair.start = mock.MagicMock(side_effect=_fail_first)
            with mock.patch('runtime.source_revision', return_value='rev1'), \
                 mock.patch('keys_overlay.verify', return_value={}), \
                 mock.patch('penance_overlay.verify', return_value=({'head': '/h', 'worker': '/w'}, 'abc')), \
                 mock.patch('engine_health.healthy', return_value=True), \
                 mock.patch('engine_health.busy', return_value=False):
                with self.assertRaises(RuntimeError):
                    pair.switch('keys-penance')
            self.assertEqual(calls[0][0], ('keys-penance',))
            self.assertNotIn('lora_overlay', calls[0][1])
            self.assertEqual(calls[1][0], ('keys',))
            self.assertEqual(calls[1][1]['lora_overlay'], '/srv/adapters/custom.safetensors')

            # Switching away from keys-penance to keys succeeds without carrying lora_overlay.
            (state / 'launch.json').write_text(json.dumps({
                'variant': 'keys-penance',
                'drop_reasoning_history': False,
                'profile': {'environment': {'TF_DS_ROUND_ROWS': '64'}},
                'containers': {'head': 'cid-h', 'worker': 'cid-w'},
                'lora_overlay_sha256': 'abc',
            }))
            pair.start = mock.MagicMock()
            with mock.patch('runtime.source_revision', return_value='rev1'), \
                 mock.patch('keys_overlay.verify', return_value={}), \
                 mock.patch('engine_health.healthy', return_value=True), \
                 mock.patch('engine_health.busy', return_value=False):
                pair.switch('keys')
            pair.start.assert_called_once_with('keys', drop_reasoning_history=False, round_rows=64)

    def test_penance_overlay_verify_script_validates_safetensors_layout(self):
        import hashlib, struct, sys
        import penance_overlay
        pin = penance_overlay.spec()
        # Build a minimal valid synthetic safetensors header matching pin structure (scale r=1 test)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / 'overlays/penance-1017/source'
            src_dir.mkdir(parents=True)
            test_pin = json.loads(json.dumps(pin))
            test_pin['layers'] = [24, 24]
            test_pin['lora_pairs'] = 4
            test_pin['rank'] = 1
            test_pin['alpha'] = 2
            dims = {'wq_a': (5120, 1280), 'wq_b': (1280, 32768), 'wkv': (5120, 512), 'wo_b': (8192, 5120)}
            hdr = {'__metadata__': {'format': 'catpt-dsv41-lora-v1', 'cut_layer': '24', 'lora_r': '1', 'lora_alpha': '2.0'}}
            off = 0
            for proj, (k, m) in dims.items():
                for suffix, shape in (('lora_A', [1, k]), ('lora_B', [m, 1])):
                    sz = shape[0] * shape[1] * 2
                    hdr[f'layers.24.attn.{proj}.{suffix}'] = {'dtype': 'BF16', 'shape': shape, 'data_offsets': [off, off + sz]}
                    off += sz
            hb = json.dumps(hdr).encode()
            payload = struct.pack('<Q', len(hb)) + hb + (b'\x00' * off)
            f = src_dir / 'final_lora.safetensors'
            f.write_bytes(payload)
            test_pin['files'][0]['size'] = len(payload)
            test_pin['files'][0]['sha256'] = hashlib.sha256(payload).hexdigest()

            out = subprocess.run(
                [sys.executable, '-B', '-c', penance_overlay.VERIFY],
                input=json.dumps({'root': str(root), 'spec': test_pin, 'full': True, 'previous': None}),
                text=True, capture_output=True, check=True,
            )
            verified = json.loads(out.stdout)
            rel = 'overlays/penance-1017/source/final_lora.safetensors'
            self.assertEqual(verified[rel]['sha256'], test_pin['files'][0]['sha256'])

            # Fast fingerprint check passes with previous record, fails after modification.
            subprocess.run(
                [sys.executable, '-B', '-c', penance_overlay.VERIFY],
                input=json.dumps({'root': str(root), 'spec': test_pin, 'full': False, 'previous': verified}),
                text=True, capture_output=True, check=True,
            )
            f.write_bytes(payload + b'x')
            bad = subprocess.run(
                [sys.executable, '-B', '-c', penance_overlay.VERIFY],
                input=json.dumps({'root': str(root), 'spec': test_pin, 'full': False, 'previous': verified}),
                text=True, capture_output=True,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_write_cat_dump_producer_records_provenance_and_rejects_duplicates(self):
        import hashlib, struct
        from runtime import write_cat_dump_producer

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / 'model'
            model_dir.mkdir()
            (model_dir / 'config.json').write_text(json.dumps({'model_type': 'deepseek_v41'}))
            (model_dir / 'chat_template.jinja').write_text('tpl')
            hdr = b'{"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}'
            (model_dir / 'model.safetensors').write_bytes(struct.pack('<Q', len(hdr)) + hdr + b'\x01' * 8)

            ov = root / 'keys.safetensors'
            ov.write_bytes(b'overlay-bytes')
            manifest = root / 'sequences.jsonl'
            manifest.write_text('{"id":"s00000","ids":[1,2,3]}\n')

            out = root / 'out'
            out.mkdir()
            (out / 's00000.catbin').write_bytes(b'CATBIN01-dummy')
            (out / 's00000.logits.f32').write_bytes(b'\x00' * 16)

            prod = write_cat_dump_producer(
                out,
                cut_layer=24,
                model_dir=model_dir,
                manifest_path=manifest,
                overlay_file=ov,
            )
            self.assertEqual(prod['format'], 'catpt-dump-producer-v1')
            self.assertEqual(prod['cut_layer'], 24)
            self.assertEqual(prod['overlay_provenance']['sha256'], hashlib.sha256(b'overlay-bytes').hexdigest())
            self.assertIn('weights_fingerprint', prod['checkpoint_provenance'])
            self.assertEqual(prod['sample_files']['s00000']['file'], 's00000.catbin')
            self.assertEqual(prod['sample_files']['s00000']['sha256'], hashlib.sha256(b'CATBIN01-dummy').hexdigest())
            self.assertTrue((out / 'producer.json').is_file())

            # Duplicate sample_id across root and samples/ must fail
            (out / 'samples').mkdir()
            (out / 'samples' / 's00000.catbin').write_bytes(b'CATBIN01-other')
            with self.assertRaises(ValueError):
                write_cat_dump_producer(
                    out, cut_layer=24, model_dir=model_dir, manifest_path=manifest, overlay_file=ov
                )


if __name__ == '__main__':
    unittest.main()
