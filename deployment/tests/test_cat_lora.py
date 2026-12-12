"""Unit tests for CAT-LoRA serving overlay and TP2 cat-dump CLI wiring."""
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from configuration import cat_dump_args, launch_args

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


if __name__ == '__main__':
    unittest.main()
