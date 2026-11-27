"""Memory evidence and shutdown contracts, using synthetic /proc and rank state."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'deployment/scripts'))
import configuration
import memory_probe
import memory_watch
import runtime


class ProbeTests(unittest.TestCase):
    def test_zoneinfo_counts_only_pages_on_cpu_lists(self):
        with tempfile.TemporaryDirectory() as temp:
            zoneinfo = Path(temp)/'zoneinfo'
            zoneinfo.write_text('Node 0, zone DMA\n  pages free 900\n  pagesets\n'
                                '    cpu: 0\n      count: 7\n      high: 50\n'
                                'Node 0, zone Normal\n  pagesets\n'
                                '    cpu: 0\n      count: 0\n    cpu: 1\n      count: 31\n')
            self.assertEqual(memory_probe.per_cpu_free_bytes(zoneinfo), 38 * os.sysconf('SC_PAGE_SIZE'))
            for invalid in ('', 'count: -1\n', 'count: 7\ncount: bad\n'):
                zoneinfo.write_text(invalid)
                with self.assertRaises(ValueError):
                    memory_probe.per_cpu_free_bytes(zoneinfo)

    def test_probe_source_is_stdin_not_a_logged_command_argument(self):
        pair = runtime.Pair(configuration.read(configuration.CONFIG/'cluster.example.json'))
        with patch.object(pair, 'run', return_value=subprocess.CompletedProcess([], 0, '{"ok":true}')) as run:
            self.assertEqual(memory_watch.host_sample(pair, 'worker', 42, floor_bytes=2*2**30), {'ok': True})
        args, kwargs = run.call_args
        self.assertEqual(args[0], 'worker')
        self.assertEqual(args[1][:5], ['sudo', '-n', 'python3', '-B', '-'])
        self.assertNotIn(memory_watch.HOST_PROBE, args[1])
        self.assertEqual(kwargs['input'], memory_watch.HOST_PROBE)
        self.assertEqual(kwargs['timeout'], 20)

    def test_rank_descendants_and_private_mappings_without_request_or_argv_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'meminfo').write_text('MemAvailable: 1048576 kB\nMemTotal: 4194304 kB\n')
            (root/'vmstat').write_text('oom_kill 0\npswpout 42\n')
            (root/'pressure').mkdir()
            (root/'pressure/memory').write_text('some avg10=0.01 avg60=0.02 avg300=0.03 total=50\n')
            for pid, parent, rss in ((10, 1, 10), (11, 10, 200), (12, 11, 30), (13, 1, 400)):
                p = root/str(pid); p.mkdir()
                (p/'status').write_text(f'Name:\tprocess\nPPid:\t{parent}\nUid:\t1000 1000 1000 1000\n'
                                        f'Threads:\t1\nVmRSS:\t{rss} kB\nRssAnon:\t{rss} kB\n')
                (p/'stat').write_text(f'{pid} (process with spaces) S '+'0 '*18+'99 0\n')
                (p/'smaps_rollup').write_text(f'Pss: {rss-1} kB\nRss: {rss} kB\n')
                (p/'cmdline').write_text('PRIVATE PROMPT')
                (p/'environ').write_text('PRIVATE TOKEN')
            (root/'10/cgroup').write_text('0::/test\n')
            cg = root/'cg/test'; cg.mkdir(parents=True)
            (cg/'memory.current').write_text('12345')
            (cg/'memory.events').write_text('oom 0\noom_kill 0\n')
            (cg/'memory.stat').write_text('anon 123\nfile 456\n')
            observed = []
            read = Path.read_text
            def checked(path, *args, **kwargs):
                self.assertNotIn(path.name, ('cmdline', 'environ'))
                observed.append(path)
                return read(path, *args, **kwargs)
            with patch.object(Path, 'read_text', checked):
                sample = memory_probe.collect(10, proc=root, cgroups=root/'cg')
            self.assertEqual(sample['meminfo']['MemAvailable'], 2**30)
            self.assertEqual({p['pid'] for p in sample['rank_processes']}, {10, 11, 12})
            self.assertEqual(sample['rank_rss_sum_bytes'], 240*1024)
            self.assertEqual(sample['cgroup']['memory.current'], 12345)
            self.assertTrue(sample['process_details'])
            self.assertTrue(all(p['start_ticks'] == 99 for p in sample['rank_processes']))
            self.assertNotIn('PRIVATE', json.dumps(sample))

    def test_absent_memavailable_cannot_be_reported_as_healthy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'meminfo').write_text('MemFree: 100 kB\n')
            with self.assertRaisesRegex(ValueError, 'MemAvailable absent'):
                memory_probe.collect(proc=root)


def host_memory(available_mib, per_cpu_mib=0):
    return dict(meminfo={'MemAvailable': available_mib * 2**20},
                per_cpu_free_bytes=per_cpu_mib * 2**20,
                pressure={'some': {'avg10': 0.0}, 'full': {'avg10': 0.0}},
                vmstat={'oom_kill': 3},
                cgroup={'memory.events': {'oom': 0, 'oom_kill': 0}})


class MemoryFloorTests(unittest.TestCase):
    def setUp(self):
        self.guard = memory_watch.HostMemoryFloor(2 * 2**30)
        self.guard.crossed(host_memory(2600), 0)

    def test_two_observed_lows_can_recover_and_another_episode_gets_its_own_timer(self):
        for stamp, available, per_cpu in [(5, 1819, 400), (10, 1871, 300), (15, 2100, 0),
                                          (40, 1600, 500), (59, 1536, 512)]:
            sample = host_memory(available, per_cpu)
            self.assertFalse(self.guard.crossed(sample, stamp))
            if available < 2048:
                self.assertTrue(sample['floor_check']['grace'])
        expired = host_memory(1700, 800)
        self.assertTrue(self.guard.crossed(expired, 60))
        self.assertEqual(expired['floor_check'], dict(grace=False, seconds_below=20, hard_floor_bytes=1536*2**20))

    def test_insufficient_pages_true_pressure_oom_and_missing_evidence_fail_closed(self):
        for label in ('hard-floor', 'shortfall', 'some-pressure', 'full-pressure', 'host-oom',
                      'rank-oom', 'rank-kill', 'per_cpu_free_bytes', 'pressure', 'vmstat', 'cgroup'):
            with self.subTest(label=label):
                self.guard.crossed(host_memory(2100), 0)
                sample = host_memory(1800, 600)
                if label == 'hard-floor':
                    sample['meminfo']['MemAvailable'] = 1536*2**20 - 1
                elif label == 'shortfall':
                    sample['per_cpu_free_bytes'] = 248*2**20 - 1
                elif label.endswith('-pressure'):
                    sample['pressure'][label.split('-')[0]]['avg10'] = 0.01
                elif label == 'host-oom':
                    sample['vmstat']['oom_kill'] += 1
                elif label in ('rank-oom', 'rank-kill'):
                    sample['cgroup']['memory.events']['oom' if label == 'rank-oom' else 'oom_kill'] = 1
                else:
                    del sample[label]
                self.assertTrue(self.guard.crossed(sample, 5))
                self.assertTrue(self.guard.crossed(host_memory(1900, 600), 10))

    def test_first_low_sample_has_no_healthy_baseline(self):
        guard = memory_watch.HostMemoryFloor(2 * 2**30)
        self.assertTrue(guard.crossed(host_memory(1900, 500), 0))


class HistoryTests(unittest.TestCase):
    def test_rotation_is_bounded_and_records_are_private(self):
        with tempfile.TemporaryDirectory() as temp:
            h = memory_watch.History(Path(temp)/'memory', max_bytes=1024, backups=2)
            for i in range(100):
                h.append(dict(index=i, value='x'*100))
            files = list(h.root.glob('samples*.jsonl'))
            self.assertEqual(len(files), 3)
            self.assertLessEqual(sum(p.stat().st_size for p in files), 3072)
            self.assertTrue(all(p.stat().st_mode & 0o777 == 0o600 for p in files))
            self.assertEqual(len(h.recent), 12)
            self.assertEqual(json.loads((h.root/'samples.jsonl').read_text().splitlines()[-1])['index'], 99)

    def test_symlink_does_not_overwrite_an_unrelated_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            other = root/'keep'; other.write_text('keep')
            directory = root/'memory'; directory.mkdir()
            (directory/'samples.jsonl').symlink_to(other)
            with self.assertRaisesRegex(ValueError, 'redirected'):
                memory_watch.History(directory).append({'sample': 1})
            self.assertEqual(other.read_text(), 'keep')

    def test_health_evidence_omits_text_tokens_and_large_nested_extensions(self):
        selected = memory_watch.health_sample(dict(ok=True, prompt='PRIVATE', response='PRIVATE',
            memory=dict(allocated_bytes=123, token_ids=[1, 2], draft_calibration={'body': 'PRIVATE'},
                        kv_pool=dict(active_requests=2, request='PRIVATE'),
                        host_glibc=dict(in_use_bytes=456, free_arena_bytes=78, request='PRIVATE'))))
        self.assertEqual(selected['memory']['allocated_bytes'], 123)
        self.assertEqual(selected['memory']['kv_pool'], {'active_requests': 2})
        self.assertEqual(selected['memory']['host_glibc'], {'in_use_bytes': 456, 'free_arena_bytes': 78})
        self.assertNotIn('PRIVATE', json.dumps(selected))
        self.assertNotIn('token_ids', selected['memory'])


class WatchConnectionTests(unittest.TestCase):
    def setUp(self):
        self.pair = runtime.Pair(configuration.read(configuration.CONFIG/'cluster.example.json'))

    def test_one_private_socket_scoped_to_watch_and_closed_on_error(self):
        calls = []
        def run(args, **kwargs):
            calls.append(args)
            if args[0] == 'ssh' and '-O' not in args:
                self.pair._worker_control.touch()  # emulate the master's socket
            return subprocess.CompletedProcess(args, 0, '')
        with patch('runtime.subprocess.run', side_effect=run):
            with self.assertRaisesRegex(RuntimeError, 'rank failed'):
                with self.pair.watch_connection():
                    path = self.pair._worker_control
                    self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
                    self.assertLess(len(str(path)), 100)
                    self.pair.run('worker', ['true'])
                    self.pair.run('head', ['true'])
                    self.pair.run('worker', ['true'])
                    raise RuntimeError('rank failed')
        worker = [args for args in calls if args[0] == 'ssh' and '-O' not in args]
        self.assertEqual(len(worker), 2)
        self.assertTrue(all('ControlPath='+str(path) in args for args in worker))
        self.assertTrue(all('ControlPersist=30' in args for args in worker))
        self.assertTrue(all('StrictHostKeyChecking=yes' in args and 'BatchMode=yes' in args for args in worker))
        self.assertIn(['true'], calls)  # head commands are unaffected
        self.assertIn('-O', calls[-1]); self.assertIn('exit', calls[-1])
        self.assertIsNone(self.pair._worker_control)
        self.assertFalse(path.parent.exists())
        with patch('runtime.subprocess.run', return_value=subprocess.CompletedProcess([], 0, '')) as run:
            self.pair.run('worker', ['true'])
        self.assertFalse(any(arg.startswith('ControlPath=') for arg in run.call_args.args[0]))

    def test_master_cleanup_timeout_does_not_hide_the_original_fault(self):
        with patch('runtime.subprocess.run', side_effect=subprocess.TimeoutExpired('ssh', 5)):
            with self.assertRaisesRegex(RuntimeError, 'original fault'):
                with self.pair.watch_connection():
                    path = self.pair._worker_control
                    path.touch()
                    raise RuntimeError('original fault')
        self.assertIsNone(self.pair._worker_control)
        self.assertFalse(path.parent.exists())

    def test_temp_directory_failure_keeps_the_watchdog_running(self):
        with patch('runtime.tempfile.TemporaryDirectory', side_effect=PermissionError('unavailable')), \
             patch.object(self.pair, '_watch') as watch:
            self.pair.watch()
        watch.assert_called_once()
        self.assertIsNone(getattr(self.pair, '_worker_control', None))


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.state = Path(self.temp.name)
        self.pair = runtime.Pair(configuration.read(configuration.CONFIG/'cluster.example.json'), self.state)
        runtime.atomic(self.state/'launch.json', dict(image='test-image',
            profile={'minimum_available_gib': 2}, containers={'head': 'head-id', 'worker': 'worker-id'}))

    def containers(self, host):
        return [dict(Id=host+'-id', State=dict(Running=True, Pid=42))]

    def sample(self, pair, host, pid, **kwargs):
        return dict(meminfo={'MemAvailable': (4 if host == 'head' else 1.9)*2**30})

    def test_low_worker_memory_saved_before_both_ranks_stop(self):
        def stop():
            fault = configuration.read(self.state/'fault.json')
            self.assertEqual(fault['reason'], 'worker: host memory floor crossed')
            self.assertLess(fault['sample']['hosts']['worker']['meminfo']['MemAvailable'], 2*2**30)
            self.assertEqual(len(fault['recent_samples']), 2)
        with patch.object(self.pair, 'containers', side_effect=self.containers), \
             patch('memory_watch.host_sample', side_effect=self.sample), \
             patch.object(self.pair, 'stop', side_effect=stop) as stopper, \
             patch('runtime.time.sleep'):
            self.pair.watch()
        stopper.assert_called_once()

    def test_disk_full_cannot_prevent_memory_shutdown(self):
        with patch.object(self.pair, 'containers', side_effect=self.containers), \
             patch('memory_watch.host_sample', side_effect=self.sample), \
             patch('memory_watch.History._append', side_effect=OSError('disk full')), \
             patch('runtime.atomic', side_effect=OSError('disk full')), \
             patch.object(self.pair, 'stop') as stopper, patch('runtime.time.sleep'):
            with self.assertRaises(OSError):
                self.pair.watch()
        stopper.assert_called_once()

    def test_single_low_sample_recovers_and_resets_failure_count(self):
        worker = iter([1.9, 4, 1.9, 1.9])
        def sample(pair, host, pid, **kwargs):
            return dict(meminfo={'MemAvailable': (4 if host == 'head' else next(worker))*2**30})
        with patch.object(self.pair, 'containers', side_effect=self.containers), \
             patch('memory_watch.host_sample', side_effect=sample), \
             patch.object(self.pair, 'get', return_value={'status':'ok','runtime_poisoned':False,'native':{'rdma_failed':False},'scheduler':{'running':0,'waiting':0}}), \
             patch.object(self.pair, 'stop') as stopper, patch('runtime.time.sleep'):
            self.pair.watch()
        stopper.assert_called_once()
        fault = configuration.read(self.state/'fault.json')
        self.assertEqual([r['failure_count'] for r in fault['recent_samples']], [1, 0, 1, 2])
        self.assertFalse(fault['last_health']['runtime_poisoned'])

    def test_health_failure_still_saves_host_evidence_and_stops(self):
        with patch.object(self.pair, 'containers', side_effect=self.containers), \
             patch('memory_watch.host_sample', return_value={'meminfo': {'MemAvailable': 4*2**30}}), \
             patch.object(self.pair, 'get', side_effect=TimeoutError('health timeout')), \
             patch.object(self.pair, 'stop') as stopper, patch('runtime.time.sleep'):
            self.pair.watch()
        stopper.assert_called_once()
        fault = configuration.read(self.state/'fault.json')
        self.assertEqual(set(fault['sample']['hosts']), {'head', 'worker'})
        self.assertEqual(fault['reason'], 'health timeout')
        self.assertEqual(fault['sample']['failure_stage'], 'api:health')
        self.assertEqual(fault['sample']['failure_kind'], 'api-health-timeout')

    def test_head_grace_keeps_worker_and_api_checks_live(self):
        head = iter([2600, 1819, 1871, 2600, 1800, 1800])
        worker = iter([3500, 3500, 3500, 3500, 1500, 1500])
        def sample(pair, host, pid, **kwargs):
            return host_memory(next(head if host == 'head' else worker), 512)
        health = {'status':'ok','runtime_poisoned':False,'native':{'rdma_failed':False},
                  'scheduler':{'running':0,'waiting':0}}
        with patch.object(self.pair, 'containers', side_effect=self.containers), \
             patch('memory_watch.host_sample', side_effect=sample), \
             patch.object(self.pair, 'get', return_value=health) as probe, \
             patch.object(self.pair, 'stop') as stopper, patch('runtime.time.sleep'):
            self.pair.watch()
        stopper.assert_called_once()
        self.assertEqual(probe.call_count, 4)
        fault = configuration.read(self.state/'fault.json')
        self.assertEqual(fault['reason'], 'worker: host memory floor crossed')
        self.assertEqual([s['failure_count'] for s in fault['recent_samples']], [0, 0, 0, 0, 1, 2])
        self.assertTrue(fault['sample']['hosts']['head']['floor_check']['grace'])
        self.assertFalse(fault['sample']['hosts']['worker']['floor_check']['grace'])

    def test_head_floor_preserves_aged_worker_without_delaying_stop_for_a_probe(self):
        from itertools import count
        head = iter([4, 1.9, 1.8])
        probes = []
        def sample(pair, host, pid, **kwargs):
            probes.append(host)
            return dict(meminfo={'MemAvailable': (next(head) if host == 'head' else 4)*2**30})
        with patch.object(self.pair, 'containers', side_effect=self.containers), \
             patch('memory_watch.host_sample', side_effect=sample), \
             patch.object(self.pair, 'get', return_value={'status':'ok','runtime_poisoned':False,'native':{'rdma_failed':False},'scheduler':{'running':0,'waiting':0}}), \
             patch.object(self.pair, 'stop') as stopper, patch('runtime.time.sleep'), \
             patch('runtime.time.monotonic', side_effect=count()):
            self.pair.watch()
        stopper.assert_called_once()
        self.assertEqual(probes, ['head', 'worker', 'head', 'head'])
        fault = configuration.read(self.state/'fault.json')
        self.assertEqual(set(fault['sample']['hosts']), {'head'})
        self.assertEqual(fault['sample']['failure_kind'], 'host-floor')
        self.assertEqual(fault['sample']['failure_stage'], 'head:memory-floor')
        old = fault['last_known_hosts']['worker']
        self.assertFalse(old['current_cycle'])
        self.assertGreater(old['age_seconds'], 0)
        self.assertEqual(old['sample']['meminfo']['MemAvailable'], 4*2**30)
        self.assertTrue(fault['last_known_hosts']['head']['current_cycle'])


if __name__ == '__main__':
    unittest.main()
