import contextlib
import csv
import io
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile
import unittest
from unittest import mock

from tools import probe_inventory as inventory


class ProbeInventoryTest(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / 'local'
        self.temporary = tempfile.TemporaryDirectory(prefix='probe-inventory-test-', dir=base)
        self.root = Path(self.temporary.name)
        self.assertTrue(self.root.resolve().is_relative_to(base.resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.ledger = self.root / 'ledger.json'

    def register(self, identifier='probe', path=None):
        inventory.upsert(self.ledger, identifier, path=str(path or self.root / identifier),
                         owner='test-session', purpose='inventory test', kind='weights',
                         state='running', reason='Acceptance pending')

    def test_missing_output_is_registered_without_becoming_disposable(self):
        self.register()
        inventory.refresh(self.ledger)
        entry = inventory.read(self.ledger)['entries']['probe']
        self.assertFalse(entry['measurement']['exists'])
        self.assertEqual(entry['state'], 'running')

    def test_hardlinks_are_deduplicated_and_external_links_not_reclaimable(self):
        output = self.root / 'artifacts'
        output.mkdir()
        (output / 'first.pt').write_bytes(b'x' * 65536)
        (output / 'external.pt').write_bytes(b'y' * 65536)
        os.link(output / 'first.pt', output / 'second.pt')
        os.link(output / 'external.pt', self.root / 'outside.pt')
        result = inventory.measure(output)
        single = inventory.measure(output / 'first.pt')['physical_bytes']
        self.assertEqual(result['errors'], [])
        self.assertEqual(result['files'], 3)
        self.assertEqual(result['logical_bytes'], 3 * 65536)
        self.assertEqual(result['physical_bytes'], 2 * single)
        self.assertEqual(result['reclaimable_estimate_bytes'], single)

    def test_refresh_preserves_concurrent_retention_decision(self):
        self.register()

        def measure_and_change(_):
            inventory.upsert(self.ledger, 'probe', state='protected', reason='Another session needs it')
            return {'measured_at': inventory.timestamp(), 'physical_bytes': 4096, 'errors': []}

        with mock.patch.object(inventory, 'measure', side_effect=measure_and_change):
            inventory.refresh(self.ledger)
        entry = inventory.read(self.ledger)['entries']['probe']
        self.assertEqual(entry['state'], 'protected')
        self.assertEqual(entry['reason'], 'Another session needs it')
        self.assertEqual(entry['measurement']['physical_bytes'], 4096)

    def test_refresh_does_not_attach_measurement_to_replaced_path(self):
        self.register()

        def measure_and_move(_):
            inventory.upsert(self.ledger, 'probe', path=str(self.root / 'replacement'))
            return {'measured_at': inventory.timestamp(), 'physical_bytes': 4096, 'errors': []}

        with mock.patch.object(inventory, 'measure', side_effect=measure_and_move):
            inventory.refresh(self.ledger)
        entry = inventory.read(self.ledger)['entries']['probe']
        self.assertNotIn('measurement', entry)

    def test_concurrent_registration_does_not_lose_other_entries(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda i: self.register(str(i)), range(12)))
        self.assertEqual(len(inventory.read(self.ledger)['entries']), 12)

    def test_invalid_registration_does_not_change_ledger(self):
        self.register()
        before = self.ledger.read_bytes()
        with self.assertRaises(ValueError):
            inventory.upsert(self.ledger, 'probe', path='relative/path')
        self.assertEqual(self.ledger.read_bytes(), before)
        with self.assertRaises(ValueError):
            inventory.upsert(self.ledger, 'probe', state='cleanup_proposed', reason='')
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_unmeasured_capacity_is_unknown(self):
        self.register()
        output = io.StringIO()
        with mock.patch('sys.argv', ['probe_inventory', '--ledger', str(self.ledger), 'list']):
            with contextlib.redirect_stdout(output):
                inventory.main()
        self.assertIsNone(json.loads(output.getvalue())['entries'][0]['physical_gib'])

    def test_failed_measurement_is_not_presented_as_zero_usage(self):
        self.register()
        failed = {'measured_at': inventory.timestamp(), 'physical_bytes': 0,
                  'errors': [{'path': 'unreadable', 'error': 'denied'}]}
        with mock.patch.object(inventory, 'measure', return_value=failed):
            inventory.refresh(self.ledger)
        output = io.StringIO()
        with mock.patch('sys.argv', ['probe_inventory', '--ledger', str(self.ledger), 'list']):
            with contextlib.redirect_stdout(output):
                inventory.main()
        entry = json.loads(output.getvalue())['entries'][0]
        self.assertIsNone(entry['physical_gib'])
        self.assertEqual(entry['measurement_errors'], 1)

    def test_unreadable_root_is_an_error_instead_of_missing(self):
        with mock.patch.object(Path, 'lstat', side_effect=PermissionError('denied')):
            result = inventory.measure(self.root / 'unreadable')
        self.assertEqual(len(result['errors']), 1)

    def test_root_symlink_is_not_followed(self):
        import stat
        from types import SimpleNamespace
        fake = SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0)
        with mock.patch.object(Path, 'lstat', return_value=fake):
            result = inventory.measure(self.root / 'link')
        self.assertEqual(result['skipped_links'], 1)
        self.assertEqual(result['files'], 0)

    def test_companion_csv_updates_with_state_and_measurement(self):
        output = self.root / 'output'
        output.mkdir()
        (output / 'checkpoint.pt').write_bytes(b'x' * 65536)
        self.register(path=output)
        inventory.refresh(self.ledger)
        inventory.upsert(self.ledger, 'probe', state='cleanup_proposed', reason='Acceptance passed')
        with self.ledger.with_suffix('.csv').open(encoding='utf-8-sig', newline='') as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row['state'], 'cleanup_proposed')
        self.assertGreater(float(row['physical_gib']), 0)


if __name__ == '__main__':
    unittest.main()
