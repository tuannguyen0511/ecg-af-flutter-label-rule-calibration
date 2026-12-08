"""G0 T02 regression: duplicate SNOMED mapping rows are evidence, not invalid Dx."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import t02_lsas_reclass as t
import test_t02_reclass as base_tests


class TestDuplicateSourceMapping(unittest.TestCase):
    def test_duplicate_inconsistent_code_698252002_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ConditionNames_SNOMED-CT.csv'
            p.write_text('Acronym,Full Name,SNOMED-CT\n'
                         'AF,Atrial fibrillation,164889003\n'
                         'AFL,Atrial flutter,164890007\n'
                         'X,Unrelated example,698252002\n'
                         'Y,Other rhythm example,698252002\n', encoding='utf-8')
            mapping, rh_col = t.parse_mapping(p)
            self.assertEqual(rh_col, '')
            item = mapping['698252002']
            self.assertEqual((item['mapping_row_count'], item['mapping_distinct_row_count'],
                              item['mapping_inconsistent']), (2, 2, 1))
            source = json.loads(item['source_row'])
            self.assertEqual([x['csv_line'] for x in source], [4, 5])
            self.assertEqual([x['fields']['Acronym'] for x in source], ['X', 'Y'])
            self.assertIn('Unrelated example', item['name'])
            self.assertIn('Other rhythm example', item['name'])
            self.assertEqual(item['rhythm_scope'], 'SOURCE_ROWS_CONFLICTING_RHYTHM_SCOPE')
            self.assertEqual(t.category_v2([t.AF, '698252002'], 'DX_OK', 'OK', '12', '')[0], 'AF_only')
            records = [dict(dx_codes=t.AF + '|698252002', af_code_present=1, afl_code_present=0)]
            all_mapped, candidates = t.co_coding_tables(records, mapping)
            co = next(x for x in all_mapped if x['code'] == '698252002')
            self.assertEqual(co['with_AF_code'], 1)
            self.assertFalse(any(x['code'] == '698252002' for x in candidates))

    def test_duplicate_identical_rows_retained(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ConditionNames_SNOMED-CT.csv'
            p.write_text('Acronym,Full Name,SNOMED-CT\n'
                         'AF,Atrial fibrillation,164889003\n'
                         'AF,Atrial fibrillation,164889003\n'
                         'AFL,Atrial flutter,164890007\n', encoding='utf-8')
            mapping, _ = t.parse_mapping(p)
            af = mapping[t.AF]
            self.assertEqual((af['mapping_row_count'], af['mapping_distinct_row_count'],
                              af['mapping_inconsistent']), (2, 1, 0))
            self.assertEqual([x['csv_line'] for x in json.loads(af['source_row'])], [2, 3])

    def test_conflicting_explicit_rhythm_flags_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ConditionNames_SNOMED-CT.csv'
            p.write_text('Acronym,Full Name,SNOMED-CT,Rhythm\n'
                         'AF,Atrial fibrillation,164889003,yes\n'
                         'AFL,Atrial flutter,164890007,yes\n'
                         'M,Description 1,698252002,yes\n'
                         'M,Description 2,698252002,no\n', encoding='utf-8')
            mapping, col = t.parse_mapping(p)
            self.assertEqual(col, 'Rhythm')
            self.assertEqual(mapping['698252002']['rhythm_scope'], 'SOURCE_ROWS_CONFLICTING_RHYTHM_SCOPE')

    def test_synthetic_full_pipeline_with_duplicate_code(self):
        with tempfile.TemporaryDirectory() as d:
            p, t01 = base_tests.TestSyntheticT02Pipeline().make_project(d)
            mapping = p.parent / 'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0/lsas/ConditionNames_SNOMED-CT.csv'
            with mapping.open('a', encoding='utf-8') as f:
                f.write('A,General example,698252002\n')
                f.write('B,Other rhythm example,698252002\n')
            # Existing unknown code becomes mapped; AF status remains unchanged.
            path = p.parent / 'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0/lsas/WFDBRecords/01/010/JS00001.hea'
            text = path.read_text().replace('164889003,999999','164889003,698252002,999999')
            path.write_text(text)
            prior_manifest = t.sha_file(t01 / 'MANIFEST.sha256')
            with mock.patch.object(t, 'EXPECTED_T01_MANIFEST', prior_manifest), \
                 mock.patch.object(t, 'EXPECTED_N', 5), \
                 mock.patch.object(t, 'EXPECTED_AF', 3), \
                 mock.patch.object(t, 'EXPECTED_AFL', 2):
                self.assertEqual(t.audit(p), 0)
                inv = t.load_csv(p / 'outputs/T02/source_mapping_code_inventory.csv')
                conflict = next(x for x in inv if x['code'] == '698252002')
                self.assertEqual((conflict['mapping_row_count'], conflict['mapping_inconsistent']), ('2', '1'))
                rec = next(x for x in t.load_csv(p / 'outputs/T02/lsas_labels_v2.csv')
                           if x['record_id'].endswith('JS00001'))
                self.assertEqual((rec['category_v2'], rec['unmapped_codes']), ('AF_only', '999999'))
                hashes_before = {x.name: t.sha_file(x) for x in (p/'outputs/T02').glob('*.csv')}
                self.assertEqual(t.audit(p, fresh=True), 0)
                hashes_after = {x.name: t.sha_file(x) for x in (p/'outputs/T02').glob('*.csv')}
                self.assertEqual(hashes_before, hashes_after)


if __name__ == '__main__':
    unittest.main()
