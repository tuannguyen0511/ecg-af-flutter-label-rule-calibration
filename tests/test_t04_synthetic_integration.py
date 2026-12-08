"""End-to-end A4 metadata-only synthetic 45,152-record acceptance test."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t04_cohort import assemble,cohort_blobs,EXPECTED
from t04_common import sha_raw

class SyntheticIntegration(unittest.TestCase):
    def test_exact_a4_cohort_split_and_deterministic_bytes(self):
        t03=[];t02=[]
        for i in range(45152):
            primary=i<42879
            batch='01' if i<9790 else '11'
            if i<1764:cat='AF_only'
            elif i<2208:cat='AFL_only'
            elif i<9790:cat='neither'
            elif i<17340:cat='AFL_only'  # 7,550 audit AFL + 444 primary AFL
            else:cat='neither'
            rid=f'WFDBRecords/{batch}/010/X{i:06d}'
            t03.append(dict(record_id=rid,set_primary=str(int(primary)),category_v2=cat,
                            af_rule_AF=str(int(cat=='AF_only')),af_rule_AFAFL=str(int(cat!='neither'))))
            t02.append(dict(record_id=rid,batch_1=batch,category_v2=cat,
                            af_code_present=str(int(cat=='AF_only'))))
        p,a,selected=assemble(t03,t02)
        blobs,observed=cohort_blobs(p,a,selected)
        self.assertEqual(observed,EXPECTED)
        self.assertEqual(len(a),33089)
        self.assertEqual(len(p),9790)
        self.assertEqual(len(selected),42879)
        self.assertEqual(set(blobs),{'a4_split_manifest.csv','a4_cohort_flow.csv','a4_split_counts.csv','p_null_a4.csv'})
        p2,a2,selected2=assemble(list(reversed(t03)),list(reversed(t02)))
        blobs2,obs2=cohort_blobs(p2,a2,selected2)
        self.assertEqual({k:sha_raw(v) for k,v in blobs.items()},
                         {k:sha_raw(v) for k,v in blobs2.items()})

if __name__=='__main__':unittest.main()
