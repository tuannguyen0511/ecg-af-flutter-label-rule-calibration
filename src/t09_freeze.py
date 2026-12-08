"""Create immutable protocol/source/model/test-IDs freeze before test opening."""
import argparse,json,sys,traceback
from t09_common import (COHORTS,verify_preflight,checksum_inputs,load_splits,sha,stable_write,utcnow,require,receipt,T08_MANIFEST_SHA256)

def run(root):
    root=verify_preflight(root,require_t09=True)
    out=root/'outputs/T09';require(not out.exists() or not any(out.iterdir()),'ALREADY_FROZEN_OR_OPENED')
    hashes=checksum_inputs(root)
    id_hash={c:sha(('\n'.join(sorted(load_splits(root,c)['test']))+'\n').encode()) for c in COHORTS}
    data=dict(project_id='NCHU_5090_A03',step='T09',freeze_utc=utcnow(),
              t08_manifest_sha256=T08_MANIFEST_SHA256,hashes=hashes,test_id_sha256=id_hash,
              approval='DIRECTOR_ORDER_2026-11-25_ONE_TIME_SPH_GEORGIA',
              test_opened_at_freeze=False)
    stable_write(out/'FREEZE_RECEIPT.txt',(json.dumps(data,indent=2,sort_keys=True)+'\n').encode())
    for co in COHORTS:
        x=dict(project_id=data['project_id'],cohort=co,freeze_utc=data['freeze_utc'],
               test_ids_sha256=id_hash[co],global_receipt_sha256=sha((json.dumps(data,indent=2,sort_keys=True)+'\n').encode()))
        stable_write(out/f'FREEZE_RECEIPT_{co}.txt',(json.dumps(x,sort_keys=True,indent=2)+'\n').encode())
    receipt(root)
    print('T09_FREEZE_PASS TEST_OPENED=NO FREEZE_RECEIPT_SHA256='+sha((out/'FREEZE_RECEIPT.txt').read_bytes()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args()
    try:run(a.project_root)
    except Exception as e:print('T09_FREEZE_FAIL='+str(e),file=sys.stderr);traceback.print_exc();sys.exit(2)
