"""Step 0: manifests + synthetic tests before durable freeze receipt. No LSAS test access."""
from __future__ import annotations
import argparse,subprocess,sys,time
from pathlib import Path
from t05_common import verify_inputs,test_id_list,ensure_receipt,sha_file

def run(project):
    root,lock,source,source_sha=verify_inputs(project)
    out=root/'outputs/T05';marker=out/'TEST_OPENED.flag'
    if marker.exists():
        raise RuntimeError('T05_TEST_ALREADY_OPENED_FREEZE_CANNOT_BE_RECREATED')
    print('T05_SYNTHETIC_TESTS_START=BEFORE_FREEZE',flush=True)
    result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(root/'tests'),
                           '-p','test_t05_*.py','-q'],cwd=root,check=False)
    if result.returncode!=0:raise RuntimeError('T05_SYNTHETIC_TESTS_FAILED')
    print('T05_SYNTHETIC_TESTS_PASS=BEFORE_FREEZE',flush=True)
    ids,cal=test_id_list(root)
    ensure_receipt(root,source,source_sha,ids,create=True)
    print('T05_FREEZE_COMPLETE_TEST_OPENED=NO count='+str(len(ids)),flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args()
    try:sys.exit(run(a.project_root))
    except Exception as e:
        import traceback
        traceback.print_exc();print('T05_FREEZE_FAIL='+str(e),file=sys.stderr,flush=True);sys.exit(2)
