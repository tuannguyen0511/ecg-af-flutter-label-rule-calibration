"""Read-only preflight: never reads a held-out waveform."""
import argparse,json,sys,traceback
from t09_common import verify_preflight,load_splits,COHORTS,require

def main(project):
    root=verify_preflight(project,require_t09=True)
    out=root/'outputs/T09'
    require(not out.exists() or not any(out.iterdir()),'ALREADY_STARTED_OR_NONEMPTY_T09')
    for co in COHORTS:
        d=load_splits(root,co)
        print(f'T09_PREFLIGHT_SPLIT_{co}=cal:{len(d["calibration"])} test:{len(d["test"])}',flush=True)
    print('T09_PREFLIGHT_PASS T08_MANIFEST_VERIFIED=YES TEST_OPENED=NO',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args()
    try:main(a.project_root)
    except Exception as e:print('T09_PREFLIGHT_FAIL='+str(e),file=sys.stderr);traceback.print_exc();sys.exit(2)
