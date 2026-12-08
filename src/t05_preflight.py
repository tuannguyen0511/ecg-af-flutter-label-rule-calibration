"""A03-T05 read-only pre-freeze audit. Does NOT open waveform or run any T05 analysis."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from datetime import datetime, timezone

PROJECT = "NCHU_5090_A03"
EXPECTED = {
    "T01": "379c46c355daa88efa2a8672ffe9c84eb257e5941975dff023c0c7c009ffe775",
    "T02": "cf2db7a5ec814cf52569fd84e4924473f98d91ceb65de2e243dec48aa75178c4",
    "T03": "e822ef4277bc437b63f180704cb6f05502b8f290d6b3847b83872b2502bc0706",
    "T04": "0df8f107f572e215fc89e52f49865166d1009deb1ba223c19e80bb92ebe87edb",
}
MANIFEST_ROW = re.compile(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)")
A5_MARKER = re.compile(r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:AMENDMENT\s+A5|A5\s*[:.\-–|]\s*(?:ANALYSIS|FREEZE|PRE.?REGISTERED)|(?:DIRECTOR\s+)?ADDENDUM\s+A5)\b[^\n]*$")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(folder: Path, expected: str | None = None, necessary: tuple[str, ...] = ()) -> dict[str, str]:
    folder = Path(folder)
    path = folder / "MANIFEST.sha256"
    if not path.is_file() or path.is_symlink():
        raise RuntimeError("MISSING_MANIFEST " + str(path))
    digest = sha(path)
    if expected is not None and digest != expected:
        raise RuntimeError("MANIFEST_SHA256_MISMATCH " + str(path) + " actual=" + digest + " expected=" + expected)
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        m = MANIFEST_ROW.fullmatch(line)
        if not m:
            raise RuntimeError("INVALID_MANIFEST_LINE " + str(path))
        digest, name = m.groups()
        if name in rows:
            raise RuntimeError("DUPLICATE_MANIFEST_ENTRY " + name)
        p = folder / name
        if not p.is_file() or p.is_symlink() or sha(p) != digest:
            raise RuntimeError("MANIFEST_FILE_MISMATCH " + str(p))
        rows[name] = digest
    for name in necessary:
        if name not in rows:
            raise RuntimeError("MANIFEST_REQUIRED_ENTRY_MISSING " + str(folder / name))
    if any(p.is_symlink() for p in folder.iterdir()):
        raise RuntimeError("MANIFEST_DIRECTORY_SYMLINK_DETECTED " + str(folder))
    extra_csv = {p.name for p in folder.glob("*.csv")} - set(rows)
    if extra_csv:
        raise RuntimeError("UNLISTED_CSV " + str(extra_csv))
    return rows


def extract_a5(plan_root: Path) -> list[dict[str, str]]:
    """Capture A5 sections, without inferring or reinterpreting their content."""
    results = []
    for path in sorted(plan_root.rglob("*.md")):
        if path.is_symlink():
            raise RuntimeError("PLAN_SYMLINK_BLOCKED " + str(path))
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        matches = list(A5_MARKER.finditer(raw))
        if not matches:
            continue
        for m in matches:
            # Extract from explicit A5 heading up to next explicit amendment heading,
            # otherwise keep the remaining text. It is an excerpt, not a substituted spec.
            tail = raw[m.start():]
            nxt = re.search(r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:AMENDMENT\s+A[1-9][0-9]*|ADDENDUM\s+A[1-9][0-9]*)\b", tail[m.end()-m.start():])
            if nxt:
                tail = tail[:m.end()-m.start()+nxt.start()]
            results.append({"source":str(path.relative_to(plan_root.parent)), "file_sha256":sha(path),
                            "excerpt":tail[:50000],"truncated":str(len(tail)>50000)})
    return results


def csv_schema(path: Path, required: set[str]) -> list[str]:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError("INPUT_CSV_MISSING " + str(path))
    with path.open(newline="",encoding="utf-8-sig") as f:
        header = next(csv.reader(f), [])  # HEADER ONLY. No test IDs or scores loaded.
    if len(set(header)) != len(header) or not required.issubset(set(header)):
        raise RuntimeError("INPUT_CSV_HEADER_MISMATCH " + str(path) + " header=" + repr(header))
    return header


def preflight(root: Path) -> Path:
    root = root.resolve()
    if root.name != PROJECT or not root.is_dir():
        raise RuntimeError("PROJECT_CONTEXT_MISMATCH " + str(root))
    # Never operate if T05 has already frozen or opened the test.
    for forbidden in (root/"outputs/T05/FREEZE_RECEIPT.txt",root/"outputs/T05/scores_lsas_test.csv"):
        if forbidden.exists():
            raise RuntimeError("T05_PREVIOUS_FREEZE_OR_TEST_EXISTS_NO_REOPEN " + str(forbidden))
    checked = {}
    for task, expected in EXPECTED.items():
        entries = verify_manifest(root/"outputs"/task, expected)
        checked[task] = {"manifest_sha256":expected,"files":len(entries)}
        print("T05_INPUT_MANIFEST_PASS="+task+" files="+str(len(entries)),flush=True)
    model_dir = root/"models/T04"
    model_files = verify_manifest(model_dir,necessary=("m1.json","m2.json","m3.json","m3.pt","fold18_scaler.json"))
    print("T05_MODEL_MANIFEST_PASS files="+str(len(model_files)),flush=True)
    cfg = root/"configs/t04_models.yaml"
    if not cfg.is_file() or "threshold_status: locked" not in cfg.read_text(encoding="utf-8-sig"):
        raise RuntimeError("T04_LOCKED_THRESHOLD_CONFIG_MISSING")
    paths = {
        "a4_split_manifest.csv":root/"outputs/T04/a4_split_manifest.csv",
        "scores_lsas_calibration.csv":root/"outputs/T04/scores_lsas_calibration.csv",
        "scores_lsas_audit.csv":root/"outputs/T04/scores_lsas_audit.csv",
    }
    schemas = {}
    for key,path in paths.items():
        required = ({"record_id","set_type","split_a4","batch_1","category_v2"}
                    if key=="a4_split_manifest.csv" else
                    {"record_id","M1_AF_logit","M2_AF_logit","M3_AF_logit","M3_AFLT_logit"})
        schemas[key] = csv_schema(path, required)
        print("T05_HEADER_PASS="+key+" columns="+str(len(schemas[key])),flush=True)
    a5 = extract_a5(root/"plan")
    print("T05_A5_EXPLICIT_SECTION_COUNT="+str(len(a5)),flush=True)
    for idx,item in enumerate(a5):
        print("T05_A5_SOURCE="+item["source"]+" sha256="+item["file_sha256"]+" truncated="+item["truncated"],flush=True)
    report = root/"reports/NCHU_5090_A03-T05_PRE_FREEZE_SPEC_AUDIT.md"
    body = ["# NCHU_5090_A03-T05 | PRE-FREEZE SPEC AUDIT", "",
            "STATUS: PRE_FREEZE_ONLY. TEST_OPENED=NO. TEST_WAVEFORM_READS=0.",
            "This report is not a FREEZE_RECEIPT and does not authorize test opening.", "",
            "## Verified input manifests", "", "```json",json.dumps(checked,indent=2,sort_keys=True),"```", "",
            "## Model weights SHA-256", "", "```json",json.dumps(model_files,indent=2,sort_keys=True),"```", "",
            "## Config SHA-256", "",f"`configs/t04_models.yaml`: `{sha(cfg)}`","",
            "## Input CSV headers only (no row access)","","```json",json.dumps(schemas,indent=2,sort_keys=True),"```","",
            "## A5 source excerpts (verbatim; not validated as complete specification)",""]
    if a5:
        for item in a5:
            body += [f"### `{item['source']}` (SHA-256 {item['file_sha256']})","",
                     "```text",item["excerpt"],"```","",f"TRUNCATED={item['truncated']}",""]
    else:
        body += ["NO EXPLICIT A5 HEADING LOCATED. Full Amendment A5 is required before implementation.",""]
    body += ["## Execution boundary","","- No T05 analysis code or config has been frozen.",
             "- No LSAS test ECG, header, label row, model input, or test score was opened.",
             "- No model training, inference, or new threshold selection performed.",
             "- The next step requires review of the complete, approved A5 analysis specification.",""]
    report.parent.mkdir(exist_ok=True,parents=True)
    content=("\n".join(body)).encode("utf-8")
    if report.exists():
        if sha(report)!=hashlib.sha256(content).hexdigest():
            raise RuntimeError("PRE_FREEZE_REPORT_EXISTS_WITH_DIFFERENT_CONTENT_NO_OVERWRITE")
    else:
        with report.open("xb") as f:f.write(content)
    print("T05_PRE_FREEZE_REPORT="+str(report),flush=True)
    print("T05_PRE_FREEZE_REPORT_SHA256="+sha(report),flush=True)
    print("T05_TEST_OPENED=NO T05_TEST_WAVEFORM_READS=0",flush=True)
    print("T05_PREFLIGHT_ONLY_PASS",flush=True)
    return report

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",required=True)
    args=ap.parse_args()
    try:
        preflight(Path(args.project_root))
    except Exception as e:
        print("T05_PRE_FREEZE_BLOCKED="+type(e).__name__+": "+str(e),file=sys.stderr,flush=True)
        sys.exit(2)
