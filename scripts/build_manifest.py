"""Deterministic SHA-256 manifest builder and verifier for PC-2167."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_TOP = {"manifest.json", ".git"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".o"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        top = rel.split("/")[0]
        if top in EXCLUDE_TOP:
            continue
        if p.suffix in EXCLUDE_SUFFIX or "__pycache__" in rel.split("/"):
            continue
        if p.name == "cross_check" and rel == "cpp/cross_check":
            continue
        entries[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return entries


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    mpath = ROOT / "manifest.json"
    if mode == "build":
        entries = collect_files()
        data = {
            "schema": "pc-manifest/1",
            "problem": "PC-2167",
            "file_count": len(entries),
            "files": entries,
        }
        mpath.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"MANIFEST_BUILT files={len(entries)}")
        return 0
    if mode == "verify":
        data = json.loads(mpath.read_text(encoding="utf-8"))
        expected = data["files"]
        actual = collect_files()
        if set(expected.keys()) != set(actual.keys()):
            missing = sorted(set(expected.keys()) - set(actual.keys()))
            extra = sorted(set(actual.keys()) - set(expected.keys()))
            print(f"MANIFEST_FAIL missing={missing} extra={extra}")
            return 1
        mismatches = [k for k in sorted(expected) if expected[k] != actual[k]]
        if mismatches:
            print(f"MANIFEST_FAIL mismatches={mismatches}")
            return 1
        print(f"MANIFEST_OK files={len(expected)}")
        return 0
    raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    raise SystemExit(main())
