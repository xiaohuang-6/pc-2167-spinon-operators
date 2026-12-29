"""Repository hygiene, Markdown math balance, header/leak/PYC checker for PC-2167."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_SUFFIXES = {".pdf", ".tex", ".bib", ".aux", ".log_raw"}
LEAK_PATTERNS = [
    r"answer_keys/",
    r"\/audit\/",
    r"PCpack-",
    r"n6-",
    r"kg_",
    r"AKIA[0-9A-Z]{16}",
    r"ghp_[0-9A-Za-z]{20,}",
    r"github_pat_[0-9A-Za-z_]{20,}",
    r"xhuang6@lbl\.gov",
    r"\/global\/homes\/",
    r"\/pscratch\/sd\/",
]


def check_math_balance(text: str, label: str) -> list[str]:
    errs: list[str] = []
    # Strip fenced code blocks first
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    # Count $$ delimiters
    dd = stripped.count("$$")
    if dd % 2 != 0:
        errs.append(f"{label}: unbalanced $$ ({dd})")
    # Remove $$...$$ blocks and inline code `...`
    no_disp = re.sub(r"\$\$.*?\$\$", "", stripped, flags=re.S)
    no_code = re.sub(r"`[^`]*`", "", no_disp)
    # Count unescaped single $
    singles = len(re.findall(r"(?<!\\)\$", no_code))
    if singles % 2 != 0:
        errs.append(f"{label}: unbalanced $ ({singles})")
    if re.search(r">\s*```math", text):
        errs.append(f"{label}: forbidden blockquote math fence (> ```math)")
    return errs


def main() -> int:
    errs: list[str] = []
    pyc_count = 0
    leak_hits = 0

    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/"):
            continue
        if p.suffix in {".pyc", ".pyo"} or "__pycache__" in rel.split("/"):
            pyc_count += 1
        if not p.is_file():
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            errs.append(f"forbidden redistributed file: {rel}")
        if rel == "scripts/check_hygiene.py":
            continue
        if p.suffix in {".py", ".md", ".sh", ".cpp", ".json", ".jsonl", ""}:
            try:
                txt = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pat in LEAK_PATTERNS:
                if re.search(pat, txt):
                    # Allow mention of forbidden terms inside README/log? Better: zero hits!
                    errs.append(f"leak pattern {pat!r} hit in {rel}")
                    leak_hits += 1
            if p.suffix == ".md":
                errs.extend(check_math_balance(txt, rel))

    print(f"PYC_COUNT={pyc_count} LEAK_HITS={leak_hits} ERRORS={len(errs)}")
    for e in errs:
        print("  ERR:", e)
    return 0 if (pyc_count == 0 and leak_hits == 0 and not errs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
