"""Repository documentation and UI copy hygiene checks (host-only, no TT device)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EM_DASH = "\u2014"

LEAKED_LOCAL_PATTERNS = (
    "/home/moritz",
    "/home/ttuser",
    "tt-quietbox",
)

# Built dynamically so this test file does not self-match.
STALE_BRAND_PATTERNS = (
    "tt-" + "microscopy",
    "tt_" + "microscopy",
    "TT_" + "MICROSCOPY",
)


def _iter_repo_text_files() -> list[Path]:
    files: list[Path] = []
    skip_dirs = {".git", ".pytest_cache", "__pycache__", ".egg-info", "build", "dist"}
    text_suffixes = {
        ".py", ".md", ".txt", ".json", ".sh", ".toml",
        ".html", ".css", ".js", ".cpp", ".hpp", ".h", ".c", ".yaml", ".yml",
    }
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part in skip_dirs or part.endswith(".egg-info") for part in p.parts):
            continue
        if p.suffix.lower() in text_suffixes:
            files.append(p)
    return files


def _iter_doc_and_ui_files() -> list[Path]:
    files: list[Path] = []
    for name in ("README.md", "AGENTS.md"):
        p = REPO_ROOT / name
        if p.is_file():
            files.append(p)
    for directory in ("docs", "skills"):
        d = REPO_ROOT / directory
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix in {".md", ".txt", ".json"}:
                    files.append(p)
    pkg = REPO_ROOT / "tt_cryo"
    if pkg.is_dir():
        for p in sorted(pkg.rglob("*.py")):
            files.append(p)
    return files


def test_no_em_dashes_in_docs_or_package() -> None:
    """Enforce zero em dashes across README, docs, skills, AGENTS.md, and package code."""
    offenders: list[str] = []
    for path in _iter_doc_and_ui_files():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if EM_DASH in line:
                rel = path.relative_to(REPO_ROOT)
                offenders.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert not offenders, "Em dashes (\\u2014) found:\n" + "\n".join(offenders)


def test_no_leaked_local_paths_in_docs() -> None:
    """Ensure local developer paths or private hostnames do not leak into public docs."""
    doc_files = [
        p
        for p in _iter_doc_and_ui_files()
        if p.suffix in {".md", ".txt"}
    ]
    offenders: list[str] = []
    for path in doc_files:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in LEAKED_LOCAL_PATTERNS:
                if pat in line:
                    rel = path.relative_to(REPO_ROOT)
                    offenders.append(f"{rel}:{lineno}: contains {pat!r}")
    assert not offenders, "Leaked local paths in docs:\n" + "\n".join(offenders)


def test_no_stale_brand_references() -> None:
    """Ensure zero stale pre-rename brand references remain anywhere in the repository."""
    offenders: list[str] = []
    for path in _iter_repo_text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in STALE_BRAND_PATTERNS:
                if pat in line:
                    rel = path.relative_to(REPO_ROOT)
                    offenders.append(f"{rel}:{lineno}: contains {pat!r}")
    assert not offenders, "Stale brand references found:\n" + "\n".join(offenders)
