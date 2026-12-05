"""Fallback for vast.ai: pack the project as dist/TraceGuard_vast.zip (top folder TraceGuard/). Normally you drag the
whole project folder into JupyterLab instead (VAST.md section 7); use this only if that Jupyter cannot upload folders.

    python scripts/make_vast_zip.py

Skips caches, run outputs and the dist folder itself. Re-run after changing any file you want on the instance.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"dist", "__pycache__", ".pytest_cache", "runs", "data", "report", "labeling", ".git"}
SKIP_FILES = {"judge_server.log", "judge_server.pid"}

out = ROOT / "dist" / "TraceGuard_vast.zip"
out.parent.mkdir(exist_ok=True)
count = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if path.is_dir() or SKIP_DIRS & set(rel.parts) or path.name in SKIP_FILES or path.suffix == ".pyc" \
                or path.name.endswith(".egg-info") or any(p.endswith(".egg-info") for p in rel.parts):
            continue
        zf.write(path, Path("TraceGuard") / rel)
        count += 1
print(f"{out} ({count} files, {out.stat().st_size / 1024:.0f} KB)")
