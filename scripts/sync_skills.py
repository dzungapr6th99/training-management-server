"""Mirror the shared agent skills into Claude Code's folder.

`.agents/skills/` is the single source of truth: Codex and Gemini CLI read it directly. Claude Code only reads
`.claude/skills/`, so that folder is a copy. Edit skills in `.agents/skills/`, then run:

    python scripts/sync_skills.py           # copy .agents/skills -> .claude/skills (adds, updates, removes)
    python scripts/sync_skills.py --check   # exit 1 if the two folders differ (pre-commit hook)

Stdlib only. A copy (not a symlink) because git on Windows checks symlinks out as plain text files.
"""

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / ".agents" / "skills"
DST = REPO / ".claude" / "skills"


def differences(src: Path, dst: Path) -> list[str]:
    """Relative paths that are missing, extra or different in `dst` compared with `src`."""
    out: list[str] = []
    cmp = filecmp.dircmp(src, dst)
    out += [f"missing  {(dst / n).relative_to(REPO).as_posix()}" for n in cmp.left_only]
    out += [f"extra    {(dst / n).relative_to(REPO).as_posix()}" for n in cmp.right_only]
    for name in cmp.common_files:
        if not filecmp.cmp(src / name, dst / name, shallow=False):
            out.append(f"differs  {(dst / name).relative_to(REPO).as_posix()}")
    out += [f"type     {(dst / n).relative_to(REPO).as_posix()}" for n in cmp.common_funny]
    for name in cmp.common_dirs:
        out += differences(src / name, dst / name)
    return out


def sync() -> int:
    """Make DST an exact copy of SRC. Returns the number of changed paths."""
    diffs = differences(SRC, DST) if DST.is_dir() else ["missing  .claude/skills"]
    if not diffs:
        return 0
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    return len(diffs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only report; exit 1 when .claude/skills is out of date")
    args = ap.parse_args()
    if not SRC.is_dir():
        print(f"[sync_skills] {SRC} not found", file=sys.stderr)
        return 1
    if args.check:
        diffs = differences(SRC, DST) if DST.is_dir() else ["missing  .claude/skills"]
        for d in diffs:
            print(f"[sync_skills] {d}")
        if diffs:
            print("[sync_skills] .claude/skills is out of date: run  python scripts/sync_skills.py", file=sys.stderr)
            return 1
        return 0
    n = sync()
    print(f"[sync_skills] .claude/skills {'updated (' + str(n) + ' changes)' if n else 'already up to date'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
