#!/usr/bin/env python3
"""
remove_tier4.py
===============

Moves the audio and text files listed in one or more *_tier4_paths.txt
files produced by calculate_tier.py to a separate destination directory,
preserving the same relative path structure.

Each line in the paths file is a relative path (e.g. data/es_audio/1234/1234_0001.wav).
Pass --root to specify the base directory those relative paths are anchored to.
Pass --dest to specify the destination root where files will be moved.

Usage
-----
  # Single segment
  python remove_tier4.py \
      --paths /path/to/output/segment_01_tier4_paths.txt \
      --root  /path/to/Final_data/ \
      --dest  /path/to/Final_data_tier4/

  # All segments at once
  python remove_tier4.py \
      --paths /path/to/output/*_tier4_paths.txt \
      --root  /path/to/Final_data/ \
      --dest  /path/to/Final_data_tier4/

  # Dry run (print what would be moved, move nothing)
  python remove_tier4.py \
      --paths /path/to/output/*_tier4_paths.txt \
      --root  /path/to/Final_data/ \
      --dest  /path/to/Final_data_tier4/ \
      --dry-run
"""

from __future__ import annotations
import argparse
import shutil
from pathlib import Path


def load_paths(paths_files: list[str]) -> list[str]:
    """Read all relative paths from one or more _tier4_paths.txt files."""
    rel_paths = []
    for pf in paths_files:
        lines = Path(pf).read_text(encoding="utf-8").splitlines()
        lines = [l.strip() for l in lines if l.strip()]
        print(f"  {pf}: {len(lines):,} paths")
        rel_paths.extend(lines)
    return rel_paths


def remove_files(rel_paths: list[str], root: Path, dest: Path,
                 dry_run: bool = False) -> None:
    moved     = 0
    missing   = 0
    errors    = 0
    seen: set[str] = set()

    for rel in rel_paths:
        if rel in seen:
            continue
        seen.add(rel)

        src = root / rel
        if not src.exists():
            missing += 1
            continue

        dst = dest / rel

        if dry_run:
            print(f"  [DRY RUN] would move: {src}")
            print(f"                    to: {dst}")
            moved += 1
        else:
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                moved += 1
            except OSError as e:
                print(f"  ERROR moving {src}: {e}")
                errors += 1

    print(f"\n{'DRY RUN — ' if dry_run else ''}Results:")
    print(f"  Moved:          {moved:,}")
    print(f"  Already missing:{missing:,}")
    print(f"  Errors:         {errors:,}")
    print(f"  Total unique:   {len(seen):,}")

    if not dry_run and moved > 0:
        # Remove empty speaker directories in source
        removed_dirs = 0
        dirs_seen: set[Path] = set()
        for rel in seen:
            d = (root / rel).parent
            dirs_seen.add(d)
        for d in sorted(dirs_seen):
            if d.exists() and not any(d.iterdir()):
                try:
                    d.rmdir()
                    removed_dirs += 1
                except OSError:
                    pass
        if removed_dirs:
            print(f"  Empty source dirs removed: {removed_dirs:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="+", required=True,
                    help="One or more *_tier4_paths.txt files from calculate_tier.py")
    ap.add_argument("--root", required=True,
                    help="Root directory that relative paths in the txt file are anchored to")
    ap.add_argument("--dest", required=True,
                    help="Destination root directory to move files into (same relative structure)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print files that would be moved without actually moving them")
    args = ap.parse_args()

    root = Path(args.root)
    dest = Path(args.dest)

    if not root.is_dir():
        ap.error(f"--root is not a directory: {args.root}")

    print(f"Loading tier4 path lists...")
    rel_paths = load_paths(args.paths)
    print(f"Total paths loaded: {len(rel_paths):,} (may include duplicates across segments)\n")

    if not rel_paths:
        print("No paths found — nothing to do.")
        return

    if args.dry_run:
        print("DRY RUN — no files will be moved.\n")
    else:
        print(f"About to move up to {len(rel_paths):,} files:")
        print(f"  FROM: {root}")
        print(f"  TO:   {dest}\n")
        answer = input("Type 'yes' to confirm: ").strip().lower()
        if answer != "yes":
            print("Aborted.")
            return

    remove_files(rel_paths, root, dest, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
