"""
Download the actual binary EEGLAB .set recordings for OpenNeuro ds004504.

Why this script is needed:
In DataLad / git-annex clones without `.git/annex/objects`, `.set` files are
only ~209-byte text pointer stubs. This script detects pointer stubs, removes
only broken stubs (never valid binary files), and downloads the real .set
recordings from OpenNeuro (preprocessed `derivatives/` by default).
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"


def is_git_annex_pointer(path: pathlib.Path) -> bool:
    if not path.exists():
        return True
    if path.stat().st_size < 4096:
        try:
            return ".git/annex/objects" in path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return True
    return False


def find_missing_or_stub_sets(include_raw: bool = False) -> list[pathlib.Path]:
    participants_path = DATASET_DIR / "participants.tsv"
    with participants_path.open("r", encoding="utf-8") as f:
        pids = [row["participant_id"].strip() for row in csv.DictReader(f, delimiter="\t")]

    targets: list[pathlib.Path] = []
    for pid in pids:
        deriv = DATASET_DIR / "derivatives" / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"
        if is_git_annex_pointer(deriv):
            targets.append(deriv)
        if include_raw:
            raw = DATASET_DIR / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"
            if is_git_annex_pointer(raw):
                targets.append(raw)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ds004504 EEGLAB .set binaries from OpenNeuro.")
    parser.add_argument("--include-raw", action="store_true", help="Also download unprocessed sub-XXX .set files (~2 GB extra).")
    parser.add_argument("--check-only", action="store_true", help="Only report how many .set binaries are missing/stubs.")
    args = parser.parse_args()

    missing = find_missing_or_stub_sets(include_raw=args.include_raw)
    if not missing:
        print("All requested .set binary files are already present on disk.")
        return

    print(f"Found {len(missing)} missing or git-annex pointer .set files.")
    if args.check_only:
        sys.exit(1)

    try:
        import openneuro
    except ImportError:
        print("ERROR: openneuro-py is not installed. Run `uv sync` first.", file=sys.stderr)
        sys.exit(1)

    # Remove 209-byte git-annex pointer stubs so openneuro-py does not skip them as 'existing'.
    removed = 0
    for path in missing:
        if path.exists() and is_git_annex_pointer(path):
            path.unlink()
            removed += 1
    if removed:
        print(f"Removed {removed} broken git-annex pointer stubs prior to download.")

    include_patterns = ["derivatives/sub-*/eeg/*.set"]
    if args.include_raw:
        include_patterns.append("sub-*/eeg/*.set")

    print("Downloading ds004504 from OpenNeuro (this may take a few minutes, ~2 GB for derivatives)...")
    openneuro.download(
        dataset="ds004504",
        target_dir=str(DATASET_DIR),
        include=include_patterns,
        verify_hash=False,
    )

    still_missing = find_missing_or_stub_sets(include_raw=args.include_raw)
    if still_missing:
        print(f"WARNING: {len(still_missing)} files are still missing. Re-run this script to resume.", file=sys.stderr)
        sys.exit(1)

    print("Download complete! Refreshing cohort metadata status...")
    from build_dashboard_data import main as refresh_metadata
    refresh_metadata()


if __name__ == "__main__":
    main()
