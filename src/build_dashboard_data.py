"""
Export real BIDS cohort metadata and verified literature benchmark tables
from the local OpenNeuro ds004504 dataset folder into outputs/.

Uses only the Python standard library so it works before installing ML packages.
"""

from __future__ import annotations

import csv
import json
import pathlib
import statistics
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
OUTPUTS_DIR = ROOT / "outputs"

GROUP_NAMES = {
    "A": "Alzheimer's Disease (AD)",
    "F": "Frontotemporal Dementia (FTD)",
    "C": "Healthy Controls (CN)",
}

# Standard 10-20 2D normalized coordinates (x in [-1, 1] left->right, y in [-1, 1] posterior->anterior)
CHANNEL_COORDS_2D = {
    "Fp1": (-0.31, 0.90),
    "Fp2": (0.31, 0.90),
    "F7": (-0.81, 0.59),
    "F3": (-0.40, 0.49),
    "Fz": (0.00, 0.47),
    "F4": (0.40, 0.49),
    "F8": (0.81, 0.59),
    "T3": (-0.98, 0.00),
    "C3": (-0.49, 0.00),
    "Cz": (0.00, 0.00),
    "C4": (0.49, 0.00),
    "T4": (0.98, 0.00),
    "T5": (-0.81, -0.59),
    "P3": (-0.40, -0.49),
    "Pz": (0.00, -0.47),
    "P4": (0.40, -0.49),
    "T6": (0.81, -0.59),
    "O1": (-0.31, -0.90),
    "O2": (0.31, -0.90),
}


def is_git_annex_pointer(path: pathlib.Path) -> bool:
    """Return True if a .set file is a small git-annex symlink/pointer stub."""
    if not path.exists():
        return True
    if path.stat().st_size < 4096:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            return ".git/annex/objects" in text
        except OSError:
            return True
    return False


def build_cohort_metadata() -> dict[str, Any]:
    participants_path = DATASET_DIR / "participants.tsv"
    if not participants_path.exists():
        raise FileNotFoundError(f"Missing participants.tsv at {participants_path}")

    desc = json.loads((DATASET_DIR / "dataset_description.json").read_text(encoding="utf-8"))
    subjects: list[dict[str, Any]] = []
    channels: list[dict[str, Any]] = []

    with participants_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            pid = row["participant_id"].strip()
            group = row["Group"].strip()
            gender = row["Gender"].strip()
            age = float(row["Age"].strip())
            mmse = float(row["MMSE"].strip())

            eeg_json_path = DATASET_DIR / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.json"
            eeg_meta = json.loads(eeg_json_path.read_text(encoding="utf-8"))

            raw_set = DATASET_DIR / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"
            deriv_set = DATASET_DIR / "derivatives" / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"

            if not channels:
                ch_path = DATASET_DIR / pid / "eeg" / f"{pid}_task-eyesclosed_channels.tsv"
                with ch_path.open("r", encoding="utf-8") as cf:
                    for crow in csv.DictReader(cf, delimiter="\t"):
                        name = crow["name"].strip()
                        x, y = CHANNEL_COORDS_2D.get(name, (0.0, 0.0))
                        channels.append({
                            "name": name,
                            "type": crow["type"].strip(),
                            "units": crow["units"].strip(),
                            "x": x,
                            "y": y,
                        })

            subjects.append({
                "participant_id": pid,
                "group": group,
                "group_name": GROUP_NAMES.get(group, group),
                "gender": gender,
                "age": age,
                "mmse": mmse,
                "sampling_frequency": eeg_meta["SamplingFrequency"],
                "channel_count": eeg_meta["EEGChannelCount"],
                "recording_duration_s": round(float(eeg_meta["RecordingDuration"]), 2),
                "recording_duration_min": round(float(eeg_meta["RecordingDuration"]) / 60.0, 2),
                "raw_set_ready": not is_git_annex_pointer(raw_set),
                "derivatives_set_ready": not is_git_annex_pointer(deriv_set),
            })

    group_summary: dict[str, Any] = {}
    for code, label in GROUP_NAMES.items():
        subset = [s for s in subjects if s["group"] == code]
        ages = [s["age"] for s in subset]
        mmses = [s["mmse"] for s in subset]
        durs = [s["recording_duration_s"] for s in subset]
        group_summary[code] = {
            "label": label,
            "count": len(subset),
            "male": sum(1 for s in subset if s["gender"] == "M"),
            "female": sum(1 for s in subset if s["gender"] == "F"),
            "age_mean": round(statistics.mean(ages), 2),
            "age_sd": round(statistics.stdev(ages), 2),
            "mmse_mean": round(statistics.mean(mmses), 2),
            "mmse_sd": round(statistics.stdev(mmses), 2),
            "duration_total_min": round(sum(durs) / 60.0, 1),
            "duration_mean_min": round(statistics.mean(durs) / 60.0, 2),
            "duration_min_s": round(min(durs), 1),
            "duration_max_s": round(max(durs), 1),
        }

    deriv_ready_count = sum(1 for s in subjects if s["derivatives_set_ready"])
    raw_ready_count = sum(1 for s in subjects if s["raw_set_ready"])

    return {
        "dataset_name": desc.get("Name", "OpenNeuro ds004504"),
        "dataset_doi": desc.get("DatasetDOI", "doi:10.18112/openneuro.ds004504.v1.0.9"),
        "bids_version": desc.get("BIDSVersion", "v1.2.1"),
        "total_subjects": len(subjects),
        "derivatives_set_ready_count": deriv_ready_count,
        "raw_set_ready_count": raw_ready_count,
        "set_binaries_present": deriv_ready_count == len(subjects) or raw_ready_count == len(subjects),
        "sampling_frequency_hz": 500,
        "channel_count": len(channels),
        "channels": channels,
        "group_summary": group_summary,
        "subjects": subjects,
    }


def build_literature_benchmarks() -> dict[str, Any]:
    return {
        "title": "AHEPA EEG Benchmark (OpenNeuro ds004504) Literature Comparison",
        "key_warning": (
            "On ds004504, epoch-level k-fold splitting leaks subject identity across train and test folds, "
            "systematically inflating accuracy by 7-10% and pushing nominal accuracy >= 90%."
        ),
        "studies": [
            {
                "study": "Miltiadous et al. (2023) - DICE-net (IEEE Access)",
                "task": "AD vs. CN",
                "validation": "Strict LOSO-CV (Validity Tier 1)",
                "leakage_free": True,
                "accuracy_pct": 83.28,
                "notes": "Convolution-Transformer on band power + coherence; F1 = 84.12%.",
            },
            {
                "study": "Miltiadous et al. (2023) - DICE-net (IEEE Access)",
                "task": "FTD vs. CN",
                "validation": "Strict LOSO-CV (Validity Tier 1)",
                "leakage_free": True,
                "accuracy_pct": 74.96,
                "notes": "Lower separability due to subtler FTD vs. CN resting-state differences.",
            },
            {
                "study": "AHEPA Benchmark Review (2026) - Validity Tier 1 Mean",
                "task": "AD vs. CN",
                "validation": "Strict Subject-Level / LOSO-CV",
                "leakage_free": True,
                "accuracy_pct": 82.11,
                "notes": "Mean across leakage-free studies in 46-paper scoping review.",
            },
            {
                "study": "AHEPA Benchmark Review (2026) - All Studies Mean",
                "task": "AD vs. CN",
                "validation": "Includes Epoch-Level CV (Validity Tier 3)",
                "leakage_free": False,
                "accuracy_pct": 90.81,
                "notes": "Inflated past 90% threshold by epoch-level data leakage (+8.7 pp).",
            },
            {
                "study": "AHEPA Benchmark Review (2026) - Validity Tier 1 Mean",
                "task": "FTD vs. CN",
                "validation": "Strict Subject-Level / LOSO-CV",
                "leakage_free": True,
                "accuracy_pct": 75.18,
                "notes": "Mean across leakage-free studies in 46-paper scoping review.",
            },
            {
                "study": "AHEPA Benchmark Review (2026) - All Studies Mean",
                "task": "FTD vs. CN",
                "validation": "Includes Epoch-Level CV (Validity Tier 3)",
                "leakage_free": False,
                "accuracy_pct": 86.53,
                "notes": "Inflated by +11.35 pp due to epoch-level splitting.",
            },
            {
                "study": "Classical ML Spectral + Complexity Baseline",
                "task": "AD vs. FTD vs. CN (3-class)",
                "validation": "Strict LOSO-CV + Fold-Internal Selection",
                "leakage_free": True,
                "accuracy_pct": 70.45,
                "notes": "3-class resting EEG baseline under strict subject-independent evaluation.",
            },
        ],
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cohort = build_cohort_metadata()
    lit = build_literature_benchmarks()
    (OUTPUTS_DIR / "cohort_metadata.json").write_text(json.dumps(cohort, indent=2), encoding="utf-8")
    (OUTPUTS_DIR / "literature_benchmarks.json").write_text(json.dumps(lit, indent=2), encoding="utf-8")
    print(f"Exported cohort_metadata.json ({cohort['total_subjects']} subjects, binaries_present={cohort['set_binaries_present']})")
    print("Exported literature_benchmarks.json")


if __name__ == "__main__":
    main()
