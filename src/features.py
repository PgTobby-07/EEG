"""
Leakage-free EEG feature extraction for OpenNeuro ds004504.

Every feature is computed strictly within a single non-overlapping 4-second
epoch of a single subject. No cross-epoch or cross-subject statistics
(such as global z-scoring or PCA) are computed here.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from typing import Any

import numpy as np
from scipy.signal import welch

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
OUTPUTS_DIR = ROOT / "outputs"

CANONICAL_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
]

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

REGIONS = {
    "frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["C3", "Cz", "C4"],
    "temporal": ["T3", "T4", "T5", "T6"],
    "parietal": ["P3", "Pz", "P4"],
    "occipital": ["O1", "O2"],
}

HOMOLOGOUS_PAIRS = [
    ("Fp1", "Fp2"), ("F7", "F8"), ("F3", "F4"),
    ("T3", "T4"), ("C3", "C4"), ("T5", "T6"),
    ("P3", "P4"), ("O1", "O2"),
]

EPS = 1e-12


def is_git_annex_pointer(path: pathlib.Path) -> bool:
    if not path.exists() or path.stat().st_size < 4096:
        return True
    return False


def compute_epoch_features(
    epoch_uv: np.ndarray,
    sfreq: float,
    ch_names: list[str],
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """
    Compute interpretable spectral, complexity, and connectivity features
    for one epoch of shape (n_channels, n_times).

    Returns:
        feat_vec: 1D feature vector
        feat_names: matching list of feature names
        freqs_sub: frequency grid in [0.5, 45] Hz
        rel_psd_grid: normalized PSD (n_channels, len(freqs_sub))
    """
    n_ch = epoch_uv.shape[0]
    nperseg = min(int(2.0 * sfreq), epoch_uv.shape[1])
    freqs, psd = welch(epoch_uv, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)

    mask_total = (freqs >= 0.5) & (freqs <= 45.0)
    freqs_sub = freqs[mask_total]
    psd_sub = np.maximum(psd[:, mask_total], EPS)
    total_power = np.trapezoid(psd_sub, freqs_sub, axis=-1) + EPS
    rel_psd_grid = psd_sub / total_power[:, None]

    feats: list[float] = []
    names: list[str] = []

    # 1. Per-channel relative & log-absolute band powers
    rel_band_map: dict[str, np.ndarray] = {}
    abs_band_map: dict[str, np.ndarray] = {}
    for band_name, (f_lo, f_hi) in BANDS.items():
        b_mask = (freqs >= f_lo) & (freqs < f_hi)
        abs_bp = np.trapezoid(psd[:, b_mask], freqs[b_mask], axis=-1) + EPS
        rel_bp = abs_bp / total_power
        abs_band_map[band_name] = abs_bp
        rel_band_map[band_name] = rel_bp
        for idx, ch in enumerate(ch_names):
            feats.append(float(rel_bp[idx]))
            names.append(f"rel_{band_name}_{ch}")
            feats.append(float(np.log10(abs_bp[idx])))
            names.append(f"log_abs_{band_name}_{ch}")

    # 2. Clinical spectral ratios, peak alpha frequency, spectral entropy per channel
    theta_alpha = rel_band_map["theta"] / (rel_band_map["alpha"] + EPS)
    slowing = (rel_band_map["delta"] + rel_band_map["theta"]) / (
        rel_band_map["alpha"] + rel_band_map["beta"] + EPS
    )

    alpha_search_mask = (freqs_sub >= 6.0) & (freqs_sub <= 13.0)
    alpha_freqs = freqs_sub[alpha_search_mask]
    paf_idx = np.argmax(rel_psd_grid[:, alpha_search_mask], axis=-1)
    paf = alpha_freqs[paf_idx]

    psd_prob = rel_psd_grid / (np.sum(rel_psd_grid, axis=-1, keepdims=True) + EPS)
    spec_ent = -np.sum(psd_prob * np.log2(psd_prob + EPS), axis=-1) / np.log2(psd_prob.shape[-1])

    for idx, ch in enumerate(ch_names):
        feats.extend([
            float(theta_alpha[idx]),
            float(slowing[idx]),
            float(paf[idx]),
            float(spec_ent[idx]),
        ])
        names.extend([
            f"theta_alpha_{ch}",
            f"slowing_ratio_{ch}",
            f"paf_{ch}",
            f"spec_entropy_{ch}",
        ])

    # 3. Hjorth parameters (Activity, Mobility, Complexity) per channel
    d1 = np.diff(epoch_uv, axis=-1) * sfreq
    d2 = np.diff(d1, axis=-1) * sfreq
    var0 = np.var(epoch_uv, axis=-1) + EPS
    var1 = np.var(d1, axis=-1) + EPS
    var2 = np.var(d2, axis=-1) + EPS
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / (mobility + EPS)
    log_act = np.log10(var0)

    for idx, ch in enumerate(ch_names):
        feats.extend([float(log_act[idx]), float(mobility[idx]), float(complexity[idx])])
        names.extend([f"hjorth_log_act_{ch}", f"hjorth_mob_{ch}", f"hjorth_comp_{ch}"])

    # 4. Regional summaries & spatial asymmetries
    ch_to_idx = {ch: i for i, ch in enumerate(ch_names)}
    region_alpha: dict[str, float] = {}
    for reg_name, reg_chs in REGIONS.items():
        idxs = [ch_to_idx[c] for c in reg_chs if c in ch_to_idx]
        for band_name in BANDS:
            val = float(np.mean(rel_band_map[band_name][idxs]))
            feats.append(val)
            names.append(f"reg_{reg_name}_rel_{band_name}")
            if band_name == "alpha":
                region_alpha[reg_name] = val
        feats.append(float(np.mean(slowing[idxs])))
        names.append(f"reg_{reg_name}_slowing")

    post_ant_alpha = region_alpha["occipital"] / (region_alpha["frontal"] + EPS)
    feats.append(float(post_ant_alpha))
    names.append("posterior_anterior_alpha_ratio")

    # 5. Homologous inter-hemispheric Pearson correlation & alpha asymmetry
    corr_mat = np.corrcoef(epoch_uv)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    for left_ch, right_ch in HOMOLOGOUS_PAIRS:
        if left_ch in ch_to_idx and right_ch in ch_to_idx:
            li, ri = ch_to_idx[left_ch], ch_to_idx[right_ch]
            feats.append(float(corr_mat[li, ri]))
            names.append(f"corr_{left_ch}_{right_ch}")
            asym = float(np.log10(abs_band_map["alpha"][ri]) - np.log10(abs_band_map["alpha"][li]))
            feats.append(asym)
            names.append(f"alpha_asym_{left_ch}_{right_ch}")

    # Global mean slowing & alpha
    feats.append(float(np.mean(slowing)))
    names.append("global_slowing_ratio")
    feats.append(float(np.mean(rel_band_map["alpha"])))
    names.append("global_rel_alpha")
    feats.append(float(np.mean(paf)))
    names.append("global_paf_hz")
    feats.append(float(np.mean(spec_ent)))
    names.append("global_spec_entropy")

    assert len(feats) == len(names) and n_ch == len(ch_names)
    return np.asarray(feats, dtype=np.float32), names, freqs_sub, rel_psd_grid


def extract_dataset_features(
    epoch_sec: float = 4.0,
    max_epochs_per_subject: int = 120,
    use_raw: bool = False,
) -> None:
    import mne

    mne.set_log_level("WARNING")

    participants_path = DATASET_DIR / "participants.tsv"
    with participants_path.open("r", encoding="utf-8") as f:
        participants = list(csv.DictReader(f, delimiter="\t"))

    all_X: list[np.ndarray] = []
    all_y: list[str] = []
    all_groups: list[str] = []
    all_epoch_idx: list[int] = []
    feature_names: list[str] | None = None

    subj_psds: dict[str, list[np.ndarray]] = {"A": [], "F": [], "C": []}
    subj_band_maps: dict[str, dict[str, list[np.ndarray]]] = {
        g: {b: [] for b in list(BANDS.keys()) + ["slowing"]} for g in ["A", "F", "C"]
    }
    sample_traces: dict[str, dict[str, Any]] = {}
    freqs_ref: np.ndarray | None = None

    skipped_subjects: list[str] = []

    for row in participants:
        pid = row["participant_id"].strip()
        group = row["Group"].strip()
        set_path = (
            DATASET_DIR / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"
            if use_raw
            else DATASET_DIR / "derivatives" / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"
        )
        if is_git_annex_pointer(set_path):
            skipped_subjects.append(pid)
            continue

        raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="WARNING")
        available = [c for c in CANONICAL_CHANNELS if c in raw.ch_names]
        raw.pick(available)
        raw.reorder_channels(available)

        sfreq = float(raw.info["sfreq"])
        data_uv = raw.get_data() * 1e6  # Volts -> microvolts
        win_samples = int(round(epoch_sec * sfreq))
        n_total_epochs = data_uv.shape[1] // win_samples

        subj_feats: list[np.ndarray] = []
        subj_rel_psds: list[np.ndarray] = []
        kept_idx = 0

        for ep_i in range(n_total_epochs):
            if kept_idx >= max_epochs_per_subject:
                break
            start = ep_i * win_samples
            seg = data_uv[:, start : start + win_samples]

            # Basic quality guard: skip dead/flat or extreme spike segments
            ptp = np.ptp(seg, axis=-1)
            if np.any(np.std(seg, axis=-1) < 1e-6) or np.max(ptp) > 600.0:
                continue

            vec, names, freqs_sub, rel_psd_grid = compute_epoch_features(seg, sfreq, available)
            if feature_names is None:
                feature_names = names
                freqs_ref = freqs_sub

            subj_feats.append(vec)
            subj_rel_psds.append(rel_psd_grid)
            all_X.append(vec)
            all_y.append(group)
            all_groups.append(pid)
            all_epoch_idx.append(kept_idx)

            # Save one clean 4-second snippet (downsampled by 4 -> 125 Hz) per group for dashboard viewer
            if group not in sample_traces and kept_idx == 2:
                ds_step = max(1, int(round(sfreq / 125.0)))
                ds_seg = seg[:, ::ds_step]
                sample_traces[group] = {
                    "participant_id": pid,
                    "group": group,
                    "sfreq_hz": round(sfreq / ds_step, 1),
                    "channels": available,
                    "times_s": [round(t / (sfreq / ds_step), 3) for t in range(ds_seg.shape[1])],
                    "signals_uv": [[round(float(v), 2) for v in ch_row] for ch_row in ds_seg],
                }
            kept_idx += 1

        if not subj_feats:
            skipped_subjects.append(pid)
            continue

        # Subject-level spectral summaries (equal weight per subject in group averages)
        mean_subj_psd = np.mean(np.stack(subj_rel_psds, axis=0), axis=0)  # (19, n_freqs)
        subj_psds[group].append(np.mean(mean_subj_psd, axis=0))

        # Extract per-channel band averages from feature vector for scalp topomaps
        feat_arr = np.stack(subj_feats, axis=0)
        mean_feat = np.mean(feat_arr, axis=0)
        name_to_pos = {n: i for i, n in enumerate(feature_names or [])}
        for b in BANDS:
            vals = np.array([mean_feat[name_to_pos[f"rel_{b}_{c}"]] for c in available])
            subj_band_maps[group][b].append(vals)
        slow_vals = np.array([mean_feat[name_to_pos[f"slowing_ratio_{c}"]] for c in available])
        subj_band_maps[group]["slowing"].append(slow_vals)

        print(f"Processed {pid} ({group}): {kept_idx} clean {epoch_sec}s epochs")

    if not all_X:
        raise RuntimeError(
            "No valid .set EEG binaries were found! Run `uv run python src/download_data.py` first."
        )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    X_arr = np.stack(all_X, axis=0)
    y_arr = np.asarray(all_y)
    groups_arr = np.asarray(all_groups)
    epoch_arr = np.asarray(all_epoch_idx, dtype=np.int32)
    fnames_arr = np.asarray(feature_names)

    np.savez_compressed(
        OUTPUTS_DIR / "eeg_features.npz",
        X=X_arr,
        y=y_arr,
        groups=groups_arr,
        epoch_idx=epoch_arr,
        feature_names=fnames_arr,
    )

    # Export dashboard EEG spectral + topographic + trace summaries
    psd_summary = {"freqs_hz": [round(float(f), 2) for f in freqs_ref], "groups": {}}
    topo_summary: dict[str, Any] = {"channels": CANONICAL_CHANNELS, "groups": {}}
    for g in ["A", "F", "C"]:
        if subj_psds[g]:
            mat = np.stack(subj_psds[g], axis=0)
            psd_summary["groups"][g] = {
                "n_subjects": int(mat.shape[0]),
                "mean_rel_psd": [round(float(v), 6) for v in np.mean(mat, axis=0)],
                "sd_rel_psd": [round(float(v), 6) for v in np.std(mat, axis=0)],
            }
            topo_summary["groups"][g] = {
                band: [round(float(v), 4) for v in np.mean(np.stack(subj_band_maps[g][band], axis=0), axis=0)]
                for band in subj_band_maps[g]
            }

    viz_summary = {
        "epoch_sec": epoch_sec,
        "total_epochs": int(X_arr.shape[0]),
        "total_features": int(X_arr.shape[1]),
        "total_subjects_processed": int(len(np.unique(groups_arr))),
        "skipped_subjects": skipped_subjects,
        "psd_curves": psd_summary,
        "topomaps": topo_summary,
        "sample_traces": sample_traces,
    }
    (OUTPUTS_DIR / "viz_eeg_summary.json").write_text(json.dumps(viz_summary, indent=2), encoding="utf-8")
    print(f"Saved {X_arr.shape[0]} epochs x {X_arr.shape[1]} features across {len(np.unique(groups_arr))} subjects.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract leakage-free EEG features from ds004504.")
    parser.add_argument("--epoch-sec", type=float, default=4.0, help="Non-overlapping epoch length in seconds.")
    parser.add_argument("--max-epochs", type=int, default=120, help="Max epochs per subject to keep runtime balanced.")
    parser.add_argument("--use-raw", action="store_true", help="Use raw sub-XXX .set instead of derivatives.")
    args = parser.parse_args()
    extract_dataset_features(epoch_sec=args.epoch_sec, max_epochs_per_subject=args.max_epochs, use_raw=args.use_raw)


if __name__ == "__main__":
    main()
