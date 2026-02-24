"""
run_pipeline.py
----------------
Run the full voice-based stress detection pipeline locally
(without needing Jupyter or Colab).

Usage
-----
    python run_pipeline.py                      # synthetic data (default)
    python run_pipeline.py --dataset /path/to/audio   # real dataset
    python run_pipeline.py --n 50               # 50 samples per class

Output
------
    outputs/plot_waveforms.png
    outputs/plot_spectrograms.png
    outputs/plot_mfcc_trajectories.png
    outputs/plot_mfcc_variance.png
    outputs/plot_feature_comparison.png
    outputs/plot_confusion_matrices.png
    outputs/plot_feature_importance.png
"""

import argparse
import os
import numpy as np

from src.synthesis import generate_dataset
from src.features import load_audio, extract_features, batch_extract
from src.models import prepare_data, train_all, print_results, best_model, feature_importance
from src.visualize import (
    plot_waveforms, plot_spectrograms, plot_mfcc_trajectories,
    plot_mfcc_variance, plot_feature_comparison,
    plot_confusion_matrices, plot_feature_importance,
)


def parse_args():
    p = argparse.ArgumentParser(description="Voice Stress Detection Pipeline")
    p.add_argument('--dataset', type=str, default=None,
                   help="Path to real dataset dir (expects normal/ and stressed/ subdirs). "
                        "Omit to use synthetic data.")
    p.add_argument('--n', type=int, default=100,
                   help="Samples per class for synthetic mode (default 100).")
    p.add_argument('--sr', type=int, default=22050,
                   help="Sample rate (default 22050 Hz).")
    p.add_argument('--outdir', type=str, default='outputs',
                   help="Directory for saved plots (default 'outputs/').")
    return p.parse_args()


def load_real_dataset(dataset_dir: str, sr: int):
    """Load .wav files from dataset_dir/normal/ and dataset_dir/stressed/."""
    audio_files = []
    for label in ['normal', 'stressed']:
        d = os.path.join(dataset_dir, label)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Expected directory: {d}")
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(('.wav', '.mp3', '.flac')):
                audio_files.append((os.path.join(d, f), label))
    print(f"Loaded {len(audio_files)} files from '{dataset_dir}'")
    return audio_files


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # ── 1. Data ────────────────────────────────────────────────────────────────
    if args.dataset:
        audio_files = load_real_dataset(args.dataset, args.sr)
    else:
        print(f"Generating synthetic dataset ({args.n} samples per class)...")
        audio_files = generate_dataset(
            n_per_class=args.n,
            output_dir='synthetic_audio',
            sr=args.sr,
        )

    # ── 2. Representative samples for visualization ───────────────────────────
    normal_path   = next(p for p, l in audio_files if l == 'normal')
    stressed_path = next(p for p, l in audio_files if l == 'stressed')
    y_normal,  _  = load_audio(normal_path,   args.sr)
    y_stressed, _ = load_audio(stressed_path, args.sr)

    # ── 3. Visualizations ─────────────────────────────────────────────────────
    print("\n[1/7] Waveform comparison...")
    plot_waveforms(y_normal, y_stressed, args.sr)

    print("[2/7] Spectrograms...")
    plot_spectrograms(y_normal, y_stressed, args.sr)

    print("[3/7] MFCC trajectories...")
    plot_mfcc_trajectories(y_normal, y_stressed, args.sr)

    print("[4/7] MFCC variance bars...")
    plot_mfcc_variance(y_normal, y_stressed, args.sr)

    # ── 4. Feature extraction ─────────────────────────────────────────────────
    print("\nExtracting features from all samples (may take 1–3 min)...")
    import pandas as pd
    df = batch_extract(audio_files, sr=args.sr)
    print(f"Feature matrix: {df.shape[0]} rows × {df.shape[1]} columns")

    print("\n[5/7] Feature distribution comparison...")
    plot_feature_comparison(df)

    # ── 5. Classification ─────────────────────────────────────────────────────
    print("\nTraining classifiers...")
    X_train, X_test, y_train, y_test, scaler, feature_cols = prepare_data(df)
    results = train_all(X_train, X_test, y_train, y_test)

    print("\n── Results ──────────────────────────────")
    print_results(results)

    best_name, best_res = best_model(results)
    print(f"\nBest model: {best_name}  (F1 = {best_res['f1']:.4f})")

    from sklearn.metrics import classification_report
    print(classification_report(y_test, best_res['y_pred'],
                                 target_names=['Normal', 'Stressed']))

    # ── 6. Evaluation plots ───────────────────────────────────────────────────
    print("[6/7] Confusion matrices...")
    plot_confusion_matrices(results, y_test)

    print("[7/7] Feature importance...")
    df_imp = feature_importance(results, feature_cols)
    plot_feature_importance(df_imp)

    print(f"\n✅ Done. All plots saved to '{args.outdir}/'")


if __name__ == '__main__':
    main()
