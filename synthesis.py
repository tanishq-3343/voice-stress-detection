"""
src/visualize.py
-----------------
All visualization functions for the stress detection pipeline.

Generates the seven plots described in the case study:
  1. Waveform comparison
  2. Spectrogram comparison
  3. MFCC trajectory heatmaps + time-series
  4. MFCC per-coefficient variance bars
  5. Feature distribution histograms (9-panel)
  6. Confusion matrices (3-panel)
  7. Random Forest feature importance (horizontal bar)

Usage
-----
    from src.visualize import (
        plot_waveforms, plot_spectrograms, plot_mfcc_trajectories,
        plot_mfcc_variance, plot_feature_comparison,
        plot_confusion_matrices, plot_feature_importance,
    )
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import librosa
import librosa.display
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

plt.rcParams.update({
    'figure.dpi': 120,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'font.family': 'DejaVu Sans',
})

_NORMAL_COLOR  = 'steelblue'
_STRESS_COLOR  = 'tomato'
_OUT_DIR       = 'outputs'
os.makedirs(_OUT_DIR, exist_ok=True)


def _save(name: str) -> None:
    path = os.path.join(_OUT_DIR, name)
    plt.savefig(path, bbox_inches='tight', dpi=150)
    print(f"  Saved → {path}")


# ── 1. Waveform comparison ────────────────────────────────────────────────────
def plot_waveforms(y_normal: np.ndarray,
                   y_stressed: np.ndarray,
                   sr: int,
                   duration: float = 3.0) -> None:
    """Time-domain waveform comparison (trend analysis)."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    for ax, y, label, color in zip(
        axes,
        [y_normal, y_stressed],
        ['Normal Speech', 'Stressed Speech'],
        [_NORMAL_COLOR, _STRESS_COLOR],
    ):
        times = np.linspace(0, duration, len(y))
        ax.plot(times, y, color=color, linewidth=0.6, alpha=0.85)
        ax.set_title(f'Waveform — {label}', fontweight='bold')
        ax.set_ylabel('Amplitude')
        ax.set_ylim(-1.1, 1.1)
    axes[-1].set_xlabel('Time (s)')
    plt.suptitle('📈 Waveform Comparison', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    _save('plot_waveforms.png')
    plt.show()


# ── 2. Spectrograms ───────────────────────────────────────────────────────────
def plot_spectrograms(y_normal: np.ndarray,
                      y_stressed: np.ndarray,
                      sr: int) -> None:
    """STFT spectrogram comparison (distribution / pattern analysis)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, y, label in zip(axes, [y_normal, y_stressed], ['Normal', 'Stressed']):
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz',
                                       ax=ax, cmap='magma')
        ax.set_title(f'Spectrogram — {label}', fontweight='bold')
        ax.set_ylim(0, 4000)
        plt.colorbar(img, ax=ax, format='%+2.0f dB', shrink=0.8)
    plt.suptitle('🔊 Spectrograms', fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save('plot_spectrograms.png')
    plt.show()


# ── 3. MFCC trajectories ──────────────────────────────────────────────────────
def plot_mfcc_trajectories(y_normal: np.ndarray,
                            y_stressed: np.ndarray,
                            sr: int,
                            n_mfcc: int = 13) -> None:
    """MFCC heatmaps + C1–C5 trajectory lines (pattern / correlation analysis)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for row, (y, label) in enumerate([(y_normal, 'Normal'), (y_stressed, 'Stressed')]):
        mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        frames = np.arange(mfcc.shape[1])

        ax = axes[row, 0]
        img = librosa.display.specshow(mfcc, x_axis='frames', ax=ax, cmap='coolwarm')
        ax.set_title(f'MFCC Heatmap — {label}', fontweight='bold')
        ax.set_ylabel('MFCC Coefficient')
        plt.colorbar(img, ax=ax, shrink=0.9)

        ax2 = axes[row, 1]
        colors = plt.cm.tab10(np.linspace(0, 0.5, 5))
        for k, c in zip(range(5), colors):
            ax2.plot(frames, mfcc[k], color=c, alpha=0.8,
                     linewidth=0.8, label=f'MFCC {k+1}')
        ax2.set_title(f'MFCC Trajectories (C1–C5) — {label}', fontweight='bold')
        ax2.set_xlabel('Frame')
        ax2.set_ylabel('Coefficient Value')
        ax2.legend(loc='upper right', fontsize=8, ncol=2)

    plt.suptitle('🌊 MFCC Time-Series Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save('plot_mfcc_trajectories.png')
    plt.show()


# ── 4. MFCC variance bars ────────────────────────────────────────────────────
def plot_mfcc_variance(y_normal: np.ndarray,
                       y_stressed: np.ndarray,
                       sr: int,
                       n_mfcc: int = 13) -> None:
    """Per-coefficient MFCC variance: Normal vs Stressed."""
    mfcc_n = librosa.feature.mfcc(y=y_normal,   sr=sr, n_mfcc=n_mfcc)
    mfcc_s = librosa.feature.mfcc(y=y_stressed, sr=sr, n_mfcc=n_mfcc)
    var_n  = np.var(mfcc_n, axis=1)
    var_s  = np.var(mfcc_s, axis=1)
    x, w   = np.arange(1, n_mfcc + 1), 0.35

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - w/2, var_n, w, label='Normal',   color=_NORMAL_COLOR, alpha=0.8)
    ax.bar(x + w/2, var_s, w, label='Stressed', color=_STRESS_COLOR, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'MFCC {i}' for i in x], rotation=30, ha='right')
    ax.set_ylabel('Variance')
    ax.set_title('MFCC Variance — Normal vs Stressed', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    _save('plot_mfcc_variance.png')
    plt.show()


# ── 5. Feature distribution comparison ───────────────────────────────────────
def plot_feature_comparison(df, compare_features: list[str] = None) -> None:
    """9-panel histogram grid comparing feature distributions by class."""
    if compare_features is None:
        compare_features = [
            'mfcc_1_mean', 'mfcc_2_mean', 'mfcc_3_mean',
            'zcr_mean', 'spectral_centroid_mean', 'rms_mean',
            'pitch_mean', 'pitch_std', 'voiced_ratio',
        ]
    palette = {'normal': _NORMAL_COLOR, 'stressed': _STRESS_COLOR}
    fig, axes = plt.subplots(3, 3, figsize=(13, 11))
    for ax, feat in zip(axes.flatten(), compare_features):
        for label, color in palette.items():
            data = df[df['label'] == label][feat].dropna()
            ax.hist(data, bins=18, alpha=0.65, color=color,
                    label=label.capitalize(), edgecolor='white', linewidth=0.5)
        ax.set_title(feat.replace('_', ' ').title(), fontweight='bold', fontsize=10)
        ax.set_xlabel('Value')
        ax.set_ylabel('Count')
        ax.legend(fontsize=8)
    plt.suptitle('📊 Feature Distributions: Normal vs Stressed',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save('plot_feature_comparison.png')
    plt.show()


# ── 6. Confusion matrices ─────────────────────────────────────────────────────
def plot_confusion_matrices(results: dict,
                             y_test: np.ndarray,
                             class_names=('Normal', 'Stressed')) -> None:
    """3-panel confusion matrix grid for all classifiers."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    cmaps = ['Blues', 'Oranges', 'Greens']
    for ax, (name, res), cmap in zip(axes, results.items(), cmaps):
        cm   = confusion_matrix(y_test, res['y_pred'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=class_names)
        disp.plot(ax=ax, colorbar=False, cmap=cmap)
        ax.set_title(
            f"{name}\nAcc: {res['accuracy']:.2%}  F1: {res['f1']:.2%}",
            fontweight='bold', fontsize=11
        )
    plt.suptitle('🎯 Confusion Matrices — All Classifiers',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save('plot_confusion_matrices.png')
    plt.show()


# ── 7. Feature importance ─────────────────────────────────────────────────────
def plot_feature_importance(df_imp) -> None:
    """Horizontal bar chart of top-N Random Forest feature importances."""
    top_n = len(df_imp)
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(df_imp['feature'][::-1].str.replace('_', ' '),
            df_imp['importance'][::-1], color=colors)
    ax.set_xlabel('Feature Importance (Gini)')
    ax.set_title(f'Top {top_n} Most Important Features — Random Forest',
                 fontweight='bold')
    plt.tight_layout()
    _save('plot_feature_importance.png')
    plt.show()
