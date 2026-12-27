"""Liczy chromę każdego uderzenia z index.csv; zapisuje features.csv i wykresy.

python 02_extract_features.py                      - ustawienia domyślne
python 02_extract_features.py --n-fft 4096         - inna długość ramki
python 02_extract_features.py --cos numpy --log2 numpy
"""

import argparse
import sys
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from features import (COS_FUNCTIONS, LOG2_FUNCTIONS, NOTE_NAMES, FeatureConfig,
                      extract_features)

CHROMA_COLUMNS = [f"chroma_{note}" for note in NOTE_NAMES]

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SESSION_STYLE = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^")]


def chord_tones(chord):
    """Klasy dźwięków trójdźwięku, np. Am -> [9, 0, 4]."""
    minor = chord.endswith("m")
    root = NOTE_NAMES.index(chord.removesuffix("m"))
    return [root, (root + (3 if minor else 4)) % 12, (root + 7) % 12]


def mean_chroma(table, chords):
    return table.groupby("chord")[CHROMA_COLUMNS].mean().reindex(chords)


def chord_tone_share(table, chords):
    """Średni udział energii w trzech dźwiękach granego akordu."""
    means = mean_chroma(table, chords)
    return pd.Series({c: means.loc[c].iloc[chord_tones(c)].sum() for c in chords})


def report(features, chords):
    """Czy trzy najsilniejsze dźwięki średniej chromy to dźwięki akordu."""
    for name, table in features.groupby("recording", sort=False):
        differences = []
        for chord, row in mean_chroma(table, chords).iterrows():
            top = np.argsort(-row.to_numpy())[:3]
            extra = [NOTE_NAMES[i] for i in top if i not in chord_tones(chord)]
            missing = [NOTE_NAMES[i] for i in chord_tones(chord) if i not in top]
            if extra:
                differences.append(f"{chord}: {', '.join(extra)} zamiast {', '.join(missing)}")
        print(f"{name}: skład zgodny dla {len(chords) - len(differences)}/{len(chords)} akordów, "
              f"energia w dźwiękach akordu {chord_tone_share(table, chords).mean():.0%}")
        for difference in differences:
            print("   ", difference)


# -------------------------------------------------------------- wykresy

def plot_mean_chroma(features, chords, path):
    names = list(features["recording"].unique())
    figure, axes = plt.subplots(len(names), 1, figsize=(8, 0.9 + 3.7 * len(names)),
                                squeeze=False, layout="constrained")
    for axis, name in zip(axes[:, 0], names):
        means = mean_chroma(features[features["recording"] == name], chords).to_numpy()
        image = axis.imshow(means, cmap=BLUES, vmin=0, vmax=0.6, aspect="auto")
        for row, chord in enumerate(chords):
            for column in chord_tones(chord):
                axis.add_patch(Rectangle((column - 0.46, row - 0.46), 0.92, 0.92,
                                         fill=False, edgecolor=INK, linewidth=1.3))
            for column in np.flatnonzero(means[row] >= 0.03):
                value = means[row, column]
                axis.text(column, row, f"{100 * value:.0f}", ha="center", va="center",
                          fontsize=9, color="white" if value > 0.3 else INK)
        axis.set_xticks(range(12), NOTE_NAMES)
        axis.set_yticks(range(len(chords)), chords)
        axis.tick_params(length=0, colors=MUTED)
        axis.spines[:].set_visible(False)
        axis.set_title(name, loc="left", fontsize=11, color=INK)
    figure.suptitle("Średnia chroma akordów [% energii]; ramka = dźwięk należy do akordu",
                    fontsize=12, color=INK)
    bar = figure.colorbar(image, ax=axes[:, 0], shrink=0.6, format=lambda v, _: f"{100 * v:.0f}%")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, colors=MUTED)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_chord_tone_share(features, chords, path):
    channels = list(features["channel"].unique())
    sessions = list(features["session"].unique())
    figure, axes = plt.subplots(1, len(channels), figsize=(1.5 + 5 * len(channels), 4),
                                sharex=True, sharey=True, squeeze=False, layout="constrained")
    rows = np.arange(len(chords))
    for axis, channel in zip(axes[0], channels):
        shares = {}
        for session in sessions:
            table = features[(features["channel"] == channel) & (features["session"] == session)]
            if len(table):
                shares[session] = 100 * chord_tone_share(table, chords)
        values = np.array(list(shares.values()))
        axis.hlines(rows, values.min(axis=0), values.max(axis=0), color=GRID, linewidth=3)
        for session, share in shares.items():
            color, marker = SESSION_STYLE[sessions.index(session) % len(SESSION_STYLE)]
            axis.plot(share, rows, marker, color=color, markersize=9,
                      markeredgecolor="white", markeredgewidth=1.5, label=session)
        axis.set_yticks(rows, chords)
        axis.set_xlim(right=100)
        axis.set_xlabel("energia w dźwiękach akordu [%]", color=MUTED)
        axis.set_title(channel, loc="left", fontsize=11, color=INK)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors=MUTED)
        axis.spines[:].set_visible(False)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, title="sesja", loc="outside right upper", frameon=False)
    figure.suptitle("Jak czysto widać akord w chromie", fontsize=12, color=INK)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Ekstrakcja chromy i wykresy")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--n-fft", type=int, default=FeatureConfig.n_fft)
    parser.add_argument("--cos", choices=COS_FUNCTIONS, default=FeatureConfig.cos)
    parser.add_argument("--log2", choices=LOG2_FUNCTIONS, default=FeatureConfig.log2)
    args = parser.parse_args()

    settings = tomllib.loads(args.config.read_text(encoding="utf-8"))
    folder, chords = args.config.parent, settings["chords"]
    index_path = folder / settings["index"]
    if not index_path.exists():
        sys.exit(f"BŁĄD: brak {index_path.name}; najpierw uruchom 01_prepare_data.py")

    index = pd.read_csv(index_path)
    config = FeatureConfig(n_fft=args.n_fft, cos=args.cos, log2=args.log2)
    chroma = pd.DataFrame(extract_features(index, folder, config), columns=CHROMA_COLUMNS).round(8)
    features = pd.concat([index, chroma], axis=1)
    features = features.assign(n_fft=config.n_fft, cos=config.cos, log2=config.log2)
    features.to_csv(folder / settings["features"], index=False)
    print(f"Zapisano {settings['features']}: {len(features)} uderzeń "
          f"(N={config.n_fft}, cos={config.cos}, log2={config.log2})")
    report(features, chords)

    plots = folder / settings["plots"]
    plots.mkdir(exist_ok=True)
    plot_mean_chroma(features, chords, plots / "srednia_chroma.png")
    plot_chord_tone_share(features, chords, plots / "czystosc_akordow.png")
    print(f"Zapisano wykresy w folderze {settings['plots']}/")


if __name__ == "__main__":
    main()
