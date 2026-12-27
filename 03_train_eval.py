"""Uczenie i ocena klasyfikatorów akordów: eksperymenty E1-E6, zapis modelu.

python 03_train_eval.py            - wersja końcowa, bez standaryzacji cech
python 03_train_eval.py --scale    - wersja pierwotna, tylko do porównania

E1  DI -> DI            E4  PIEC -> DI
E2  PIEC -> PIEC        E5  oba tory -> oba tory
E3  DI -> PIEC          E6  jak E5, cos i log2 o różnej dokładności

Uczenie i test zawsze korzystają z różnych sesji. Parametry modeli ustalono
z góry. Wyjątek: standaryzację cech usunięto po obejrzeniu wyników E1 i E6 na
nagraniach DI. Dźwięki prawie nieobecne w danych uczących (np. A#) mają znikome
odchylenie, więc standaryzacja wzmacniała je tak, że myliły modele.
"""

import argparse
import sys
import tomllib
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import NOTE_NAMES, FeatureConfig, extract_features

CHROMA_COLUMNS = [f"chroma_{note}" for note in NOTE_NAMES]
MODELS = ("KNN", "SVM", "MLP")
THRESHOLD = 0.5                 # poniżej tej pewności wynik to "niepewne"

# (nazwa, cos, log2, N); względem numpy zmienia się jedna rzecz naraz
E6_VARIANTS = [
    ("numpy", "numpy", "numpy", 16384),
    ("cos LUT 256", "lut256", "numpy", 16384),
    ("cos Taylor 8", "taylor8", "numpy", 16384),
    ("log2 Pade", "numpy", "pade", 16384),
    ("cos LUT 8, bez interp.", "lut8", "numpy", 16384),
    ("cos Taylor 2", "taylor2", "numpy", 16384),
    ("log2 LS", "numpy", "ls", 16384),
    ("log2 klasyczny", "numpy", "classic", 16384),
    ("log2 liniowy", "numpy", "linear", 16384),
    ("N = 8192", "numpy", "numpy", 8192),
    ("N = 4096", "numpy", "numpy", 4096),
]

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
MODEL_STYLE = {"KNN": ("#257de0", "o"), "SVM": ("#f47230", "s"), "MLP": ("#00b894", "^")}


# --------------------------------------------------------------- modele

def train(name, x, y, groups, scale=False):
    """Uczy model. groups (sesja i cykl) dzieli dane przy kalibracji SVM."""
    scaler = [StandardScaler()] if scale else []
    if name == "KNN":
        model = KNeighborsClassifier(n_neighbors=5, weights="distance")
    elif name == "SVM":
        # Pewność SVM kalibrowana jest wyłącznie na danych uczących.
        folds = list(GroupKFold(n_splits=4).split(x, y, groups))
        svm = make_pipeline(*scaler, SVC(kernel="rbf", C=10))
        return CalibratedClassifierCV(svm, cv=folds, ensemble=False).fit(x, y)
    elif name == "MLP":
        model = MLPClassifier((32,), max_iter=3000, random_state=0)
    else:
        raise ValueError(f"nieznany model: {name}")
    return make_pipeline(*scaler, model).fit(x, y)


# -------------------------------------------------------------- metryki

def manual_metrics(true, predicted, classes):
    """Macierz pomyłek i miary z tabeli 16.1; precyzja, czułość, F1 = średnie z klas.

    Wiersz macierzy to akord zagrany, kolumna - rozpoznany.
    """
    position = {c: i for i, c in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(true, predicted):
        matrix[position[t], position[p]] += 1

    precision, recall, f1 = [], [], []
    for i in range(len(classes)):
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        fn = matrix[i, :].sum() - tp
        ppv = tp / (tp + fp) if tp + fp else 0.0
        tpr = tp / (tp + fn) if tp + fn else 0.0
        precision.append(ppv)
        recall.append(tpr)
        f1.append(2 * ppv * tpr / (ppv + tpr) if ppv + tpr else 0.0)
    return matrix, {
        "accuracy": np.trace(matrix) / matrix.sum(),
        "precision": np.mean(precision),
        "recall": np.mean(recall),
        "f1": np.mean(f1),
    }


def checked_metrics(true, predicted, classes):
    """Metryki policzone ręcznie, porównane ze sklearn."""
    matrix, own = manual_metrics(true, predicted, classes)
    library = [accuracy_score(true, predicted)]
    library += precision_recall_fscore_support(true, predicted, labels=classes,
                                               average="macro", zero_division=0)[:3]
    if not (np.allclose(list(own.values()), library)
            and np.array_equal(matrix, confusion_matrix(true, predicted, labels=classes))):
        raise AssertionError("metryki ręczne różnią się od sklearn")
    return matrix, own


# --------------------------------------------------------- eksperymenty

def make_splits(data, train_channels, test_channels):
    """Podziały (uczenie, test), w których sesje są rozłączne."""
    session, channel = data["session"].to_numpy(), data["channel"].to_numpy()
    in_train, in_test = np.isin(channel, train_channels), np.isin(channel, test_channels)
    splits = []
    for a, b in LeaveOneGroupOut().split(data, groups=session):
        a, b = a[in_train[a]], b[in_test[b]]
        assert not set(session[a]) & set(session[b])
        splits.append((a, b))
    return splits


def is_complete(data, channels):
    """Czy każdy z torów ma nagrania z co najmniej dwóch, tych samych sesji."""
    sessions = [set(data.loc[data["channel"] == c, "session"]) for c in channels]
    return len(sessions[0]) >= 2 and all(s == sessions[0] for s in sessions)


def evaluate(data, x, splits, classes, experiment, variant="", scale=False):
    """Zwraca (wiersze metryk, predykcje). 'razem' łączy testy ze wszystkich podziałów."""
    y = data["chord"].to_numpy()
    groups = (data["session"] + "_" + data["cycle"].astype(str)).to_numpy()
    rows, predictions = [], []
    for name in MODELS:
        parts = []
        for a, b in splits:
            model = train(name, x[a], y[a], groups[a], scale)
            probability = model.predict_proba(x[b])
            part = data.iloc[b][["recording", "attack", "session", "dynamics", "chord"]]
            parts.append(part.assign(
                experiment=experiment, model=name,
                split="+".join(sorted(set(data["session"].iloc[a]))) + "->"
                      + "+".join(sorted(set(data["session"].iloc[b]))),
                predicted=model.classes_[probability.argmax(axis=1)],
                confidence=probability.max(axis=1).round(4)))
        table = pd.concat(parts)
        for split, part in [*table.groupby("split"), ("razem", table)]:
            _, metrics = checked_metrics(part["chord"], part["predicted"], classes)
            certain = part["confidence"] >= THRESHOLD
            correct = part["chord"] == part["predicted"]
            rows.append({"experiment": experiment, "variant": variant, "model": name,
                         "split": split, "n": len(part), **metrics,
                         "uncertain": 1 - certain.mean(),
                         "accuracy_certain": correct[certain].mean()})
        predictions.append(table)
    return rows, pd.concat(predictions)


def print_table(rows, column):
    table = pd.DataFrame(rows).pivot(index=column, columns="model", values="accuracy")
    table = table.reindex(columns=MODELS, index=list(dict.fromkeys(r[column] for r in rows)))
    print((100 * table).round(1).rename_axis(index=None, columns="ACC [%]").to_string())


# -------------------------------------------------------------- wykresy

def plot_confusions(predictions, classes, title, path):
    figure, axes = plt.subplots(1, len(MODELS), figsize=(13, 5.6), sharey=True,
                                layout="constrained")
    for axis, name in zip(axes, MODELS):
        part = predictions[predictions["model"] == name]
        matrix, metrics = manual_metrics(part["chord"], part["predicted"], classes)
        share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for row, column in zip(*np.nonzero(matrix)):
            axis.text(column, row, matrix[row, column], ha="center", va="center",
                      fontsize=9, color="white" if share[row, column] > 0.5 else INK)
        axis.set_xticks(range(len(classes)), classes)
        axis.set_yticks(range(len(classes)), classes)
        axis.set_xlabel("rozpoznany", color=MUTED)
        axis.set_title(f"{name}: ACC {metrics['accuracy']:.1%}, F1 {metrics['f1']:.1%}",
                       loc="left", fontsize=11, color=INK)
        axis.tick_params(length=0, colors=MUTED)
        axis.spines[:].set_color(GRID)
    axes[0].set_ylabel("zagrany", color=MUTED)
    figure.suptitle(title, fontsize=12, color=INK)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_variants(rows, title, path):
    names = list(dict.fromkeys(r["variant"] for r in rows))
    figure, axis = plt.subplots(figsize=(8.5, 7), layout="constrained")
    for offset, model in zip((-0.27, 0, 0.27), MODELS):
        values = {r["variant"]: 100 * r["accuracy"] for r in rows if r["model"] == model}
        color, marker = MODEL_STYLE[model]
        axis.plot([values[n] for n in names], np.arange(len(names)) + offset, marker,
                  color=color, markersize=8, markeredgecolor="white", label=model)
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.set_xlim(min(60, 100 * min(r["accuracy"] for r in rows) - 5), 101)
    axis.set_xlabel("dokładność ACC [%]", color=MUTED)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, colors=MUTED)
    axis.spines[:].set_visible(False)
    figure.legend(loc="outside right upper", frameon=False)
    axis.set_title(title, loc="left", fontsize=12, color=INK)
    figure.savefig(path, dpi=200)
    plt.close(figure)


# ---------------------------------------------------------------- całość

def main():
    parser = argparse.ArgumentParser(description="Uczenie i ocena klasyfikatorów")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--scale", action="store_true",
                        help="standaryzacja cech; osobny folder wyników, bez zapisu modelu")
    args = parser.parse_args()
    settings = tomllib.loads(args.config.read_text(encoding="utf-8"))
    folder, classes = args.config.parent, settings["chords"]
    features_path = folder / settings["features"]
    if not features_path.exists():
        sys.exit(f"BŁĄD: brak {features_path.name}; najpierw uruchom 02_extract_features.py")
    data = pd.read_csv(features_path, keep_default_na=False)
    x = data[CHROMA_COLUMNS].to_numpy(dtype=float)
    results = folder / (settings["results"] + ("_standaryzacja" if args.scale else ""))
    results.mkdir(exist_ok=True)

    all_rows, all_predictions, summary = [], [], []
    experiments = {
        "E1": (["DI"], ["DI"]), "E2": (["PIEC"], ["PIEC"]),
        "E3": (["DI"], ["PIEC"]), "E4": (["PIEC"], ["DI"]),
        "E5": (["DI", "PIEC"], ["DI", "PIEC"]),
    }
    for name, (train_channels, test_channels) in experiments.items():
        title = f"{name}: {'+'.join(train_channels)} -> {'+'.join(test_channels)}"
        if not is_complete(data, sorted({*train_channels, *test_channels})):
            print(f"{title}: brak kompletu nagrań, pomijam")
            continue
        splits = make_splits(data, train_channels, test_channels)
        rows, predictions = evaluate(data, x, splits, classes, name, scale=args.scale)
        print(f"\n{title}")
        print_table(rows, "split")
        plot_confusions(predictions, classes, title, results / f"{name}_macierze.png")
        all_rows += rows
        all_predictions.append(predictions)
        summary += [r for r in rows if r["split"] == "razem"]
    if not summary:
        sys.exit("BŁĄD: potrzebne są nagrania z co najmniej dwóch sesji")

    channels = [c for c in ("DI", "PIEC") if is_complete(data, [c])]
    if len(channels) == 2 and not is_complete(data, channels):
        channels = channels[:1]
    title = f"E6: wpływ dokładności funkcji ({'+'.join(channels)})"
    splits = make_splits(data, channels, channels)
    rows = []
    for variant, cos, log2, n_fft in E6_VARIANTS:
        config = FeatureConfig(n_fft=n_fft, cos=cos, log2=log2)
        variant_rows, _ = evaluate(data, extract_features(data, folder, config), splits,
                                   classes, "E6", variant, args.scale)
        all_rows += variant_rows
        rows += [r for r in variant_rows if r["split"] == "razem"]
    print(f"\n{title}")
    print_table(rows, "variant")
    plot_variants(rows, title, results / "E6_dokladnosc.png")

    pd.DataFrame(all_rows).round(4).to_csv(results / "metryki.csv", index=False)
    pd.concat(all_predictions).to_csv(results / "predykcje.csv", index=False)

    print(f"\nMetryki ręczne zgodne ze sklearn. Wyniki: {results.name}/")
    if args.scale:
        return

    # Model do programu na żywo: najlepszy w E5 (a bez pieca w E1),
    # nauczony na wszystkich uderzeniach.
    source = summary[-1]["experiment"] if summary[-1]["experiment"] == "E5" else "E1"
    candidates = [r for r in summary if r["experiment"] == source] or summary
    best = max(candidates, key=lambda r: r["f1"])
    groups = (data["session"] + "_" + data["cycle"].astype(str)).to_numpy()
    first = data.iloc[0]
    config = {"n_fft": int(first["n_fft"]), "cos": first["cos"], "log2": first["log2"]}
    joblib.dump({"model": train(best["model"], x, data["chord"].to_numpy(), groups),
                 "name": best["model"], "features": config, "threshold": THRESHOLD,
                 "recordings": sorted(set(data["recording"]))}, folder / settings["model"])
    print(f"Zapisano {settings['model']}: {best['model']} "
          f"(najlepszy w {best['experiment']}, F1 {best['f1']:.1%})")


if __name__ == "__main__":
    main()
