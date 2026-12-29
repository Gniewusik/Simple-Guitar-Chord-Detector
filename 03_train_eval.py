"""Uczenie i ocena modeli: eksperymenty E1-E6, zapis modelu -> model.joblib"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import NOTES, extract_features

CHORDS = ["C", "G", "D", "A", "E", "Am", "Em", "Dm"]
MODELS = ["KNN", "SVM", "MLP"]

# Pierwsza wersja miała standaryzację cech (True). Wyłączyliśmy ją po obejrzeniu
# wyników E1 i E6 na DI: wzmacniała dźwięki prawie nieobecne w akordach (np. A#).
SCALE = False


def train(name, x, y, cycles):
    """Uczy wybrany model.

    Skrypt: KNN - rozdz. 16.1.1 i 16.2.4 (s. 318, 335),
    SVM z jądrem RBF - rozdz. 16.2.4 (s. 335),
    MLP - rozdz. 16.1.2 i 16.5 (s. 320-321, 361-369).
    """
    if name == "KNN":
        model = KNeighborsClassifier(n_neighbors=5, weights="distance")
    if name == "SVM":
        model = SVC(kernel="rbf", C=10)
    if name == "MLP":
        model = MLPClassifier((32,), max_iter=3000, random_state=0)
    if SCALE:
        model = make_pipeline(StandardScaler(), model)
    if name == "SVM":   # SVM nie podaje pewności, trzeba go skalibrować
        folds = list(GroupKFold(4).split(x, y, cycles))
        model = CalibratedClassifierCV(model, cv=folds, ensemble=False)
    return model.fit(x, y)


def metrics(true, predicted):
    """Macierz pomyłek (wiersz = zagrany) i ręcznie liczone ACC, precyzja, czułość, F1.

    Skrypt: rozdz. 16.2.2, rysunek 16.11 i tabela 16.1 (s. 327-329).
    """
    matrix = np.zeros((8, 8), dtype=int)
    for t, p in zip(true, predicted):
        matrix[CHORDS.index(t), CHORDS.index(p)] += 1
    tp = np.diag(matrix)
    acc = tp.sum() / matrix.sum()
    precision = tp / np.maximum(matrix.sum(axis=0), 1)
    recall = tp / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    own = [acc, precision.mean(), recall.mean(), f1.mean()]

    # porównanie ze sklearn
    library = precision_recall_fscore_support(true, predicted, average="macro", zero_division=0)
    assert np.allclose(own, [accuracy_score(true, predicted), *library[:3]])
    return matrix, own


def experiment(name, x, train_on, test_on):
    """Uczy na jednej sesji, testuje na drugiej (i odwrotnie).

    Skrypt: rozdz. 16.2.6, walidacja krzyżowa K-fold (s. 340);
    u nas podział jest według sesji, a nie losowy.
    """
    matrices = {}
    for model_name in MODELS:
        true, predicted, confidence = [], [], []
        for a, b in LeaveOneGroupOut().split(x, groups=data["session"]):
            a = a[data["channel"].iloc[a].isin(train_on)]
            b = b[data["channel"].iloc[b].isin(test_on)]
            model = train(model_name, x[a], y[a], data["cycle"].iloc[a])
            probability = model.predict_proba(x[b])
            true.extend(y[b])
            predicted.extend(model.classes_[probability.argmax(axis=1)])
            confidence.extend(probability.max(axis=1))
        matrix, (acc, precision, recall, f1) = metrics(true, predicted)
        uncertain = np.mean(np.array(confidence) < 0.5)
        print(f"{name:<18}{model_name}  ACC {acc:.1%}  F1 {f1:.1%}  niepewne {uncertain:.1%}")
        results.append([name, model_name, acc, precision, recall, f1, uncertain])
        matrices[model_name] = matrix
    return matrices


def plot_matrices(name, matrices):
    figure, axes = plt.subplots(1, 3, figsize=(14, 5))
    for axis, (model_name, matrix) in zip(axes, matrices.items()):
        axis.imshow(matrix, cmap="Blues")
        for row, column in np.argwhere(matrix > 0):
            value = matrix[row, column]
            axis.text(column, row, value, ha="center", va="center",
                      color="white" if value > matrix.max() / 2 else "black")
        axis.set_xticks(range(8), CHORDS)
        axis.set_yticks(range(8), CHORDS)
        axis.set_xlabel("rozpoznany")
        axis.set_ylabel("zagrany")
        axis.set_title(f"{name} {model_name}")
    plt.tight_layout()
    plt.savefig(f"wyniki/{name}.png", dpi=150)
    plt.close()


data = pd.read_csv("features.csv")
x = data[NOTES].to_numpy()
y = data["chord"].to_numpy()
results = []
os.makedirs("wyniki", exist_ok=True)

# E1-E5: różne tory (te, dla których są nagrania z obu sesji)
sessions = data.groupby("channel")["session"].nunique()
ready = list(sessions[sessions >= 2].index)
experiments = {
    "E1": (["DI"], ["DI"]),
    "E2": (["PIEC"], ["PIEC"]),
    "E3": (["DI"], ["PIEC"]),
    "E4": (["PIEC"], ["DI"]),
    "E5": (["DI", "PIEC"], ["DI", "PIEC"]),
}
for name, (train_on, test_on) in experiments.items():
    if set(train_on + test_on) <= set(ready):
        plot_matrices(name, experiment(name, x, train_on, test_on))
    else:
        print(name, "- brak nagrań, pomijam")

# model do programu na żywo: najlepszy w E5 (a bez pieca w E1), uczony na wszystkim
best = max(results[-3:], key=lambda row: row[5])[1]
joblib.dump(train(best, x, y, data["cycle"]), "model.joblib")
print("Zapisano model.joblib:", best)

# E6: jak E5, ale z różną dokładnością cos i log2 (i dodatkowo różnym N)
variants = {
    "numpy": {"cos": "numpy", "log2": "numpy"},
    "cos LUT 256": {"cos": "lut256", "log2": "numpy"},
    "cos Taylor 8": {"cos": "taylor8", "log2": "numpy"},
    "cos LUT 8": {"cos": "lut8", "log2": "numpy"},
    "cos Taylor 2": {"cos": "taylor2", "log2": "numpy"},
    "log2 Pade": {"cos": "numpy", "log2": "pade"},
    "log2 LS": {"cos": "numpy", "log2": "ls"},
    "log2 klasyczny": {"cos": "numpy", "log2": "classic"},
    "log2 liniowy": {"cos": "numpy", "log2": "linear"},
    "N=8192": {"cos": "numpy", "log2": "numpy", "N": 8192},
    "N=4096": {"cos": "numpy", "log2": "numpy", "N": 4096},
}
for name, options in variants.items():
    experiment("E6 " + name, extract_features(data, **options), ready, ready)

columns = ["eksperyment", "model", "ACC", "precyzja", "czułość", "F1", "niepewne"]
table = pd.DataFrame(results, columns=columns)
table.to_csv("wyniki/metryki.csv", index=False)

# wykres E6
e6 = table[table["eksperyment"].str.startswith("E6")]
e6 = e6.pivot(index="eksperyment", columns="model", values="ACC").loc[e6["eksperyment"].unique()]
(100 * e6[MODELS]).plot(style=["o", "s", "^"], figsize=(10, 5), grid=True,
                         ylim=(50, 101), ylabel="ACC [%]", xlabel="")
plt.xticks(range(len(e6)), [name[3:] for name in e6.index], rotation=45, ha="right")
plt.tight_layout()
plt.savefig("wyniki/E6.png", dpi=150)
print("Zapisano wyniki w folderze wyniki")
