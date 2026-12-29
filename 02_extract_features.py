"""Liczy chromę każdego uderzenia -> features.csv i wykres średniej chromy"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import NOTES, extract_features

index = pd.read_csv("index.csv")
features = pd.DataFrame(extract_features(index), columns=NOTES)
data = pd.concat([index, features], axis=1)
data.to_csv("features.csv", index=False)
print("Zapisano features.csv:", len(data), "uderzeń")

# średnia chroma każdego akordu, osobny wykres dla nagrania
os.makedirs("wyniki", exist_ok=True)
for name, table in data.groupby("recording"):
    mean = 100 * table.groupby("chord", sort=False)[NOTES].mean()
    plt.figure(figsize=(8, 5))
    plt.imshow(mean, cmap="Blues", vmin=0, vmax=60, aspect="auto")
    for row, column in np.ndindex(mean.shape):
        value = mean.iloc[row, column]
        if value >= 3:
            plt.text(column, row, f"{value:.0f}", ha="center", va="center",
                     color="white" if value > 30 else "black")
    plt.xticks(range(12), NOTES)
    plt.yticks(range(len(mean)), mean.index)
    plt.title(f"Średnia chroma [% energii]: {name}")
    plt.tight_layout()
    plt.savefig(f"wyniki/chroma_{name}.png", dpi=150)
    plt.close()
print("Zapisano wykresy w folderze wyniki")
