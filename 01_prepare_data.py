"""Znajduje uderzenia w nagraniach i podpisuje je akordami -> index.csv"""

import os
import tomllib

import numpy as np
import pandas as pd
import soundfile as sf

THRESHOLD = -45     # próg ataku [dB]
MIN_LEVEL = -55     # tyle musi mieć dźwięk po ataku, inaczej to tylko trzask [dB]
MIN_GAP = 4         # najmniejszy odstęp między uderzeniami [s]


def level(x):
    return 10 * np.log10(np.mean(x**2) + 1e-12)


def find_attacks(x, fs):
    """Początki uderzeń: energia ramki 10 ms przekracza próg."""
    frame = fs // 100
    attacks = []
    for start in range(0, len(x) - 2 * fs, frame):
        if attacks and start - attacks[-1] < MIN_GAP * fs:
            continue
        if level(x[start:start + frame]) > THRESHOLD:
            if level(x[start + fs // 10:start + fs // 10 + fs]) > MIN_LEVEL:
                attacks.append(start)
    return attacks


with open("config.toml", "rb") as file:
    config = tomllib.load(file)

# dziennik błędnych uderzeń (kolumny: plik,nr_ataku,powod)
errors = pd.DataFrame({"plik": [], "nr_ataku": []})
if os.path.exists("dziennik.csv"):
    errors = pd.read_csv("dziennik.csv")

rows = []
for recording in config["recordings"]:
    name = recording["id"]
    if not os.path.exists(recording["file"]):
        print(name, "- brak pliku, pomijam")
        continue

    x, fs = sf.read(recording["file"])
    wrong = list(errors[errors["plik"] == name]["nr_ataku"])
    attacks = [a for nr, a in enumerate(find_attacks(x, fs), 1) if nr not in wrong]
    print(name, "- uderzeń:", len(attacks))
    if len(attacks) != 160:
        raise SystemExit("Powinno być 160! Sprawdź nagranie i dziennik.")

    for i, attack in enumerate(attacks):
        cycle = i // 40             # 4 cykle x 8 akordów x 5 uderzeń
        chord = i % 40 // 5
        stroke = i % 5
        if i + 1 in recording.get("skip", []):   # źle zagrane i niepowtórzone
            continue
        start = attack + fs // 10   # fragment 0,1-1,1 s po ataku
        stop = start + fs
        if np.max(np.abs(x[attack:stop])) > 0.99:
            print("  przesterowane, odrzucam:", i + 1)
            continue
        rows.append({
            "recording": name,
            "file": recording["file"],
            "session": recording["session"],
            "channel": recording["channel"],
            "attack": i + 1,
            "cycle": cycle + 1,
            "chord": config["chords"][chord],
            "dynamics": config["cycles"][cycle]["dynamics"][stroke],
            "technique": config["cycles"][cycle]["technique"],
            "start": start,
            "stop": stop,
        })

pd.DataFrame(rows).to_csv("index.csv", index=False)
print("Zapisano index.csv")
