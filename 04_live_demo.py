"""Program na żywo: nagrywa jedno uderzenie (2,5 s) i wypisuje akord.

Numery urządzeń audio: python -m sounddevice
"""

import joblib
import numpy as np
import sounddevice as sd

from features import chroma

DEVICE = None       # numer interfejsu audio; None = domyślny
CHANNEL = 1         # wejście interfejsu, do którego wpięta jest gitara
FS = 48000
SECONDS = 2.5
THRESHOLD = -45     # próg ataku [dB], jak w 01_prepare_data.py


def find_attack(x):
    """Początek uderzenia: pierwsza ramka 10 ms głośniejsza niż próg."""
    frame = FS // 100
    for start in range(0, len(x), frame):
        if 10 * np.log10(np.mean(x[start:start + frame] ** 2) + 1e-12) > THRESHOLD:
            return start
    return None


def recognize(x, model):
    attack = find_attack(x)
    if attack is None:
        return "Nie słyszę gitary. Sprawdź wejście i głośność."
    start = attack + FS // 10       # fragment 0,1-1,1 s po ataku, jak w uczeniu
    if start + FS > len(x):
        return "Za późno. Uderz w struny zaraz po starcie."

    probability = model.predict_proba([chroma(x[start:start + FS], FS)])[0]
    best = probability.argmax()
    if probability[best] < 0.5:
        return f"niepewne (najbliżej: {model.classes_[best]}, {probability[best]:.0%})"
    return f"Rozpoznano: {model.classes_[best]} (pewność {probability[best]:.0%})"


if __name__ == "__main__":
    model = joblib.load("model.joblib")
    while input("\nEnter = nagrywaj, k = koniec: ") != "k":
        print("Graj!")
        x = sd.rec(int(SECONDS * FS), samplerate=FS, device=DEVICE, mapping=[CHANNEL])
        sd.wait()
        print(recognize(x[:, 0].astype(float), model))
