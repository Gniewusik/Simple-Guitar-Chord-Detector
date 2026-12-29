"""Chroma: 12 liczb mówiących, ile energii jest w dźwiękach C, C#, ..., B."""

import numpy as np
import soundfile as sf

import my_math

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Przełącznik: własne funkcje albo numpy
COS = {
    "numpy": np.cos,
    "lut256": my_math.cos_lut,
    "lut8": lambda x: my_math.cos_lut(x, 8, False),
    "taylor8": my_math.cos_taylor,
    "taylor2": lambda x: my_math.cos_taylor(x, 2),
}
LOG2 = {
    "numpy": np.log2,
    "pade": my_math.log2,
    "ls": lambda x: my_math.log2(x, "ls"),
    "classic": lambda x: my_math.log2(x, "classic"),
    "linear": lambda x: my_math.log2(x, "linear"),
}


def chroma(x, fs, N=16384, cos="lut256", log2="pade"):
    """Zamienia fragment dźwięku na 12 liczb.

    Skrypt: rozdz. 16.2.3, średnie widmo jako cechy (s. 332-333);
    rozdz. 14.6, okno Hanninga (s. 288); rozdz. 14.4, log2 (s. 284).
    Podziału na 12 dźwięków (chromy) w skrypcie nie ma.
    """
    # okno Hanninga: rozdz. 14.6, tabela 14.2
    i = np.arange(1, N + 1)
    window = 0.5 - 0.5 * COS[cos](2 * np.pi * (i - 0.5) / N)

    # średnie widmo mocy, przesuw N/2
    power = 0
    for start in range(0, len(x) - N + 1, N // 2):
        power = power + np.abs(np.fft.rfft(window * x[start:start + N])) ** 2

    # prążki 80-2000 Hz -> klasa dźwięku (0 = C)
    f = np.arange(N // 2 + 1) * fs / N
    band = (f >= 80) & (f <= 2000)
    n = 12 * LOG2[log2](f[band] / 440)
    note = (np.round(n).astype(int) + 9) % 12

    result = np.bincount(note, power[band], minlength=12)
    return result / result.sum()


def extract_features(index, **options):
    """Chroma wszystkich uderzeń z index.csv. Skrypt: rozdz. 16.2.3, ekstrakcja cech."""
    result = []
    for file, rows in index.groupby("file", sort=False):
        x, fs = sf.read(file)
        for start, stop in zip(rows["start"], rows["stop"]):
            result.append(chroma(x[start:stop], fs, **options))
    return np.array(result)
