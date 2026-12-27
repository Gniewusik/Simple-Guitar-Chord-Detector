"""Ekstrakcja cech: 12-elementowa chroma fragmentu nagrania.

okno Hanninga -> FFT -> średnie widmo mocy -> klasy dźwięków (0 = C) -> suma = 1

Funkcje cos i log2 wybiera się w FeatureConfig: własne (my_math) albo numpy.
Test na syntetycznych akordach:  python features.py
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import soundfile as sf

import my_math

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
A4_HZ = 440.0

COS_FUNCTIONS = {
    "numpy": np.cos,
    "lut256": lambda x: my_math.cos_lut(x, 256),
    "lut8": lambda x: my_math.cos_lut(x, 8, interpolate=False),
    "taylor8": lambda x: my_math.cos_taylor(x, 8),
    "taylor2": lambda x: my_math.cos_taylor(x, 2),
}
LOG2_FUNCTIONS = {
    "numpy": np.log2,
    "pade": lambda x: my_math.log2(x, "pade"),
    "ls": lambda x: my_math.log2(x, "ls"),
    "classic": lambda x: my_math.log2(x, "classic"),
    "linear": lambda x: my_math.log2(x, "linear"),
}


@dataclass(frozen=True)
class FeatureConfig:
    """Parametry chromy; domyślnie własne funkcje w dokładnej wersji."""

    n_fft: int = 16384          # przy 48 kHz prążek ma 2,93 Hz
    f_min: float = 80.0
    f_max: float = 2000.0
    cos: str = "lut256"
    log2: str = "pade"


@lru_cache(maxsize=None)
def hann_window(n_fft, cos="lut256"):
    """Okno Hanninga h(i) = 0,5 - 0,5 cos(2 pi (i - 0,5) / N), i = 1..N (tab. 14.2)."""
    i = np.arange(1, n_fft + 1)
    window = 0.5 - 0.5 * COS_FUNCTIONS[cos](2 * my_math.PI * (i - 0.5) / n_fft)
    window.setflags(write=False)
    return window


@lru_cache(maxsize=None)
def pitch_classes(fs, config):
    """Numery prążków z pasma [f_min, f_max] i ich klasy dźwięku (0 = C)."""
    frequencies = np.arange(config.n_fft // 2 + 1) * fs / config.n_fft
    bins = np.flatnonzero((frequencies >= config.f_min) & (frequencies <= config.f_max))
    semitones = 12 * LOG2_FUNCTIONS[config.log2](frequencies[bins] / A4_HZ)
    classes = (np.floor(semitones + 0.5).astype(int) + 9) % 12
    return bins, classes


def mean_power_spectrum(x, config=FeatureConfig()):
    """Średnie widmo mocy z ramek o długości N i przesuwie N/2."""
    x = np.asarray(x, dtype=float)
    n_fft = config.n_fft
    if x.ndim != 1:
        raise ValueError("oczekiwano sygnału mono")
    if len(x) < n_fft:
        raise ValueError(f"sygnał ma {len(x)} próbek, a ramka {n_fft}")
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[:: n_fft // 2]
    spectrum = np.fft.rfft(frames * hann_window(n_fft, config.cos), axis=1)
    return np.mean(np.abs(spectrum) ** 2, axis=0)


def chroma(x, fs, config=FeatureConfig()):
    """Udział mocy w 12 klasach dźwięku (C, C#, ..., B); suma = 1."""
    power = mean_power_spectrum(x, config)
    bins, classes = pitch_classes(fs, config)
    result = np.bincount(classes, weights=power[bins], minlength=12)
    total = result.sum()
    if total <= 0:
        raise ValueError("brak energii w analizowanym paśmie (cisza)")
    return result / total


def extract_features(index, folder, config=FeatureConfig()):
    """Chroma wszystkich uderzeń z index.csv, w tej samej kolejności: (n, 12)."""
    result = np.empty((len(index), 12))
    for path, rows in index.reset_index(drop=True).groupby("file"):
        x, fs = sf.read(folder / path)
        for row in rows.itertuples():
            result[row.Index] = chroma(x[row.start : row.stop], fs, config)
    return result


# ---------------------------------------------------------------- testy

# Struny E2 A2 D3 G3 B3 E4: numer progu albo None (struna nie gra).
_SHAPES = {
    "C": (None, 3, 2, 0, 1, 0), "G": (3, 2, 0, 0, 0, 3),
    "D": (None, None, 0, 2, 3, 2), "A": (None, 0, 2, 2, 2, 0),
    "E": (0, 2, 2, 1, 0, 0), "Am": (None, 0, 2, 2, 1, 0),
    "Em": (0, 2, 2, 0, 0, 0), "Dm": (None, None, 0, 2, 3, 1),
}
_OPEN_STRINGS = (40, 45, 50, 55, 59, 64)          # numery MIDI


def _synthetic_chord(name, fs):
    """1 s akordu: 5 harmonicznych każdej struny o malejącej amplitudzie."""
    t = np.arange(fs) / fs
    x = np.zeros(fs)
    for string, fret in zip(_OPEN_STRINGS, _SHAPES[name]):
        if fret is not None:
            f0 = A4_HZ * 2 ** ((string + fret - 69) / 12)
            for h in range(1, 6):
                x += np.sin(2 * np.pi * h * f0 * t + h * string) / h ** 2
    return x * np.exp(-2 * t)


def _run_tests():
    fs = 48000
    accurate = FeatureConfig()
    reference = FeatureConfig(cos="numpy", log2="numpy")

    # Pojedyncze tony C3..B5 trafiają do właściwej klasy.
    t = np.arange(fs) / fs
    for midi in range(48, 84):
        tone = np.sin(2 * np.pi * A4_HZ * 2 ** ((midi - 69) / 12) * t)
        assert np.argmax(chroma(tone, fs)) == midi % 12, midi

    # Trzy najsilniejsze klasy to dokładnie dźwięki akordu.
    for name, shape in _SHAPES.items():
        expected = {(s + f) % 12 for s, f in zip(_OPEN_STRINGS, shape) if f is not None}
        x = _synthetic_chord(name, fs)
        c = chroma(x, fs, accurate)
        top = np.argsort(-c)[:3]
        print(f"{name:<3}", "  ".join(f"{NOTE_NAMES[i]}: {c[i]:.2f}" for i in top))
        assert set(top.tolist()) == expected, name
        assert abs(c.sum() - 1) < 1e-12 and np.all(c >= 0)
        assert np.max(np.abs(c - chroma(x, fs, reference))) < 1e-4, name

    # Głośność nie zmienia chromy.
    x = _synthetic_chord("C", fs)
    assert np.allclose(chroma(x, fs), chroma(0.01 * x, fs))

    for bad in (np.zeros(fs), np.ones(100), np.ones((fs, 2))):
        try:
            chroma(bad, fs)
        except ValueError:
            continue
        raise AssertionError("niepoprawny sygnał powinien zgłosić błąd")

    print("\nWszystkie testy OK")


if __name__ == "__main__":
    _run_tests()
