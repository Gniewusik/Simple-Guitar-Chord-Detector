"""Znajduje uderzenia w nagraniach, nadaje etykiety i zapisuje index.csv.

python 01_prepare_data.py                  - przetwarza nagrania z config.toml
python 01_prepare_data.py --test           - test na sztucznym nagraniu

Etykiety wynikają z kolejności uderzeń, więc po usunięciu uderzeń błędnych
(z dziennika) musi zostać dokładnie cykle x akordy x uderzenia = 160.
index.csv wskazuje próbki w oryginalnych plikach; nagrania nie są kopiowane.
"""

import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

FS = 48000
FRAME = FS // 100               # ramka 10 ms
FRAGMENT = (0.1, 1.1)           # analizowany fragment [s] po ataku

RISE_DB = 12                    # próg energii: tyle poniżej szczytu uderzenia
SUSTAIN_DB = 30                 # o tyle fragment może być cichszy od typowego
MIN_GAP_S = 3.0                 # najmniejszy odstęp między uderzeniami

MAX_AMPLITUDE = 0.99
FLAT_RUN = 4                    # tyle równych próbek na szczycie = przesterowanie


class DataError(Exception):
    """Nagranie albo dziennik nie zgadza się z założeniami."""


# ------------------------------------------------------- detekcja uderzeń

def detect_attacks(x):
    """Zwraca numery próbek, od których zaczynają się uderzenia."""
    count = len(x) // FRAME
    first, last = (round(s * FS / FRAME) for s in FRAGMENT)
    if count <= last + 10:
        return np.array([], dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view
    power = np.mean(x[: count * FRAME].reshape(count, FRAME) ** 2, axis=1)
    level = 10 * np.log10(power + 1e-12)

    # Dla ramek k: szczyt w ciągu 300 ms od k oraz średnia energia fragmentu,
    # który zostałby wycięty, gdyby atak był w k.
    k = np.arange(10, count - last)
    peak = windows(level, 30).max(axis=1)[k]
    total = np.r_[0, np.cumsum(power)]
    sustain = 10 * np.log10((total[k + last] - total[k + first]) / (last - first) + 1e-12)
    before = np.median(windows(level, 10), axis=1)[k - 10]

    # Atak: poziom przekracza próg liczony od szczytu tego uderzenia. Warunek
    # peak > sustain odrzuca szelest palców tuż przed właściwym uderzeniem.
    threshold = peak - RISE_DB
    attack = ((level[k] >= threshold) & (level[k - 1] < threshold)
              & (before < threshold) & (peak > sustain))
    if not np.any(attack):
        return np.array([], dtype=int)
    k, sustain = k[attack], sustain[attack]
    same = np.r_[False, np.diff(k) < 20]         # ten sam atak: zostaje początek
    k, sustain = k[~same], sustain[~same]

    # Uderzenie musi wybrzmiewać (trzaski przy tłumieniu odpadają), a w promieniu
    # MIN_GAP_S zostaje tylko najmocniejsze.
    typical = np.percentile(sustain, 75)
    chosen = []
    for i in np.argsort(-sustain):
        far = all(abs(k[i] - c) * FRAME >= MIN_GAP_S * FS for c in chosen)
        if sustain[i] > typical - SUSTAIN_DB and far:
            chosen.append(k[i])
    return np.sort(np.array(chosen, dtype=int)) * FRAME


def is_clipped(x, file_peak):
    """Przesterowanie: |x| > 0,99 albo płaski szczyt na poziomie maksimum pliku."""
    if np.max(np.abs(x)) > MAX_AMPLITUDE:
        return True
    flat = (np.abs(np.diff(x)) < 1e-4 * file_peak) & (np.abs(x[1:]) > 0.999 * file_peak)
    runs = np.convolve(flat, np.ones(FLAT_RUN - 1), "valid")
    return bool(np.any(runs > FLAT_RUN - 1.5))


# ------------------------------------------------------------- etykiety

def label_attacks(x, name, errors, config):
    """Tabela uderzeń jednego nagrania: (przyjęte, odrzucone za przesterowanie)."""
    attacks = detect_attacks(x)
    unknown = sorted(set(errors) - set(range(1, len(attacks) + 1)))
    if unknown:
        raise DataError(f"{name}: w dzienniku są nieistniejące ataki {unknown} "
                        f"(wykryto {len(attacks)})")

    cycles, chords, strokes = config["cycles"], config["chords"], config["strokes"]
    expected = len(cycles) * len(chords) * strokes
    good = [(n, a) for n, a in enumerate(attacks, 1) if n not in errors]
    if len(good) != expected:
        gaps = np.diff(attacks) / FS
        usual = np.median(gaps) if len(gaps) else 0
        odd = [f"nr {i + 1}->{i + 2} ({attacks[i] / FS:.1f} s, odstęp {g:.1f} s)"
               for i, g in enumerate(gaps) if abs(g - usual) > 1]
        raise DataError(
            f"{name}: zostało {len(good)} uderzeń zamiast {expected} "
            f"(wykryto {len(attacks)}, w dzienniku {len(errors)}). "
            f"Nietypowe odstępy: {', '.join(odd[:10]) or 'brak'}")

    peak = np.max(np.abs(x))
    rows = []
    for i, (number, attack) in enumerate(good):
        cycle, rest = divmod(i, len(chords) * strokes)
        chord, stroke = divmod(rest, strokes)
        start, stop = (attack + round(s * FS) for s in FRAGMENT)
        played = x[attack:stop]
        rows.append({
            "recording": name,
            "attack": number,
            "cycle": cycle + 1,
            "chord": chords[chord],
            "stroke": stroke + 1,
            "dynamics": cycles[cycle]["dynamics"][stroke],
            "technique": cycles[cycle]["technique"],
            "attack_s": round(attack / FS, 2),
            "start": start,
            "stop": stop,
            "peak_dbfs": round(20 * np.log10(np.max(np.abs(played))), 1),
            "clipped": is_clipped(played, peak),
        })
    table = pd.DataFrame(rows)
    clipped = table.pop("clipped")
    return table[~clipped], table[clipped]


# ------------------------------------------------------ pliki wejściowe

def load_config(path):
    with open(path, "rb") as file:
        config = tomllib.load(file) # odczytuje config.toml i wpisuje go w liste
    for number, cycle in enumerate(config["cycles"], 1):
        if len(cycle["dynamics"]) != config["strokes"]:
            raise DataError(f"config: cykl {number} ma {len(cycle['dynamics'])} "
                            f"wartości dynamiki zamiast {config['strokes']}")
    return config




def load_errors(path, names):
    """Dziennik błędów jako {id nagrania: zbiór numerów ataków}."""
    errors = {name: set() for name in names}
    if path.exists():
        for row in pd.read_csv(path).itertuples():
            if row.plik not in errors:
                raise DataError(f"{path.name}: nieznane nagranie {row.plik!r}")
            errors[row.plik].add(int(row.nr_ataku))
    return errors


def load_recording(path):
    info = sf.info(path)
    if (info.samplerate, info.channels, info.subtype) != (FS, 1, "PCM_24"):
        raise DataError(f"{path.name}: oczekiwano mono 48 kHz/24 bit, jest "
                        f"{info.channels} kan., {info.samplerate} Hz, {info.subtype}")
    return sf.read(path)[0]


def prepare(config_path):
    config, folder = load_config(config_path), config_path.parent
    names = [r["id"] for r in config["recordings"]]
    errors = load_errors(folder / config["error_log"], names)

    tables = []
    for recording in config["recordings"]:
        name, path = recording["id"], folder / recording["file"]
        if not path.exists():
            print(f"{name}: brak pliku {recording['file']}, pomijam")
            continue
        accepted, clipped = label_attacks(load_recording(path), name, errors[name], config)
        accepted.insert(1, "file", recording["file"])
        accepted.insert(2, "session", recording["session"])
        accepted.insert(3, "channel", recording["channel"])
        tables.append(accepted)
        print(f"{name}: {len(accepted)} uderzeń, błędne: {len(errors[name])}, "
              f"przesterowane: {len(clipped)}")
        if len(clipped):
            counts = clipped["chord"].value_counts().reindex(config["chords"], fill_value=0)
            print("   odrzucone:", ", ".join(f"{c} {n}" for c, n in counts.items() if n))
    if not tables:
        raise DataError("nie znaleziono żadnego nagrania")

    index = pd.concat(tables, ignore_index=True)
    index.to_csv(folder / config["index"], index=False)
    print(f"Zapisano {config['index']}: {len(index)} uderzeń")


# ----------------------------------------------------------------- test

def _run_test():
    """160 uderzeń + 3 błędne + trzaski przy tłumieniu; każdy akord to inny ton."""
    rng = np.random.default_rng(0)
    chords = ["C", "G", "D", "A", "E", "Am", "Em", "Dm"]
    config = {"chords": chords, "strokes": 5,
              "cycles": [{"dynamics": list("abcde"), "technique": "t"}] * 4}
    tones = 200 + 50 * np.arange(8)
    played = [i // 5 % 8 for i in range(160)]
    errors = {1, 38, 100}                        # numery ataków w całym pliku
    for number in sorted(errors):
        played.insert(number - 1, 7 - played[number - 1])

    x = 1e-4 * rng.standard_normal((len(played) + 2) * 5 * FS)
    t = np.arange(3 * FS) / FS
    clipped_attack = 50
    begins = []
    for i, chord in enumerate(played):
        begin = int((5 * (i + 1) + rng.uniform(-0.2, 0.1)) * FS)
        begins.append(begin)
        tone = np.sin(2 * np.pi * tones[chord] * t) * np.exp(-t)
        tone *= 0.6 * 10 ** (rng.uniform(-20, 0) / 20)
        if i + 1 == clipped_attack:
            tone = np.clip(1.5 * tone / np.max(np.abs(tone)), -0.7, 0.7)
        x[begin : begin + len(t)] += tone
        if i % 10 == 0:                          # trzask po stłumieniu strun
            click = begin + int(rng.uniform(3.1, 4.5) * FS)
            x[click : click + 2400] += 0.1 * rng.standard_normal(2400)
        if i % 3 == 0:                           # szelest palców przed uderzeniem
            squeak = begin - int(rng.uniform(0.3, 0.9) * FS)
            x[squeak : squeak + 4800] += 0.002 * rng.standard_normal(4800)
    x = np.clip(x, -0.7, 0.7)

    attacks = detect_attacks(x)
    assert len(attacks) == len(begins)
    assert np.max(np.abs(attacks - begins)) <= 2 * FRAME

    accepted, clipped = label_attacks(x, "TEST", errors, config)
    assert len(accepted) + len(clipped) == 160
    assert clipped["attack"].tolist() == [clipped_attack]
    for row in accepted.itertuples():
        spectrum = np.abs(np.fft.rfft(x[row.start : row.stop]))
        assert chords[np.argmin(np.abs(tones - np.argmax(spectrum)))] == row.chord

    for wrong in (set(), {1, 38}, errors | {5}, errors | {999}):
        try:
            label_attacks(x, "TEST", wrong, config)
        except DataError:
            continue
        raise AssertionError(f"dziennik {wrong} powinien zgłosić błąd")
    assert len(detect_attacks(np.zeros(10 * FS))) == 0
    print("Test OK: 160 poprawnych etykiet, 3 błędne i 1 przesterowane odrzucone")


def main():
    parser = argparse.ArgumentParser(description="Przygotowanie nagrań akordów")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--test", action="store_true", help="test na sztucznym nagraniu")
    args = parser.parse_args()
    if args.test:
        _run_test()
        return
    try:
        prepare(args.config)
    except DataError as error:
        sys.exit(f"BŁĄD: {error}")


if __name__ == "__main__":
    main()
