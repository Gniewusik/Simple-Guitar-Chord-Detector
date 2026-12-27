"""Własne implementacje cos() i log2() (skrypt MeNu, rozdział 14).

cos(x)  - dwie osobne metody: tablica LUT oraz szereg Taylora,
log2(x) - rozkład x = a * 2^n i przybliżenie log2(a) dla 1 <= a < 2.

Moduł nie używa np.cos, np.sin ani np.log*. Funkcje biblioteczne służą
tylko jako odniesienie w testach błędów:  python my_math.py
"""

import numpy as np

PI = 3.141592653589793
LN2 = 0.6931471805599453


# ---------------------------------------------------------------- cos(x)

def _reduce_angle(x):
    """Sprowadza kąt do [0, pi/2]. Zwraca (kąt, znak), cos(x) = znak * cos(kąt)."""
    t = np.mod(np.asarray(x, dtype=float), 2 * PI)
    t = np.where(t > PI, 2 * PI - t, t)          # cos(2*pi - t) = cos(t)
    second_quarter = t > PI / 2                  # cos(pi - t) = -cos(t)
    return np.where(second_quarter, PI - t, t), np.where(second_quarter, -1.0, 1.0)


def _taylor_poly(t, degree):
    """1 - t^2/2! + t^4/4! - ...  (wzór 14.4; w skrypcie zamiast 1 jest omyłkowo x)."""
    result = np.ones_like(t)
    term = np.ones_like(t)
    for k in range(2, degree + 1, 2):
        term = -term * t * t / ((k - 1) * k)
        result = result + term
    return result


def cos_taylor(x, degree=8):
    """cos(x) z szeregu Taylora; degree = najwyższa potęga (parzysta)."""
    if degree < 0 or degree % 2:
        raise ValueError("degree musi być parzyste i nieujemne")
    t, sign = _reduce_angle(x)
    return sign * _taylor_poly(t, degree)


_lut_cache = {}


def _cos_table(size):
    """Wartości cos w size+1 równoodległych węzłach przedziału [0, pi/2]."""
    if size not in _lut_cache:
        nodes = np.arange(size + 1) * (PI / 2 / size)
        _lut_cache[size] = _taylor_poly(nodes, 20)
    return _lut_cache[size]


def cos_lut(x, size=256, interpolate=True):
    """cos(x) z tablicy LUT dla ćwiartki okresu.

    interpolate=True  - interpolacja liniowa między węzłami,
    interpolate=False - wartość z najbliższego węzła.
    """
    if size < 1:
        raise ValueError("size musi być >= 1")
    table = _cos_table(size)
    t, sign = _reduce_angle(x)
    position = t * (size / (PI / 2))
    if not interpolate:
        index = np.minimum(np.floor(position + 0.5).astype(int), size)
        return sign * table[index]
    index = np.minimum(np.floor(position).astype(int), size - 1)
    fraction = position - index
    return sign * (table[index] + fraction * (table[index + 1] - table[index]))


# --------------------------------------------------------------- log2(x)

def _split_power(x):
    """Rozkład x = a * 2^n, 1 <= a < 2 (wzór 14.35), także dla x < 1."""
    a = np.array(x, dtype=float)
    if not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError("log2 wymaga skończonych liczb dodatnich")
    n = np.zeros(a.shape)
    while np.any(mask := a >= 2):
        a = np.where(mask, a / 2, a)
        n = n + mask
    while np.any(mask := a < 1):
        a = np.where(mask, a * 2, a)
        n = n - mask
    return a, n


def _ln1p_classic(y):                            # wzór 14.38
    return y * (6 + y) / (6 + 4 * y)


def _ln1p_ls(y):                                 # wzór 14.39
    return y * (6 + 0.7662 * y) / (5.9897 + 3.7658 * y)


def _ln1p_pade(y):                               # wzór 14.40
    z = y / (2 + y)
    return 2 * z * (15 - 4 * z * z) / (15 - 9 * z * z)


# Uwaga: w skrypcie we wzorach 14.38 i 14.39 brakuje czynnika y
# (jest w listingu 14.10).
_LOG2_METHODS = {
    "pade": lambda y: _ln1p_pade(y) / LN2,
    "ls": lambda y: _ln1p_ls(y) / LN2,
    "classic": lambda y: _ln1p_classic(y) / LN2,
    "linear": lambda y: y,                       # celowo zgrubne: log2(a) ~ a - 1
}


def log2(x, method="pade"):
    """log2(x) = n + log2(a) (wzór 14.37); method: pade, ls, classic, linear."""
    if method not in _LOG2_METHODS:
        raise ValueError(f"nieznana metoda: {method}")
    a, n = _split_power(x)
    return n + _LOG2_METHODS[method](a - 1)


# ---------------------------------------------------------- testy błędów

def _run_tests():
    angles = np.linspace(-4 * PI, 4 * PI, 400_001)
    numbers = np.concatenate([np.linspace(0.05, 5, 200_001),
                              np.linspace(5, 5000, 200_001)])

    # (nazwa, funkcja, dopuszczalny błąd maksymalny)
    cos_cases = [
        ("LUT 256, interpolacja", lambda x: cos_lut(x, 256), 1e-5),
        ("LUT 64, interpolacja", lambda x: cos_lut(x, 64), 1e-4),
        ("LUT 8, bez interpolacji", lambda x: cos_lut(x, 8, False), 0.1),
        ("Taylor st. 8", lambda x: cos_taylor(x, 8), 3e-5),
        ("Taylor st. 6", lambda x: cos_taylor(x, 6), 1e-3),
        ("Taylor st. 4", lambda x: cos_taylor(x, 4), 2.1e-2),
        ("Taylor st. 2", lambda x: cos_taylor(x, 2), 0.24),
    ]
    log_cases = [
        ("Pade (14.40)", "pade", 4e-5),
        ("LS (14.39)", "ls", 7e-4),
        ("klasyczny (14.38)", "classic", 1e-2),
        ("liniowy a-1", "linear", 0.09),
    ]

    print(f"{'cos(x)':<26}{'błąd maks.':>12}{'limit':>10}")
    for name, function, limit in cos_cases:
        error = np.max(np.abs(function(angles) - np.cos(angles)))
        print(f"{name:<26}{error:>12.2e}{limit:>10.1e}")
        assert error < limit, name

    # Błąd log2 przeliczony na wysokość dźwięku: 1 oktawa = 1200 centów.
    print(f"\n{'log2(x)':<26}{'błąd maks.':>12}{'limit':>10}{'centy':>9}")
    for name, method, limit in log_cases:
        error = np.max(np.abs(log2(numbers, method) - np.log2(numbers)))
        print(f"{name:<26}{error:>12.2e}{limit:>10.1e}{1200 * error:>9.2f}")
        assert error < limit, name

    # Wartości szczególne i przykład ze skryptu (14.46).
    for cosine in (cos_lut, lambda x: cos_taylor(x, 12)):
        assert np.allclose(cosine([0, PI / 2, PI, 3 * PI / 2, 2 * PI]),
                           [1, 0, -1, 0, 1], atol=1e-8)
    powers = np.arange(-10, 11)
    for method in _LOG2_METHODS:
        assert np.array_equal(log2(2.0 ** powers, method), powers)
    assert abs(log2(71) - 6.149747119504682) < 1e-6
    for bad in (0, -1, np.nan, np.inf):
        try:
            log2(bad)
        except ValueError:
            continue
        raise AssertionError(f"log2({bad}) powinno zgłosić błąd")

    print("\nWszystkie testy OK")


if __name__ == "__main__":
    _run_tests()
