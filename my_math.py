"""Własne cos i log2 (skrypt MeNu, rozdział 14). Test błędów: python my_math.py"""

import numpy as np

PI = 3.141592653589793
LN2 = 0.6931471805599453


def taylor(t, degree):
    """cos z szeregu Taylora: 1 - t^2/2! + t^4/4! - ... (wzór 14.4)"""
    result = 1.0
    term = 1.0
    for k in range(2, degree + 1, 2):
        term = -term * t * t / ((k - 1) * k)
        result = result + term
    return result


def reduce_angle(x):
    """Zamienia dowolny kąt na kąt z [0, pi/2] i znak cosinusa."""
    t = np.mod(x, 2 * PI)
    t = np.where(t > PI, 2 * PI - t, t)
    sign = np.where(t > PI / 2, -1, 1)
    t = np.where(t > PI / 2, PI - t, t)
    return t, sign


def cos_taylor(x, degree=8):
    t, sign = reduce_angle(x)
    return sign * taylor(t, degree)


def cos_lut(x, size=256, interpolate=True):
    """cos z tablicy wartości w size+1 punktach przedziału [0, pi/2]."""
    step = PI / 2 / size
    table = taylor(np.arange(size + 2) * step, 20)
    t, sign = reduce_angle(x)
    if not interpolate:
        return sign * table[np.round(t / step).astype(int)]
    i = np.floor(t / step).astype(int)
    fraction = t / step - i
    return sign * (table[i] + fraction * (table[i + 1] - table[i]))


def log2(x, method="pade"):
    """log2(x) = n + log2(a), gdzie x = a * 2^n i 1 <= a < 2 (wzory 14.35-14.42)."""
    a = np.array(x, dtype=float)
    n = np.zeros(a.shape)
    while np.any(a >= 2):
        n = n + (a >= 2)
        a = np.where(a >= 2, a / 2, a)
    while np.any(a < 1):
        n = n - (a < 1)
        a = np.where(a < 1, a * 2, a)

    y = a - 1
    z = y / (2 + y)
    if method == "pade":            # 14.40
        return n + 2 * z * (15 - 4 * z**2) / (15 - 9 * z**2) / LN2
    if method == "ls":              # 14.39 (w skrypcie brakuje czynnika y)
        return n + y * (6 + 0.7662 * y) / (5.9897 + 3.7658 * y) / LN2
    if method == "classic":         # 14.38 (jak wyżej)
        return n + y * (6 + y) / (6 + 4 * y) / LN2
    return n + y                    # "linear": celowo słabe log2(a) = a - 1


if __name__ == "__main__":
    x = np.linspace(-10, 10, 100001)
    print("Największy błąd cos:")
    print("  LUT 256        ", np.max(np.abs(cos_lut(x) - np.cos(x))))
    print("  LUT 8 bez int. ", np.max(np.abs(cos_lut(x, 8, False) - np.cos(x))))
    for degree in (2, 4, 6, 8):
        print(f"  Taylor st. {degree}   ", np.max(np.abs(cos_taylor(x, degree) - np.cos(x))))

    x = np.linspace(0.05, 5000, 100001)
    print("Największy błąd log2:")
    for method in ("pade", "ls", "classic", "linear"):
        print(f"  {method:<15}", np.max(np.abs(log2(x, method) - np.log2(x))))
