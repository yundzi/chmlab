"""Лабораторная работа 1 — число решений и чувствительность.

Запуск: python3 lab1.py
Быстрый запуск без замеров: python3 lab1.py --quick
"""

import argparse
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction
from functools import cache
from math import ceil, log10
from pathlib import Path
from statistics import linear_regression, median
from time import perf_counter
from timeit import repeat

Point = tuple[int, int, int]
SPARSE_SIZE = 500
ROOT = Path(__file__).resolve().parent
LIMIT = 60


# 1. Полный и разреженный перебор


def repeated_power(a: int, y: int, b: int) -> int:
    remainder = 1
    for _ in range(y):
        remainder = (remainder * a) % b
    return remainder


def count_naive(a: int, b: int, c: int) -> int:
    return sum(repeated_power(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    remainder = 1
    matches = int(remainder == c)
    for _ in range(1, b):
        remainder = (remainder * a) % b
        matches += remainder == c
    return matches


def sparse_exponents(b: int) -> set[int]:
    return {i * (b - 1) // (SPARSE_SIZE - 1) for i in range(SPARSE_SIZE)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(repeated_power(a, y, b) == c for y in sparse_exponents(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_exponents(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    selected = sparse_exponents(b)
    remainder = 1
    matches = int(remainder == c)  # Zero is always selected.
    for y in range(1, b):
        remainder = (remainder * a) % b
        matches += y in selected and remainder == c
    return matches


DENSE = (count_naive, count_fastpow, count_iter)
SPARSE = (count_sp_naive, count_sp_fastpow, count_sp_iter)
CHECKS = ((2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 3), (0, 7, 0, 6), (0, 7, 1, 1))
POINTS = (
    (2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1),
    (1, 7, 1), (2, 11, 0), (3, 13, 1), (5, 13, 7), (0, 17, 1),
)


def check_counts():
    print("\nПроверочная таблица: (a, b, c) | наивный | pow | итеративный")
    for a, b, c, expected in CHECKS:
        values = [method(a, b, c) for method in DENSE]
        assert values == [expected] * 3, (a, b, c, values)
        print((a, b, c), *values, sep=" | ")
    for b in range(2, 18):
        for a in range(b):
            for c in range(b):
                assert count_naive(a, b, c) == count_fastpow(a, b, c) == count_iter(a, b, c)
    for b in (2, 7, 499, 500, 501, 10**3, 10**4, 10**5):
        for a, c in ((0, 0), (2 % b, 1), (b - 1, b - 1)):
            assert count_sp_naive(a, b, c) == count_sp_fastpow(a, b, c) == count_sp_iter(a, b, c)
    assert count_sp_fastpow(1, 10**12, 1) == 500
    print("Дополнительно проверены 1784 полные и 24 разреженные точки.")


# 2. Чувствительность


def neighbors(p: Point) -> Iterator[tuple[str, Point]]:
    a, b, c = p
    for step, sign in ((-1, "−"), (1, "+")):
        yield f"a{sign}", ((a + step) % b, b, c)
        yield f"c{sign}", (a, b, (c + step) % b)
        new_b = b + step
        if new_b >= 2:
            yield f"b{sign}", (a % new_b, new_b, c % new_b)


def sensitivity(p: Point, q: Point, n: int, m: int) -> Fraction:
    parameter_change = max(
        Fraction(abs(after - before), max(abs(before), 1))
        for before, after in zip(p, q, strict=True)
    )
    return Fraction(abs(m - n), max(n, 1)) / parameter_change


@cache
def frequencies(a, b):
    return Counter(pow(a, y, b) for y in range(b))


def dense_count(a, b, c):
    return frequencies(a, b)[c]


def perturbations(p, count):
    n = count(*p)
    for direction, q in neighbors(p):
        if q != p:
            m = count(*q)
            yield direction, q, m, sensitivity(p, q, n, m) if n != m else Fraction(0)


def study():
    directions = ("a−", "a+", "b−", "b+", "c−", "c+")
    print("\nДесять точек: p | N(p) | шаг | p' | N(p') | κ")
    for p in POINTS:
        direction, q, m, score = max(perturbations(p, dense_count), key=lambda row: row[3])
        print(p, dense_count(*p), direction, q, m, score, sep=" | ")

    rows = ["# Возмущения параметров", "",
            "**Таблица А1. Число решений после каждого шага.**",
            "Для изменения модуля указана также приведённая точка.", "",
            "| $p$ | $N(p)$ | $a_-$ | $a_+$ | $b_-$ | $b_+$ | $c_-$ | $c_+$ |",
            "|---|---:|---:|---:|---|---|---:|---:|"]
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                p = (a, b, c)
                values = {move: f"{q} → {m}" if move.startswith("b") else str(m)
                          for move, q, m, _ in perturbations(p, dense_count)}
                rows.append("| " + " | ".join((str(p), str(dense_count(*p)),
                                               *(values[move] for move in directions))) + " |")
    (ROOT / "perturbations.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    histogram = Counter()
    changed = {}
    best = Fraction(0)
    maximizers = []
    stable = None
    for b in range(2, 51):
        changes = 0
        for a in range(b):
            for c in range(b):
                p = (a, b, c)
                histogram[dense_count(*p)] += 1
                score = max(row[3] for row in perturbations(p, dense_count))
                changes += score > 0
                if score > best:
                    best, maximizers = score, [p]
                elif score == best:
                    maximizers.append(p)
                if stable is None and b > 2 and score == 0:
                    stable = p
        changed[b] = 100 * changes / b**2
    print(f"\nb ≤ 50: всего {sum(histogram.values())}, N = 0: {histogram[0]}, "
          f"N ≥ 2: {sum(freq for n, freq in histogram.items() if n >= 2)}")
    print(f"Максимум κ = {best}: {maximizers}. Устойчивая точка: {stable}.")
    print("Разреженная модель: p | N(p) | S(a−, a+, b−, b+, c−, c+) | κ")
    for b in (10**6, 10**9, 10**12):
        for c in (1, 0):
            p = (2, b, c)
            scores = {move: score for move, _, _, score in perturbations(p, count_sp_fastpow)}
            print(p, count_sp_fastpow(*p), ", ".join(str(scores[move]) for move in directions),
                  max(scores.values()), sep=" | ")
    return histogram, changed


# 3. Замеры


def measure(method, b):
    start = perf_counter()
    method(2, b, 1)
    elapsed = perf_counter() - start
    if elapsed >= 0.5:
        return elapsed
    calls = max(1, ceil(0.03 / elapsed))
    samples = repeat(lambda: method(2, b, 1), number=calls, repeat=3)
    return median(samples) / calls


def timed_run(method, b):
    return float(subprocess.check_output(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--measure", method.__name__, str(b)],
        timeout=LIMIT, text=True,
    ))


def benchmarks():
    print("\nПолный перебор, с: b | наивный | pow | итеративный")
    dense = {}
    for b in (100, 300, 1000, 3000, 10**4):
        times = tuple(timed_run(method, b) for method in DENSE)
        dense[b] = times
        print(b, *(f"{value:.5g}" for value in times), sep=" | ", flush=True)
    slopes = [linear_regression([log10(b) for b in dense], [log10(t) for t in series]).slope
              for series in zip(*dense.values())]
    naive, fast, iterative = dense[10**4]
    print("Наклоны:", ", ".join(f"{slope:.3f}" for slope in slopes))
    forecast = naive * (10**5 * (10**5 - 1)) / (10**4 * (10**4 - 1))
    print(f"При b = 10000: наивный / итеративный = {naive / iterative:.0f}; "
          f"наивный / pow = {naive / fast:.0f}. Прогноз наивного для 100000: {forecast:.1f} с.")

    print("\nРазреженный перебор, с: b | наивный | pow | итеративный")
    previous = {}
    for b in (10**3, 10**5, 10**7, 10**9, 10**12, 10**15):
        cells = []
        for method in SPARSE:
            work = sum(sparse_exponents(b)) if method is count_sp_naive else b - 1
            if method in previous:
                old_work, elapsed = previous[method]
                forecast = elapsed * work / old_work
                if forecast > LIMIT:
                    cells.append(f"не выполнять (~{forecast:.3g})")
                    continue
            try:
                seconds = timed_run(method, b)
            except subprocess.TimeoutExpired:
                cells.append(f"не выполнять (>{LIMIT} с)")
            else:
                cells.append(f"{seconds:.5g}")
                if method is not count_sp_fastpow:
                    previous[method] = work, seconds
        print(b, *cells, sep=" | ", flush=True)
    return dense


# 4. Графики


def make_plots(histogram, changed, dense):
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("\nДля обновления графиков установите matplotlib. Расчёты выполнены.")
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, ax, name, title, xlabel, ylabel):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(folder / name, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(sorted(histogram), [histogram[n] for n in sorted(histogram)])
    ax.set_yscale("log")
    save(fig, ax, "solution-histogram.svg", "Распределение числа решений",
         "Число решений N", "Число точек")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(changed), list(changed.values()), ".-")
    ax.set_ylim(0, 105)
    save(fig, ax, "changed-fraction.svg", "Чувствительные точки", "Модуль b", "Доля точек, %")

    if dense is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        for method, times in zip(DENSE, zip(*dense.values())):
            ax.loglog(list(dense), times, "o-", label=method.__name__)
        ax.legend()
        save(fig, ax, "dense-times.svg", "Время полного перебора", "Модуль b", "Время, с")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="пропустить замеры времени")
    parser.add_argument("--measure", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        name, b = args.measure
        methods = {method.__name__: method for method in (*DENSE, *SPARSE)}
        print(measure(methods[name], int(b)))
        return
    check_counts()
    histogram, changed = study()
    make_plots(histogram, changed, None if args.quick else benchmarks())


if __name__ == "__main__":
    main()
