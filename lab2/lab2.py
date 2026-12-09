"""Лабораторная работа 2. Поиск минимума без производной.

Запуск: python3 lab2.py
"""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import ceil, floor, isfinite, log10, sqrt, ulp
from pathlib import Path

Objective = Callable[[float], float]
Interval = tuple[float, float]
Probe = tuple[float, float]
Q = (sqrt(5) - 1) / 2


@dataclass(frozen=True)
class Step:
    interval: Interval
    probes: tuple[Probe, ...]
    kind: str


@dataclass(frozen=True)
class Result:
    x: float | None
    fx: float | None
    interval: Interval
    evaluations: int
    reason: str
    history: tuple[Step, ...]
    required_nodes: int | None = None

    @property
    def iterations(self) -> int:
        return max(0, len(self.history) - 1)


def midpoint(a: float, b: float) -> float:
    return a + (b - a) / 2


class Run:
    def __init__(self, f: Objective, a: float, b: float, eps: float | None, budget: int | None):
        if not (a < b and isfinite(b - a)):
            raise ValueError("a finite interval with a < b is required")
        if eps is not None and not (eps > 0 and isfinite(eps)):
            raise ValueError("eps must be positive and finite")
        if budget is not None and budget < 3:
            raise ValueError("budget must cover both endpoints and the final midpoint")
        if eps is None and budget is None:
            raise ValueError("specify accuracy or a budget")
        self.f = f
        self.eps = eps
        self.budget = budget
        self.cache: dict[float, float] = {}
        self.history = [Step((a, b), ((a, self.value(a)), (b, self.value(b))), "initial")]

    def value(self, x: float) -> float:
        if x not in self.cache:
            self.cache[x] = self.f(x)
        return self.cache[x]

    def can_probe(self, *points: float) -> bool:
        return self.budget is None or len(self.cache) + len(set(points).difference(self.cache)) < self.budget

    def precise(self, a: float, b: float) -> bool:
        return self.eps is not None and b - a <= 2 * self.eps

    def finish(self, a: float, b: float, reason: str) -> Result:
        x = midpoint(a, b)
        fx = self.value(x)
        if self.precise(a, b):
            reason = "accuracy"
        return Result(x, fx, (a, b), len(self.cache), reason, tuple(self.history))

    def compare(self, a: float, b: float, c: float, d: float, kind: str) -> tuple[float, float, bool]:
        fc, fd = self.value(c), self.value(d)
        keep_left = fc <= fd
        new_interval = (a, d) if keep_left else (c, b)
        self.history.append(Step(new_interval, ((c, fc), (d, fd)), kind))
        return (*new_interval, keep_left)


def grid(f: Objective, a: float, b: float, *, eps=None, budget=None, limit=100_000) -> Result:
    if not (a < b and isfinite(b - a)):
        raise ValueError("a finite interval with a < b is required")
    if eps is not None and not (eps > 0 and isfinite(eps)):
        raise ValueError("eps must be positive and finite")
    required = max(2, ceil((b - a) / eps) + 1) if eps is not None else None
    if budget is None and required is not None and required > limit:
        return Result(None, None, (a, b), 0, "grid_limit", (), required)
    run = Run(f, a, b, eps, budget)
    if run.precise(a, b):
        return run.finish(a, b, "accuracy")

    # A strictly smaller mesh avoids an equality at the floating-point tolerance.
    guarded = floor((b - a) / eps) + 2 if required is not None else None
    if budget is None:
        nodes = guarded if guarded <= limit else required
    else:
        nodes = min(budget - 1, guarded or budget - 1)
    points = [a + ((b - a) * (i / (nodes - 1))) for i in range(nodes - 1)] + [b]
    if any(left >= right for left, right in zip(points, points[1:])):
        return run.finish(a, b, "rounding")
    probes = tuple((x, run.value(x)) for x in points)
    best = min(range(nodes), key=lambda i: probes[i][1])
    left = points[max(0, best - 1)]
    right = points[min(nodes - 1, best + 1)]
    run.history.append(Step((left, right), probes, "grid"))
    reason = "budget" if budget is not None and (required is None or nodes < required) else "rounding"
    return run.finish(left, right, reason)


def dichotomy(f: Objective, a: float, b: float, *, eps=None, budget=None, delta=None) -> Result:
    run = Run(f, a, b, eps, budget)
    if delta is None:
        delta = eps / 4 if eps is not None else 1e-8
    if not (delta > 0 and isfinite(delta)):
        raise ValueError("delta must be positive and finite")
    while not run.precise(a, b):
        m = midpoint(a, b)
        c, d = m - delta, m + delta
        if not a < c < d < b:
            return run.finish(a, b, "rounding" if c == d else "resolution")
        if not run.can_probe(c, d):
            return run.finish(a, b, "budget")
        a, b, _ = run.compare(a, b, c, d, "dichotomy")
    return run.finish(a, b, "accuracy")


def golden(f: Objective, a: float, b: float, *, eps=None, budget=None) -> Result:
    run = Run(f, a, b, eps, budget)
    c, d = b - Q * (b - a), a + Q * (b - a)
    while not run.precise(a, b):
        if not a < c < d < b:
            return run.finish(a, b, "rounding")
        if not run.can_probe(c, d):
            return run.finish(a, b, "budget")
        a, b, keep_left = run.compare(a, b, c, d, "golden")
        if keep_left:
            c, d = b - Q * (b - a), c
        else:
            c, d = d, a + Q * (b - a)
    return run.finish(a, b, "accuracy")


def fibonacci(f: Objective, a: float, b: float, *, eps=None, budget=None) -> Result:
    run = Run(f, a, b, eps, budget)
    if run.precise(a, b):
        return run.finish(a, b, "accuracy")

    numbers = [0, 1, 1, 2]
    cap = budget - 2 if budget is not None else None
    while (cap is None or len(numbers) - 1 < cap) and (
        eps is None or 1.25 * ((b - a) / numbers[-1]) > 2 * eps
    ):
        numbers.append(numbers[-1] + numbers[-2])
    m = len(numbers) - 1
    h = (b - a) / numbers[m]
    c = a + (numbers[m - 2] / numbers[m]) * (b - a)
    d = a + (numbers[m - 1] / numbers[m]) * (b - a)
    center = midpoint(a, b)
    while m > 3 and not run.precise(a, b):
        if not a < c < d < b:
            return run.finish(a, b, "rounding")
        if not run.can_probe(c, d):
            return run.finish(a, b, "budget")
        a, b, keep_left = run.compare(a, b, c, d, "fibonacci")
        m -= 1
        center = c if keep_left else d
        if keep_left:
            c, d = a + (numbers[m - 2] / numbers[m]) * (b - a), c
        else:
            c, d = d, a + (numbers[m - 1] / numbers[m]) * (b - a)

    if not run.precise(a, b):
        u = center + h / 4
        if not a < center < u < b:
            return run.finish(a, b, "rounding")
        if not run.can_probe(center, u):
            return run.finish(a, b, "budget")
        a, b, _ = run.compare(a, b, center, u, "fibonacci_final")
    reason = "budget" if budget is not None and not run.precise(a, b) else "rounding"
    return run.finish(a, b, reason)


def parabola_vertex(points: tuple[Probe, Probe, Probe]) -> float | None:
    (x0, f0), (x1, f1), (x2, f2) = sorted(points)
    if not x0 < x1 < x2:
        return None
    s01 = (f1 - f0) / (x1 - x0)
    s12 = (f2 - f1) / (x2 - x1)
    q = (s12 - s01) / (x2 - x0)
    if not (q > 0 and isfinite(q)):
        return None
    return midpoint(x0, x1) - (s01 / q) / 2


def brent(f: Objective, a: float, b: float, *, eps: float) -> Result:
    run = Run(f, a, b, eps, None)
    if run.precise(a, b):
        return run.finish(a, b, "accuracy")
    x = a + (1 - Q) * (b - a)
    if not a < x < b:
        return run.finish(a, b, "rounding")
    # Keep the current best interior trial and two other interpolation samples.
    w, v = a, b
    run.value(x)
    while not run.precise(a, b):
        u = parabola_vertex(tuple((point, run.value(point)) for point in (x, w, v)))
        width = b - a
        margin = width / 16
        kind = "parabola"
        if not (u is not None and min(x, u) - a >= margin and b - max(x, u) >= margin
                and abs(u - x) >= max(ulp(x), eps / 8) and u not in run.cache):
            bound = a if x - a > b - x else b
            u = x + (1 - Q) * (bound - x)
            kind = "golden"
        c, d = sorted((x, u))
        if not a < c < d < b:
            return run.finish(a, b, "rounding")
        a, b, keep_left = run.compare(a, b, c, d, kind)
        winner = c if keep_left else d
        others = sorted({x, u, w, v} - {winner}, key=lambda point: (run.value(point), point))
        x, w, v = winner, *others[:2]
    return run.finish(a, b, "accuracy")


# Эксперименты и таблицы


ROOT = Path(__file__).resolve().parent
METHODS = {"Сетка": grid, "Дихотомия": dichotomy, "Золотое": golden, "Фибоначчи": fibonacci}
A, B, C, R = -2.0, 2.0, 0.37, 0.4
ACCURACIES = (1e-2, 1e-4, 1e-6)
BUDGETS = (10, 20, 40)
REASONS = {"accuracy": "точность", "budget": "бюджет", "rounding": "округление",
           "resolution": "предел шага", "grid_limit": "превышен лимит"}


@dataclass(frozen=True)
class Case:
    f: Objective
    minimum: float
    minimizers: tuple[float, float]

    def errors(self, x: float) -> tuple[float, float]:
        lo, hi = self.minimizers
        return max(lo - x, 0.0, x - hi), self.f(x) - self.minimum


BOUNDARY = r"f_{\mathrm{гр}}"
CASES = {
    "f_1": Case(lambda x: x, -2, (A, A)),
    "f_2": Case(lambda x: -x, -2, (B, B)),
    "f_3": Case(lambda x: (x - C)**2, 0, (C, C)),
    "f_4": Case(lambda x: abs(x - C), 0, (C, C)),
    "f_5": Case(lambda x: (x - C)**4, 0, (C, C)),
    "f_6": Case(lambda x: max(abs(x - C) - R, 0)**2, 0, (C - R, C + R)),
    "f_0": Case(lambda x: 1.0, 1, (A, B)),
    BOUNDARY: Case(lambda x: (x - B)**2, 0, (B, B)),
}
MULTIMODAL = Case(lambda x: min((x - 1.2)**2, (x + 0.8)**2 + 0.15), 0, (1.2, 1.2))


def fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.8g}"


def table(title: str, headers, rows) -> str:
    lines = [f"**{title}**", "", "| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def metrics(case: Case, result: Result) -> tuple:
    if result.x is None:
        width, ex, ef = None, None, None
    else:
        width = result.interval[1] - result.interval[0]
        ex, ef = case.errors(result.x)
    return (result.evaluations, fmt(width), fmt(result.x), fmt(ex), fmt(ef), REASONS[result.reason])


def comparison():
    accuracy_rows = []
    budget_rows = []
    for symbol in ("f_1", "f_2", "f_3", "f_4", "f_5", "f_6"):
        for name, method in METHODS.items():
            for eps in ACCURACIES:
                case = CASES[symbol]
                accuracy_rows.append((symbol, name, eps, case, method(case.f, A, B, eps=eps)))
    for symbol in ("f_3", "f_6"):
        for name, method in METHODS.items():
            for budget in BUDGETS:
                case = CASES[symbol]
                budget_rows.append((symbol, name, budget, case, method(case.f, A, B, budget=budget)))
    return accuracy_rows, budget_rows


def scaling():
    rows = []
    for symbol, power in (("f_3", 2), ("f_5", 4)):
        case = CASES[symbol]
        baseline = golden(case.f, A, B, eps=1e-6)
        for factor in (1e-12, 1.0, 1e12):
            for offset in (0.0, 1e16):
                result = golden(lambda x: factor * case.f(x) + offset, A, B, eps=1e-6)
                first = None
                with localcontext() as ctx:
                    ctx.prec = 80
                    exact_a, exact_b = Decimal(str(factor)), Decimal(str(offset))
                    for index, step in enumerate(result.history[1:], 1):
                        (c, fc), (d, fd) = step.probes
                        yc = exact_a * (Decimal.from_float(c) - Decimal("0.37"))**power + exact_b
                        yd = exact_a * (Decimal.from_float(d) - Decimal("0.37"))**power + exact_b
                        if (fc <= fd) != (yc <= yd):
                            first = (index, c, d, fc, fd, yc - yd)
                            break
                rows.append((symbol, factor, offset, case, result, result.fx - offset,
                             result.interval == baseline.interval, first))
    return rows


METRICS = ("$N_f$", "$L_k$", r"$\hat x$", "$E_x$", "$E_f$", "Остановка")


def nonunimodal():
    return [(lo, hi, name, method(MULTIMODAL.f, lo, hi, eps=1e-4))
            for lo, hi in ((A, B), (0.5, B)) for name, method in METHODS.items()]


def history_tables(runs) -> str:
    output = ["# Истории последовательного поиска для $g$",
              "В строке $k$ — пробы шага и интервал **после** сравнения. Строка $0$ показывает начальные границы."]
    number = 0
    for lo, hi, name, result in runs:
        if name == "Сетка":
            continue
        number += 1
        rows = []
        lost = False
        for index, step in enumerate(result.history):
            (x1, f1), (x2, f2) = step.probes
            left, right = step.interval
            first = not lost and not left <= 1.2 <= right
            lost |= first
            rows.append((index, fmt(x1), fmt(x2), fmt(f1), fmt(f2), fmt(left), fmt(right),
                         "Первое исключение $1.2$" if first else ""))
        output.append(table(f"Таблица И{number}. {name}, $[{lo:g},{hi:g}]$.",
                            ("$k$", "$c$", "$d$", "$g(c)$", "$g(d)$", "$a_k$", "$b_k$", "Событие"), rows))
    return "\n\n".join(output) + "\n"


def write_results(accuracy, budget):
    runs = nonunimodal()
    tables = ["# Экспериментальные таблицы",
              r"Числа округлены для отображения. Причина «точность» означает выполненное условие $L_k\le2\varepsilon_x$."]
    tables.append(table("Таблица Э1. Заданная точность.", ("$f$", "Метод", r"$\varepsilon_x$", *METRICS, "Узлов по оценке"),
                        [(f"${symbol}$", name, fmt(eps), *metrics(case, result), result.required_nodes or "—")
                         for symbol, name, eps, case, result in accuracy]))
    tables.append(table("Таблица Э2. Заданный бюджет.", ("$f$", "Метод", "$N$", *METRICS),
                        [(f"${symbol}$", name, n, *metrics(case, result)) for symbol, name, n, case, result in budget]))
    tables.append(table("Таблица Э3. Постоянная функция и граничный минимум.",
                        ("$f$", "Метод", r"$\varepsilon_x$", *METRICS),
                        [(f"${symbol}$", name, "$10^{-4}$", *metrics(case, method(case.f, A, B, eps=1e-4)))
                         for symbol in ("f_0", BOUNDARY) for case in (CASES[symbol],)
                         for name, method in METHODS.items()]))
    tables.append(table("Таблица Э4. Неунимодальная функция и её ограничение.",
                        ("Отрезок", "Метод", r"$\varepsilon_x$", *METRICS),
                        [(f"$[{lo:g},{hi:g}]$", name, "$10^{-4}$", *metrics(MULTIMODAL, result))
                         for lo, hi, name, result in runs]))
    tables.append(table("Таблица Э5. Золотое сечение после масштабирования. Ошибки $E_x,E_f$ относятся к исходной функции.",
                        ("$f$", "$A$", "$B$", "$N_f$", "$a_k$", "$b_k$", "$L_k$", r"$\hat x$",
                         "$E_x$", "$E_f$", r"$\widetilde E_f$", "Как без преобразования", "Первый изменённый шаг"),
                        [(f"${symbol}$", fmt(factor), fmt(offset), result.evaluations, *map(fmt, result.interval),
                          *metrics(case, result)[1:5], fmt(shifted), "да" if same else "нет", dif[0] if dif else "—")
                         for symbol, factor, offset, case, result, shifted, same, dif in scaling()]))
    tables.append(table("Таблица Э6. Брент и золотое сечение.",
                        ("$f$", "Метод", r"$\varepsilon_x$", *METRICS, "Шагов параболы", "Шагов золотого сечения"),
                        [(f"${symbol}$", name, fmt(eps), *metrics(case, result),
                          sum(step.kind == "parabola" for step in result.history),
                          sum(step.kind == "golden" for step in result.history))
                         for symbol in ("f_3", "f_4", "f_5") for case in (CASES[symbol],) for eps in ACCURACIES[1:]
                         for name, method in (("Брент", brent), ("Золотое", golden))
                         for result in (method(case.f, A, B, eps=eps),)]))
    (ROOT / "results.md").write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    (ROOT / "histories.md").write_text(history_tables(runs), encoding="utf-8")


# Графики


def make_plots(accuracy, budget):
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("Для обновления графиков установите matplotlib. Таблицы сформированы.")
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name, *axes):
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.savefig(folder / name, bbox_inches="tight")
        plt.close(fig)

    fig, (length, ratio) = plt.subplots(2, 1, figsize=(7, 6), layout="constrained")
    for name in ("Дихотомия", "Золотое", "Фибоначчи"):
        options = {"delta": 1e-4} if name == "Дихотомия" else {}
        result = METHODS[name](CASES["f_3"].f, A, B, eps=1.0001e-4, **options)
        widths = [hi - lo for step in result.history for lo, hi in (step.interval,)]
        ratios = [after / before for before, after in zip(widths, widths[1:])]
        length.semilogy(widths, ".-", label=name)
        ratio.plot(ratios, ".-", label=name)
    length.set(xlabel="Итерация k", ylabel="Длина Lₖ", title="Сжатие интервала")
    ratio.set(xlabel="Итерация k", ylabel="Отношение rₖ", title="Отношение соседних длин")
    length.legend()
    ratio.legend()
    save(fig, "contractions.svg", length, ratio)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in METHODS:
        points = [(eps, result.evaluations) for f, method, eps, _, result in accuracy
                  if f == "f_3" and method == name and result.evaluations]
        ax.loglog(*zip(*points), ".-", label=name)
    ax.invert_xaxis()
    ax.set(title="Затраты при заданной точности · f₃", xlabel="Точность εₓ", ylabel="Вычисления Nf")
    ax.annotate("Сетка: лимит", (1e-6, 40_000), ha="right")
    ax.legend()
    save(fig, "accuracy-cost.svg", ax)

    def error_scale(e):
        return log10(1 + e / 1e-8)

    for filename, show_error in (("budget-length.svg", False), ("budget-error.svg", True)):
        fig, axes = plt.subplots(2, 1, figsize=(7, 6), layout="constrained")
        for ax, symbol, label in zip(axes, ("f_3", "f_6"), ("f₃", "f₆")):
            for name in METHODS:
                points = [(result.evaluations,
                           error_scale(case.errors(result.x)[0]) if show_error
                           else result.interval[1] - result.interval[0])
                          for f, method, _, case, result in budget if f == symbol and method == name]
                ax.plot(*zip(*points), ".-", label=name)
            if show_error:
                ticks = (0, 1e-6, 1e-4, 1e-2, 1)
                ax.set_yticks([error_scale(v) for v in ticks], ["0", "10⁻⁶", "10⁻⁴", "10⁻²", "1"])
            else:
                ax.set_yscale("log")
            ylabel = "Ошибка Eₓ" if show_error else "Длина Lₖ"
            ax.set(title=f"{ylabel} · {label}", xlabel="Фактические вычисления Nf", ylabel=ylabel)
            ax.legend()
        save(fig, filename, *axes)

    fig, axes = plt.subplots(2, 1, figsize=(7, 6), layout="constrained")
    for ax, (lo, hi) in zip(axes, ((A, B), (0.5, B))):
        xs = [lo + (hi - lo) * i / 600 for i in range(601)]
        ax.plot(xs, [MULTIMODAL.f(x) for x in xs])
        minima = (-0.8, 1.2) if lo < 0 else (1.2,)
        ax.scatter(minima, [MULTIMODAL.f(x) for x in minima])
        ax.set(title=f"Ограничение на [{lo:g}; {hi:g}]", xlabel="x", ylabel="g(x)")
    save(fig, "nonunimodal.svg", *axes)


def main():
    accuracy, budget = comparison()
    write_results(accuracy, budget)
    make_plots(accuracy, budget)


if __name__ == "__main__":
    main()
