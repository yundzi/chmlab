"""Лабораторная работа 3. Основы статистики и визуализации данных.

Запуск: python3 lab3.py
"""

import argparse
import csv
from importlib.util import find_spec
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
SEED = 67
FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
COLORS = ("#1464af", "#bd500d", "#00816d")
SPECIES = "versicolor"


def synthetic(rng):
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.concatenate((rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)))
    rng.shuffle(c)
    return {"A": a, "B": b, "C": c}


def load_flowers():
    from sklearn.datasets import load_iris

    iris = load_iris(as_frame=True)
    frame = iris.data.copy()
    frame.columns = list(FEATURES)
    frame["species"] = iris.target.map(dict(enumerate(iris.target_names))).astype("category")
    print(frame.head().to_string(index=False))
    print("Размер:", frame.shape)
    print("Типы столбцов:\n", frame.dtypes)
    print("Пропуски:\n", frame.isna().sum())
    print("Число растений:\n", frame["species"].value_counts())
    frame.to_csv(DATA / "iris.csv", index=False, encoding="utf-8")


def read_flowers():
    with (DATA / "iris.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    measurements = np.array([[float(row[key]) for key in FEATURES] for row in rows])
    species = np.array([row["species"] for row in rows])
    return measurements, species


def describe(values):
    x = values[~np.isnan(values)]
    low, median, high = np.quantile(x, [0.25, 0.5, 0.75])
    return (len(x), x.min(), x.max(), x.mean(), median, x.std(ddof=1),
            low, high, np.ptp(x), high - low)


def bootstrap(values, rng, count=1000):
    trials = rng.choice(values, size=(count, len(values)), replace=True)
    return {"mean": trials.mean(axis=1), "median": np.median(trials, axis=1)}


def ecdf(values, left, right):
    x, counts = np.unique(values, return_counts=True)
    return np.r_[left, x, right], np.r_[0, counts.cumsum() / len(values), 1]


def save_columns(name, columns):
    with (DATA / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def write_results(samples, measurements, groups, corr, trials):
    features = dict(zip(FEATURES, measurements.T))
    lines = ["# Числовые характеристики", ""]
    for title, columns in (("Синтетические выборки", samples), ("Iris, см", features),
                           ("Длина лепестка по видам, см", groups), ("Бутстреп, см", trials)):
        lines.extend([f"## {title}", "",
                      "| Ряд | n | min | max | Среднее | Медиана | s | Q₁ | Q₃ | R | IQR |",
                      "|---|" + "---:|" * 10])
        for name, values in columns.items():
            n, *stats = describe(values)
            row = " | ".join(f"{value:.5f}" for value in stats)
            lines.append(f"| {name} | {n} | {row} |")
        lines.append("")

    ordered = np.sort(samples["A"])
    lines += ["## Вариационный ряд A", ""]
    for label, part in (("Начало", ordered[:5]), ("Конец", ordered[-5:])):
        lines.extend([label + " — " + ", ".join(f"{v:.6f}" for v in part), ""])

    lines += ["## Число наблюдений на отрезке [−1, 1]", ""]
    for name, x in samples.items():
        lines.append(f"- {name} — {np.count_nonzero(abs(x) <= 1)} из {len(x)}")
    lines += ["", "## Корреляции Пирсона", "", "| Признак | " + " | ".join(FEATURES) + " |",
              "|---|" + "---:|" * 4]
    for key, row in zip(FEATURES, corr):
        lines.append(f"| {key} | " + " | ".join(f"{v:.5f}" for v in row) + " |")
    i, j = np.triu_indices(len(FEATURES), k=1)
    k = np.argmax(abs(corr[i, j]))
    lines += ["", f"Максимум |r| у {FEATURES[i[k]]} и {FEATURES[j[k]]}, "
              f"r = {corr[i[k], j[k]]:.6f}.", "",
              "Максимальное s — " + max(samples, key=lambda key: samples[key].std(ddof=1)) + ".",
              "Максимальный IQR — " + max(features, key=lambda key: describe(features[key])[-1]) + ".",
              "", "## Эмпирические доли", "",
              "| Вид | n | Длина ≤ 4 см | Доля | F(m−) | F(m) |", "|---|---:|---:|---:|---:|---:|"]
    for name, x in groups.items():
        median = np.median(x)
        lines.append(f"| {name} | {len(x)} | {sum(x <= 4)} | {np.mean(x <= 4):.2f} | "
                     f"{np.mean(x < median):.2f} | {np.mean(x <= median):.2f} |")
    ratio = trials["median"].std(ddof=1) / trials["mean"].std(ddof=1)
    lines += ["", f"Отношение стандартных отклонений медианы и среднего для {SPECIES} — {ratio:.4f}."]
    text = "\n".join(lines)
    print(text)
    (ROOT / "results.md").write_text(text + "\n", encoding="utf-8")


# Графики


def make_plots(samples, measurements, species, groups, corr, trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})

    def save(fig, name):
        fig.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    lo = min(x.min() for x in samples.values())
    hi = max(x.max() for x in samples.values())
    edges = np.linspace(lo, hi, 21)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, (name, x), color in zip(axes, samples.items(), COLORS):
        ax.hist(x, bins=edges, color=color, edgecolor="white", alpha=0.8)
        ax.axvline(x.mean(), color="#202938", lw=2.3, label="Среднее")
        ax.axvline(np.median(x), color="#b71851", ls="--", lw=1.6, label="Медиана")
        ax.set(title=f"Выборка {name}", xlabel="Значение x")
    axes[0].set_ylabel("Число наблюдений")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9)
    fig.suptitle("Распределения A, B и C на общей сетке")
    save(fig, "samples")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for ax, k in zip(axes, (5, 15, 40)):
        ax.hist(samples["C"], bins=k, range=(lo, hi), color=COLORS[2], edgecolor="white")
        ax.set(title=f"Интервалов — {k}", xlabel="Значение x")
    axes[0].set_ylabel("Число наблюдений")
    fig.suptitle("Выборка C при разной ширине интервала")
    save(fig, "bins")

    names = list(groups)
    counts = [len(x) for x in groups.values()]
    labels = [f"{n} ({n / len(species):.1%})" for n in counts]
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    bars = ax.bar(names, counts, color=COLORS, width=0.58)
    ax.bar_label(bars, labels=labels, padding=4)
    ax.set(title="Состав выборки Iris", xlabel="Вид", ylabel="Число растений", ylim=(0, 60))
    save(fig, "species")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    boxes = ax.boxplot(list(groups.values()), whis=1.5, patch_artist=True,
                       medianprops={"color": "black", "linewidth": 2})
    for box, color in zip(boxes["boxes"], COLORS):
        box.set_facecolor(color)
        box.set_alpha(0.55)
    ax.set_xticks([1, 2, 3], names)
    ax.set(title="Длина лепестка по видам", xlabel="Вид", ylabel="Длина лепестка, см")
    save(fig, "boxes")

    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    for name, color, marker in zip(names, COLORS, ("o", "s", "^")):
        subset = measurements[species == name]
        ax.scatter(subset[:, 2], subset[:, 3], label=name, color=color, marker=marker, alpha=0.7)
    ax.legend()
    ax.set(title="Длина и ширина лепестка", xlabel="Длина лепестка, см", ylabel="Ширина лепестка, см")
    save(fig, "scatter")

    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    ax.grid(False)
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    ax.set_xticks(range(4), FEATURES, rotation=20, ha="right")
    ax.set_yticks(range(4), FEATURES)
    ax.set_title("Корреляции Пирсона по 150 растениям")
    for (i, j), r in np.ndenumerate(corr):
        ax.text(j, i, f"{r:.2f}", ha="center", va="center", color="white" if abs(r) > 0.65 else "black")
    fig.colorbar(image, ax=ax, label="Коэффициент r")
    save(fig, "correlation")

    for name, columns, left, right, title, xlabel in (
        ("ecdf-samples", samples, -4, 4, "Эмпирические функции распределения A, B и C", "Значение x"),
        ("ecdf-iris", groups, 0.5, 7.3, "Распределение длины лепестка по видам", "Длина лепестка, см"),
    ):
        fig, ax = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
        ax.axhline(0.5, color="0.35", ls="--", lw=1)
        if name == "ecdf-iris":
            ax.axvline(4, color="0.35", ls=":", lw=1.5)
        for (key, values), color in zip(columns.items(), COLORS):
            median = np.median(values)
            ax.step(*ecdf(values, left, right), where="post", label=f"{key}, m = {median:.3f}", color=color)
            ax.plot(median, 0.5, "o", color=color, markeredgecolor="white")
        ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля", xlim=(left, right),
               ylim=(-0.02, 1.02), yticks=np.linspace(0, 1, 11))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    start = min(x.min() for x in trials.values()) - 0.025
    stop = max(x.max() for x in trials.values()) + 0.05
    edges = np.arange(start, stop, 0.05)
    for ax, x, label, value, color in zip(axes, trials.values(), ("Среднее", "Медиана"),
                                          (groups[SPECIES].mean(), np.median(groups[SPECIES])), COLORS):
        ax.hist(x, bins=edges, color=color, edgecolor="white")
        ax.axvline(value, color="#302339", ls="--")
        ax.set(xlabel=f"{label}, см", title=f"{label} исходной выборки — {value:.2f} см")
    axes[0].set_ylabel("Число повторов")
    fig.suptitle("Бутстреп длины лепестка versicolor. 1000 повторов")
    save(fig, "bootstrap")


def interactive_plots(measurements, species, groups, corr):
    import plotly.graph_objects as go

    def save(fig, name, title, xlabel, ylabel):
        fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel,
                          template="plotly_white", font_size=15)
        fig.write_html(FIGURES / f"{name}.html", include_plotlyjs=True, full_html=True,
                       div_id=name, config={"displaylogo": False, "responsive": True})

    counts = [len(x) for x in groups.values()]
    labels = [f"{n} ({n/len(species):.1%})" for n in counts]
    fig = go.Figure(go.Bar(x=list(groups), y=counts, marker_color=list(COLORS),
                           text=labels, textposition="outside", hovertemplate="%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(range=[0, 60])
    save(fig, "species", "Состав выборки Iris", "Вид", "Число растений")

    fig = go.Figure()
    for name, color, symbol in zip(groups, COLORS, ("circle", "square", "triangle-up")):
        x = measurements[species == name]
        fig.add_scatter(x=x[:, 2], y=x[:, 3], mode="markers", name=name,
                        marker=dict(color=color, size=10, symbol=symbol, opacity=0.7),
                        hovertemplate="Длина %{x:.1f} см<br>Ширина %{y:.1f} см")
    save(fig, "scatter", "Длина и ширина лепестка", "Длина лепестка, см", "Ширина лепестка, см")

    fig = go.Figure(go.Heatmap(z=corr, x=FEATURES, y=FEATURES, colorscale="RdBu",
                              zmin=-1, zmax=1, texttemplate="%{z:.2f}", colorbar_title="r",
                              hovertemplate="%{x} и %{y}<br>r = %{z:.5f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    save(fig, "correlation", "Корреляции Пирсона по 150 растениям", "Признак", "Признак")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="расчёт по сохранённому iris.csv с NumPy")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    samples = synthetic(rng)
    save_columns("samples.csv", samples)
    packages = ("sklearn", "pandas", "matplotlib", "plotly")
    missing = [name for name in packages if find_spec(name) is None]
    if missing and not args.tables_only:
        print("Для полного запуска установите зависимости из requirements.txt.")
        print("Пересчитываются только таблицы по сохранённому iris.csv.")
    if not args.tables_only and not missing:
        load_flowers()
    measurements, species = read_flowers()
    groups = {name: measurements[species == name, 2] for name in np.unique(species)}
    corr = np.corrcoef(measurements, rowvar=False)
    trials = bootstrap(groups[SPECIES], rng)
    save_columns("bootstrap.csv", trials)
    write_results(samples, measurements, groups, corr, trials)
    if not args.tables_only and not missing:
        make_plots(samples, measurements, species, groups, corr, trials)
        interactive_plots(measurements, species, groups, corr)


if __name__ == "__main__":
    main()
