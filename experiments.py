import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from fuzzy import fuzzy_c_means


def save_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def save_plots(original_data, centers, u, history, folder):
    labels = np.argmax(u, axis=1)
    c = u.shape[1]

    plt.figure(figsize=(8, 5))
    for j in range(c):
        color = plt.get_cmap("tab10")(j % 10)
        group = labels == j
        plt.scatter(original_data[group, 2], original_data[group, 3], color=color, label=f"Кластер {j + 1}")
        plt.scatter(centers[j, 2], centers[j, 3], color=color, marker="*", s=220, edgecolors="black")
    plt.xlabel("Довжина пелюстки, см")
    plt.ylabel("Ширина пелюстки, см")
    plt.title("Проєкція кластерів на дві ознаки; FCM використовує всі чотири")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "clusters.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.imshow(u, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    plt.xticks(range(c), range(1, c + 1))
    ticks = [0, 24, 49, 74, 99, 124, 149]
    plt.yticks(ticks, [i + 1 for i in ticks])
    plt.xlabel("Номер кластера")
    plt.ylabel("Номер об'єкта Iris")
    plt.title("Матриця ступенів належності")
    plt.colorbar(label="Ступінь належності")
    plt.tight_layout()
    plt.savefig(folder / "membership_matrix.png", dpi=180)
    plt.close()

    index = int(np.argmin(u.max(axis=1)))
    plt.figure(figsize=(7, 4))
    bars = plt.bar(range(1, c + 1), u[index], color="steelblue")
    plt.xticks(range(1, c + 1))
    plt.ylim(0, 1.08)
    plt.xlabel("Номер кластера")
    plt.ylabel("Ступінь належності")
    plt.title(f"Об'єкт №{index + 1} з найменшою максимальною належністю")
    for bar, value in zip(bars, u[index]):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.4f}", ha="center")
    plt.tight_layout()
    plt.savefig(folder / "uncertain_object.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(history) + 1), history)
    plt.xlabel("Ітерація")
    plt.ylabel("Значення цільової функції")
    plt.title("Зміна цільової функції FCM")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(folder / "objective.png", dpi=180)
    plt.close()


def run_experiment(c=3, m=2.0, scaled=True, seed=42, error=0.00001, max_iter=300, output_dir="results"):
    iris = load_iris()
    data = iris.data.copy()
    scaler = StandardScaler()
    if scaled:
        data = scaler.fit_transform(data)

    centers, u, history, iterations, converged = fuzzy_c_means(data, c, m, error, max_iter, seed)
    labels = np.argmax(u, axis=1)
    maximum = u.max(axis=1)
    original_centers = scaler.inverse_transform(centers) if scaled else centers
    name = f"c{c}_m{m:g}_scaled{int(scaled)}_seed{seed}_eps{error:g}_iter{max_iter}"
    folder = Path(output_dir) / name
    folder.mkdir(parents=True, exist_ok=True)

    result = {
        "c": c, "m": m, "scaled": scaled, "seed": seed,
        "error": error, "max_iter": max_iter, "iterations": iterations,
        "converged": converged, "objective": history[-1],
        "ARI": float(adjusted_rand_score(iris.target, labels)),
        "mean_max_membership": float(maximum.mean()),
        "min_max_membership": float(maximum.min()),
        "uncertain_object": int(np.argmin(maximum)) + 1,
        "membership_sum_error": float(np.max(np.abs(u.sum(axis=1) - 1))),
        "folder": str(folder)
    }

    rows = []
    for i in range(len(data)):
        rows.append([i + 1, *iris.data[i], iris.target_names[iris.target[i]], int(labels[i]) + 1, float(maximum[i]), *u[i]])
    header = ["object_id", *iris.feature_names, "species", "cluster", "max_membership"]
    header += [f"u{j + 1}" for j in range(c)]
    save_csv(folder / "membership.csv", header, rows)
    save_csv(folder / "centers.csv", ["cluster", *iris.feature_names], [[j + 1, *original_centers[j]] for j in range(c)])
    save_csv(folder / "history.csv", ["iteration", "objective"], enumerate(history, 1))

    settings = result.copy()
    settings["versions"] = {
        "Python": platform.python_version(), "NumPy": np.__version__,
        "Matplotlib": matplotlib.__version__, "scikit-learn": sklearn.__version__
    }
    with open(folder / "settings.json", "w", encoding="utf-8") as file:
        json.dump(settings, file, ensure_ascii=False, indent=4)

    save_plots(iris.data, original_centers, u, history, folder)
    print(f"c={c}, m={m:g}, стандартизація={scaled}, seed={seed}")
    print(f"Ітерацій: {iterations}; збіжність: {converged}; J: {history[-1]:.4f}")
    print(f"ARI: {result['ARI']:.4f}; середня максимальна належність: {maximum.mean():.4f}")
    print(f"Об'єкт №{result['uncertain_object']}: {np.round(u[result['uncertain_object'] - 1], 4)}")
    print("Збережено:", folder.resolve(), "\n")
    return result


def run_series(output_dir="results"):
    configurations = [(3, m, True, 42) for m in [1.5, 2.0, 2.5, 3.0]]
    configurations += [(2, 2.0, True, 42), (4, 2.0, True, 42)]
    configurations += [(3, 2.0, False, 42), (3, 2.0, True, 1), (3, 2.0, True, 100)]
    results = []
    for c, m, scaled, seed in configurations:
        results.append(run_experiment(c, m, scaled, seed, output_dir=output_dir))

    folder = Path(output_dir)
    header = list(results[0])
    save_csv(folder / "summary.csv", header, [[row[key] for key in header] for row in results])

    rows = results[:4]
    values = [row["m"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(values, [row["mean_max_membership"] for row in rows], marker="o")
    axes[0].set_ylabel("Середня максимальна належність")
    axes[0].set_ylim(0, 1.05)
    axes[1].plot(values, [row["ARI"] for row in rows], marker="o", color="darkorange")
    axes[1].set_ylabel("ARI")
    axes[1].set_ylim(-1, 1.05)
    for ax in axes:
        ax.set_xlabel("Параметр нечіткості m")
        ax.set_xticks(values)
        ax.grid(alpha=0.3)
    fig.suptitle("Вплив параметра нечіткості: c = 3, стандартизація, seed = 42")
    fig.tight_layout()
    fig.savefig(folder / "m_comparison.png", dpi=180)
    plt.close(fig)

    print("Серію з 9 експериментів завершено. Зведена таблиця: summary.csv")
    print("J порівнюємо за однакових c, m та підготовки ознак.")
    print("Номери кластерів умовні; ARI не є відсотком точності.")
    return results
