from pathlib import Path

from experiments import run_experiment, save_csv
import matplotlib.pyplot as plt


def main():
    output_dir = Path(__file__).resolve().parent / "results" / "basic"
    results = []

    for m in [1.5, 2.0, 3.0]:
        result = run_experiment(c=3, m=m, output_dir=output_dir)
        results.append(result)

    fields = [
        "m", "iterations", "converged", "ARI",
        "mean_max_membership", "min_max_membership", "uncertain_object"
    ]
    rows = [[result[field] for field in fields] for result in results]
    save_csv(output_dir / "summary.csv", fields, rows)

    values = [result["m"] for result in results]
    memberships = [result["mean_max_membership"] for result in results]

    plt.figure(figsize=(7, 4))
    plt.plot(values, memberships, marker="o")
    plt.xticks(values)
    plt.ylim(0, 1.05)
    plt.xlabel("Параметр нечіткості m")
    plt.ylabel("Середня максимальна належність")
    plt.title("Вплив параметра нечіткості при трьох кластерах")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "m_comparison.png", dpi=180)
    plt.close()

    print("Готово. Виконано три експерименти для m = 1.5, 2 і 3.")
    print("Таблиці та графіки:", output_dir.resolve())


if __name__ == "__main__":
    main()
