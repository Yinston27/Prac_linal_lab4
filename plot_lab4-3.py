"""Строит графики задания 3 в папке figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_lab4 import COLORS, arrow, axes, label


OUTPUT = Path(__file__).resolve().parent / "figures"


def trajectory(a, b, time, start):
    """Вычисляет x(t) для двух различных корней характеристического уравнения."""
    delta = np.emath.sqrt(b * b + 4 * a)
    lambda_plus = (b + delta) / 2
    lambda_minus = (b - delta) / 2
    p, q = start
    first = (q - lambda_minus * p) / delta * np.exp(lambda_plus * time)
    second = (lambda_plus * p - q) / delta * np.exp(lambda_minus * time)
    return np.column_stack((first + second,
                            lambda_plus * first + lambda_minus * second)).real


def save(fig, ax, name):
    ax.legend(title=r"$x(0)$", loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_system(prefix, a, b, starts, end, phase_end=None):
    time = np.linspace(0, end, 501)
    phase_time = time if phase_end is None else np.linspace(0, phase_end, 501)
    colors = COLORS[:2]
    styles = ("-", "--")
    for j in range(2):
        fig, ax = axes(r"$t$", rf"$x_{j + 1}(t)$")
        for start, color, style in zip(starts, colors, styles):
            path = trajectory(a, b, time, start)
            ax.plot(time, path[:, j], style, color=color, label=label(start))
        save(fig, ax, f"{prefix}_x{j + 1}")

    fig, ax = axes(r"$x_1$", r"$x_2$", phase=True)
    for start, color, style in zip(starts, colors, styles):
        path = trajectory(a, b, phase_time, start)
        ax.plot(*path.T, style, color=color, label=label(start))
        ax.plot(*start, "o", color=color, mfc="white", markersize=4, zorder=4)
        tail, head = path[90], path[115]
        arrow(ax, tail, head, color, shrinkA=0, shrinkB=0)
    ax.plot(0, 0, "ko", markersize=3)
    save(fig, ax, f"{prefix}_phase")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    starts = [(0.05, 0), (0, 0.10)]
    plot_system("task3_item1", -1, 0, starts, 4 * np.pi, phase_end=2 * np.pi)
    plot_system("task3_item2", -2, -2, starts, 7)
    plot_system("task3_item3", 1, 0, starts, 1.5)
    plot_system("task3_item3_stable", 1, 0, [(0.05, -0.05), (-0.05, 0.05)], 5)
    plot_system("task3_item4", 2, -1, starts, 1.5)
    plot_system("task3_item4_stable", 2, -1, [(0.05, -0.10), (-0.05, 0.10)], 3)


if __name__ == "__main__":
    main()
