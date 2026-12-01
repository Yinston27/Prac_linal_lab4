from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent
COLORS = ["#0072B2", "#D55E00", "#00866A", "#8E4794", "#8A6100"]
DISCRETE_COLORS = [COLORS[0], "#B85D00"]


def style_axes(ax, xlabel, ylabel, phase=False):
    ax.set(xlabel=xlabel, ylabel=ylabel, axisbelow=True)
    ax.grid(color="0.91", linewidth=0.6)
    ax.axhline(0, color="0.64", linewidth=0.8)
    if phase:
        ax.axvline(0, color="0.64", linewidth=0.8)
        ax.set_aspect("equal")

def axes(xlabel, ylabel, phase=False):
    fig, ax = plt.subplots(figsize=(4.7, 3.5) if phase else (5.1, 2.5))
    style_axes(ax, xlabel, ylabel, phase)
    return fig, ax

def save(fig, ax, name, legend=True, suffix="pdf"):
    if legend:
        ax.legend(title=r"$x(0)$", loc="center left",
                  bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(OUTPUT / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(fig)

def arrow(ax, tail, head, color, **options):
    ax.annotate("", xy=head, xytext=tail, zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=color, **options))

def label(start):
    p, q = start
    return f"({p:g}; {q:g})".replace(".", ",")

def coordinates(prefix, grid, paths, colors, styles, variable, period=None,
                suffix="pdf"):
    for j in range(2):
        fig, ax = axes(f"${variable}$", rf"$x_{j + 1}({variable})$")
        for path, color, style in zip(paths, colors, styles):
            ax.plot(grid, path[:, j], style, color=color,
                    label=label(path[0]), linewidth=1.3, markersize=3.5)
        if variable == "k":
            ax.set_xticks(grid[::4] if len(grid) > 12 else grid)
        if period:
            for k in grid[::period]:
                ax.axvline(k, color="0.6", linestyle=":", linewidth=0.8)
        save(fig, ax, f"{prefix}_x{j + 1}", suffix=suffix)


# Функции для непрерывных систем.
def modes(t, p, q, second_rate):
    first = (2 * p - q) * np.exp(-t)
    second = (q - p) * np.exp(second_rate * t)
    return np.column_stack((first + second, first + 2 * second))

def improper_node(t, p, q):
    beta = -2 * p - 4 * q
    along_v = q + t * beta
    return np.exp(3 * t)[:, None] * np.column_stack(
        (-2 * along_v - beta / 2, along_v))

def complex_modes(t, p, q, rate):
    cosine, sine = np.cos(t), np.sin(t)
    x = p * cosine + (2 * q - 3 * p) * sine
    y = q * cosine + (3 * q - 5 * p) * sine
    return np.exp(rate * t)[:, None] * np.column_stack((x, y))

def continuous(prefix, starts, solution, end, direction, cycle=False):
    time = np.linspace(0, end, round(100 * end) + 1)
    paths = [solution(time, p, q) for p, q in starts]
    colors = COLORS[:len(starts)] if len(starts) > 2 else COLORS[::4]
    styles = ["-"] * len(starts)
    if cycle:
        styles[1] = "--"
    coordinates(prefix, time, paths, colors, styles, "t")

    fig, ax = axes(r"$x_1$", r"$x_2$", phase=True)
    for (p, q), path, color, style in zip(starts, paths, colors, styles):
        if cycle:
            path = solution(np.linspace(0, 2 * np.pi, 629), p, q)
        ax.plot(*path.T, style, color=color, label=label((p, q)))
        ax.plot(p, q, "o", color=color, mfc="white", markersize=4, zorder=4)
        tail, head = solution(np.asarray(direction), p, q)
        arrow(ax, tail, head, color, shrinkA=0, shrinkB=0)
    ax.plot(0, 0, "ko", markersize=3)
    save(fig, ax, f"{prefix}_phase")


# Функции для дискретных систем.
def orbit(matrix, start, steps):
    path = np.zeros((steps + 1, 2))
    path[0] = start
    for k in range(steps):
        path[k + 1] = matrix @ path[k]
    return path

def discrete(prefix, matrix, starts, steps, period=None, orange=False,
             suffix="pdf"):
    paths = [orbit(matrix, start, steps) for start in starts]
    colors = DISCRETE_COLORS[1:] if orange else DISCRETE_COLORS
    styles = ["o-", "s-"]
    coordinates(prefix, np.arange(steps + 1), paths, colors, styles,
                "k", period, suffix=suffix)

    fig, ax = axes(r"$x_1$", r"$x_2$", phase=True)
    for path, color, style in zip(paths, colors, styles):
        shown = path[:period + 1] if period else path
        ax.plot(*shown.T, style, color=color, alpha=0.8,
                markersize=4, label=label(path[0]))
        ax.plot(*path[0], style[0], color=color, mfc="white", zorder=6)
        if period == 2:
            for start, end in zip(shown[:-1], shown[1:]):
                arrow(ax, start, end, color, shrinkA=6, shrinkB=6,
                      connectionstyle="arc3,rad=0.2")
        if period == 4:
            for start, end in zip(shown[:-1], shown[1:]):
                delta = end - start
                arrow(ax, start + 0.38 * delta, start + 0.62 * delta, color)
    for k in range(period or 1):
        steps_here = range(k, steps + 1, period) if period else (k,)
        ax.annotate(", ".join(map(str, steps_here)), paths[0][k],
                    xytext=(6, 5), textcoords="offset points",
                    color=colors[0], fontsize=9)
    save(fig, ax, f"{prefix}_phase", suffix=suffix)

def stationary_summary(prefix, matrix, start, steps):
    path = orbit(matrix, start, steps)
    grid = np.arange(steps + 1)
    color = DISCRETE_COLORS[1]
    fig, panels = plt.subplots(1, 3, figsize=(10.4, 3.45), layout="constrained")
    for j, panel in enumerate(panels[:2]):
        panel.plot(grid, path[:, j], "s-", color=color, mfc="white", markersize=4)
        style_axes(panel, r"$k$", rf"$x_{j + 1}(k)$")
        panel.set_xticks(grid)
        panel.margins(y=0.14)
    phase = panels[2]
    phase.plot(*start, "s", color=color, mfc="white")
    phase.annotate(rf"$k=0,\ldots,{steps}$", start, xytext=(-8, -6),
                   textcoords="offset points", color=color, ha="right", va="top")
    style_axes(phase, r"$x_1$", r"$x_2$", phase=True)
    phase.margins(0.14)
    fig.suptitle(f"Начальное положение {label(start)}")
    save(fig, phase, f"{prefix}_bounded", legend=False)

def spectrum(name, values):
    fig, ax = axes(r"$\mathrm{Re}\,\lambda$", r"$\mathrm{Im}\,\lambda$",
                   phase=True)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ls="--", ec="0.5"))
    ax.text(0.72, 0.93, r"$|\lambda|=1$")
    for j, (value, color) in enumerate(zip(values, DISCRETE_COLORS), 1):
        x, y = value.real, value.imag
        ax.plot([0, x], [0, y], color=color)
        ax.scatter(x, y, color=color, zorder=4)
        caption = (rf"$\lambda_{j}$" if len(values) > 1
                   else rf"$\lambda_1=\lambda_2={x:g}$")
        ax.annotate(caption, (x, y), xytext=(6, 6),
                    textcoords="offset points", color=color)
        if y:
            angle = np.angle(value)
            angles = np.linspace(0, angle, 32)
            arc = 0.37 * np.column_stack((np.cos(angles), np.sin(angles)))
            ax.plot(*arc.T, color=color, linewidth=0.9)
            arrow(ax, arc[-5], arc[-1], color, shrinkA=0, shrinkB=0)
            degree = rf"{np.degrees(angle):g}^\circ"
            ax.text(0.34, np.sign(y) * 0.52, "$" + degree + "$", color=color)
    ax.set(xlim=(-2.34, 2.34), ylim=(-2.23, 2.23),
           xticks=[-2, 0, 2], yticks=[-2, 0, 2])
    save(fig, ax, name, legend=False)


def main():
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})

    # Задание 1. Непрерывные системы.
    # Пункт 1. Асимптотически устойчивый узел.
    continuous("item1", [(1, 1), (1, 2), (2, 3), (0, -1), (-2, -3)],
               lambda t, p, q: modes(t, p, q, -2), 5, (0.25, 0.40))
    # Пункт 2. Неустойчивость с жордановой цепочкой.
    continuous("item2", [(-2, 1), (2, -1), (1, 0), (0, 1), (-1, -1)],
               improper_node, 0.5, (0.32, 0.40))
    # Пункт 3. Неустойчивость и сходимость вдоль собственного направления.
    continuous("item3", [(1, 1), (1, 2), (3, 4), (1, 0), (-2, -2.5)],
               lambda t, p, q: modes(t, p, q, 1), 1.5, (0.5, 0.8))
    continuous("item3_stable", [(1, 1), (-1, -1)],
               lambda t, p, q: modes(t, p, q, 1), 5, (0.5, 0.8))
    focus_starts = [(1, 1), (1, 2), (-2, -3), (0, 1), (0, -1)]
    # Пункт 4. Затухающие колебания.
    continuous("item4", focus_starts,
               lambda t, p, q: complex_modes(t, p, q, -1), 7, (0.35, 0.5))
    # Пункт 5. Растущие колебания.
    continuous("item5", focus_starts,
               lambda t, p, q: complex_modes(t, p, q, 1), 3.5, (2.3, 2.4))
    # Пункт 6. Незатухающие колебания.
    continuous("item6", [(1, 1), (1, 2), (2, 3), (3, 4), (0, 2)],
               lambda t, p, q: complex_modes(t, p, q, 0), 13,
               (0.35, 0.5), cycle=True)

    # Задание 2. Дискретные системы.
    # Пункт 1. Двойное собственное число -1.
    matrix = np.array([[0, -1], [1, -2]])
    discrete("task2_item1", matrix, [(2, 1)], 10)
    discrete("task2_item1_bounded", matrix, [(1, 1)], 10,
             period=2, orange=True)
    spectrum("task2_item1_spectrum", [-1])
    # Пункт 2. Аргументы 135 и -135 градусов.
    root = np.sqrt(2)
    matrix = np.array([[2, -2 * root - 5], [1, -root - 2]])
    discrete("task2_item2", matrix, [(1, 0), (0.25, 0)], 16, period=8)
    spectrum("task2_item2_eigenvalues", [(-1 + 1j) / root, (-1 - 1j) / root])
    # Пункт 3. Собственные числа i и -i.
    matrix = np.array([[1, 2], [-1, -1]])
    discrete("task2_item3", matrix, [(1, 0), (0, 0.25)], 8, period=4)
    spectrum("task2_item3_eigenvalues", [1j, -1j])
    # Пункт 4. Аргументы 45 и -45 градусов.
    matrix = np.array([[1, root - 2], [1, root - 1]])
    discrete("task2_item4", matrix, [(1, 0), (0, 0.25)], 16,
             period=8, suffix="png")
    spectrum("task2_item4_eigenvalues", [(1 + 1j) / root, (1 - 1j) / root])
    # Пункт 5. Двойное собственное число 1.
    matrix = np.array([[3, -2], [2, -1]])
    v, w = (1, 1), (0.5, 0)
    discrete("task2_item5", matrix, [w, v], 6)
    spectrum("task2_item5_spectrum", [1])
    stationary_summary("task2_item5", matrix, v, 6)
    # Пункт 6. Двойное собственное число -1 * c = -0,5
    matrix = np.array([[1, -1.5], [1.5, -2]])
    discrete("task2_item6", matrix, [(7, -7)], 8)
    discrete("task2_item6_bounded", matrix, [(-4, 8)], 8, orange=True)
    spectrum("task2_item6_spectrum", [-0.5])
    # Пункт 7. Собственные числа 0.5i и -0.5i.
    matrix = np.array([[1, 0.5], [-0.5, -1]])
    discrete("task2_item7", matrix, [(1, 0), (-1, 0.5)], 15)
    spectrum("task2_item7_eigenvalues", [0.5j, -0.5j])
    # Пункт 8. Двойное собственное число 1*c = 0.5.
    matrix = np.array([[2.5, -2], [2, -1.5]])
    v, w = (1, 1), (-10, 5)
    discrete("task2_item8", matrix, [w, v], 6)
    spectrum("task2_item8_spectrum", [0.5])
    stationary_summary("task2_item8", matrix, w, 6)    
    # Пункт 9. Двойное собственное число -1*d = -2.
    matrix = np.array([[-1, -1], [1, -3]])
    discrete("task2_item9", matrix, [(2, 1)], 7)
    discrete("task2_item9_bounded", matrix, [(1, 1)], 7, orange=True)
    spectrum("task2_item9_spectrum", [-2])
    # Пункт 10. Собственные числа i и -i.
    matrix = np.array([[1, 3 -1j], [-1.5 - 0.5j, -1]])
    discrete("task2_item10", matrix, [(1, 0), (0, 0.25)], 8)
    spectrum("task2_item10_eigenvalues", [2j, -2j])
    # Пункт 11. Двойное собственное число 2.
    matrix = np.array([[4, -2], [2, 0]])
    v, w = (1, 1), (0.5, 0)
    discrete("task2_item11", matrix, [w, v], 6)
    spectrum("task2_item11_spectrum", [2])
    stationary_summary("task2_item11", matrix, v, 6)
    # Пункт 12. Собственное число 0.
    spectrum("task2_item12_spectrum", [0])
    matrix = np.array([[2, -1], [4, -2]])
    v, w = (1, 2), (1, 1)
    discrete("task2_item12", matrix, [w, v], 3)


if __name__ == "__main__":
    # main()
    # Пункт 9. Двойное собственное число -1*d = -2.
    matrix = np.array([[-1, -1], [1, -3]])
    spectrum("task2_item9_spectrum", [-2])
    # Пункт 10. Собственные числа i и -i.
    matrix = np.array([[1, 3 -1j], [-1.5 - 0.5j, -1]])
   
    spectrum("task2_item10_eigenvalues", [2j, -2j])
    # Пункт 11. Двойное собственное число 2.
    matrix = np.array([[4, -2], [2, 0]])

    spectrum("task2_item11_spectrum", [2])

