"""Staleness Minimization of Sensing Under Multiple Real-Time Observations.

This module computes and optimizes the expected quadratic delay (staleness)
for an event occurring within a finite time window [a, b] following a
triangular probability distribution, when two real-time observation points
(t1 < t2) are scheduled.

Authors:
    Melike Arslan, Leonardo Badia
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

ArrayLike = Union[float, int, np.ndarray]


def triangular_pdf(
    x: ArrayLike,
    a: float = 0.0,
    b: float = 1.0,
    c: float = 0.5,
) -> Union[float, np.ndarray]:
    """Compute the probability density function (PDF) of a triangular distribution.

    The triangular distribution is defined on the interval [a, b] with mode c,
    where a <= c <= b and a < b.

    Args:
        x: Point(s) at which to evaluate the PDF. Can be a scalar or NumPy array.
        a: Lower bound of the support interval. Defaults to 0.0.
        b: Upper bound of the support interval. Defaults to 1.0.
        c: Mode (peak) of the distribution, satisfying a <= c <= b. Defaults to 0.5.

    Returns:
        Evaluated PDF value(s) as a float (for scalar input) or np.ndarray.

    Raises:
        ValueError: If parameters do not satisfy a < b and a <= c <= b.
    """
    if not (a < b and a <= c <= b):
        raise ValueError(f"Parameters must satisfy a < b and a <= c <= b; got a={a}, b={b}, c={c}.")

    is_scalar = np.ndim(x) == 0
    x_arr = np.asarray(x, dtype=float)
    pdf = np.zeros_like(x_arr, dtype=float)

    if c > a:
        left_mask = (x_arr >= a) & (x_arr < c)
        pdf[left_mask] = 2.0 * (x_arr[left_mask] - a) / ((b - a) * (c - a))

    peak_mask = x_arr == c
    pdf[peak_mask] = 2.0 / (b - a)

    if b > c:
        right_mask = (x_arr > c) & (x_arr <= b)
        pdf[right_mask] = 2.0 * (b - x_arr[right_mask]) / ((b - a) * (b - c))

    if is_scalar:
        return float(pdf.item())
    return pdf


def expected_penalty(
    t1: float,
    t2: float,
    a: float = 0.0,
    b: float = 1.0,
    c: float = 0.5,
) -> float:
    """Compute the expected quadratic delay (staleness) for two observations.

    The observation window [a, b] is partitioned into three regions:
    [a, t1], [t1, t2], and [t2, b]. An event occurring in [a, t1] is detected
    at t1 with squared delay (t1 - x)^2; in [t1, t2] at t2 with (t2 - x)^2;
    and in [t2, b] at the horizon b with (b - x)^2.

    Args:
        t1: First observation time, must satisfy a < t1 < t2.
        t2: Second observation time, must satisfy t1 < t2 < b.
        a: Lower bound of the observation window. Defaults to 0.0.
        b: Upper bound of the observation window. Defaults to 1.0.
        c: Mode of the triangular event distribution. Defaults to 0.5.

    Returns:
        Total expected quadratic penalty E[P(t1, t2)]. Returns np.inf if the
        ordering constraint a < t1 < t2 < b is violated.
    """
    if not (a < t1 < t2 < b):
        return float(np.inf)

    pts_1 = [c] if a < c < t1 else None
    pts_2 = [c] if t1 < c < t2 else None
    pts_3 = [c] if t2 < c < b else None

    region_1, _ = quad(
        lambda x: ((t1 - x) ** 2) * triangular_pdf(x, a, b, c),
        a,
        t1,
        points=pts_1,
    )
    region_2, _ = quad(
        lambda x: ((t2 - x) ** 2) * triangular_pdf(x, a, b, c),
        t1,
        t2,
        points=pts_2,
    )
    region_3, _ = quad(
        lambda x: ((b - x) ** 2) * triangular_pdf(x, a, b, c),
        t2,
        b,
        points=pts_3,
    )

    return float(region_1 + region_2 + region_3)


def optimize_observations(
    a: float = 0.0,
    b: float = 1.0,
    c: float = 0.5,
) -> Tuple[float, float, float]:
    """Find the optimal observation times (t1*, t2*) minimizing expected staleness.

    Uses the Nelder-Mead simplex algorithm via scipy.optimize.minimize,
    starting from uniform trisection points inside (a, b).

    Args:
        a: Lower bound of the observation window. Defaults to 0.0.
        b: Upper bound of the observation window. Defaults to 1.0.
        c: Mode of the triangular event distribution. Defaults to 0.5.

    Returns:
        A tuple (t1_opt, t2_opt, min_penalty) containing the optimal first
        observation time, optimal second observation time, and the minimum
        expected quadratic penalty achieved.
    """
    x0 = np.array([a + (b - a) / 3.0, a + 2.0 * (b - a) / 3.0], dtype=float)

    result = minimize(
        lambda t: expected_penalty(float(t[0]), float(t[1]), a=a, b=b, c=c),
        x0,
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000},
    )

    t1_opt, t2_opt = float(result.x[0]), float(result.x[1])
    min_penalty = float(result.fun)
    return t1_opt, t2_opt, min_penalty


def plot_results(
    t1_opt: float,
    t2_opt: float,
    a: float = 0.0,
    b: float = 1.0,
    c: float = 0.5,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot the triangular PDF and optimal observation points, saving to figures/.

    Args:
        t1_opt: Optimal first observation time.
        t2_opt: Optimal second observation time.
        a: Lower bound of the observation window. Defaults to 0.0.
        b: Upper bound of the observation window. Defaults to 1.0.
        c: Mode of the triangular event distribution. Defaults to 0.5.
        output_path: Optional custom path for the saved PNG figure. If None,
            saves to `<repo_root>/figures/staleness_optimization.png`.

    Returns:
        Path object pointing to the saved figure file.
    """
    if output_path is None:
        figures_dir = Path(__file__).resolve().parent.parent / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        save_path = figures_dir / "staleness_optimization.png"
    else:
        save_path = Path(output_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    x_vals = np.linspace(a, b, 500)
    y_vals = triangular_pdf(x_vals, a=a, b=b, c=c)

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ax.plot(x_vals, y_vals, color="#1f77b4", linewidth=2.2, label=f"Triangular PDF (a={a}, b={b}, c={c})")
    ax.fill_between(x_vals, y_vals, alpha=0.15, color="#1f77b4")

    ax.axvline(
        t1_opt,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Optimal $t_1^*$ = {t1_opt:.4f}",
    )
    ax.axvline(
        t2_opt,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.8,
        label=f"Optimal $t_2^*$ = {t2_opt:.4f}",
    )

    ax.scatter(
        [t1_opt, t2_opt],
        [triangular_pdf(t1_opt, a, b, c), triangular_pdf(t2_opt, a, b, c)],
        color=["#d62728", "#2ca02c"],
        zorder=5,
        s=55,
    )

    ax.set_title("Staleness Minimization Under Two Real-Time Observations")
    ax.set_xlabel("Time $x$")
    ax.set_ylabel("Probability Density $f(x)$")
    ax.set_xlim(a, b)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    a_param, b_param, c_param = 0.0, 1.0, 0.5
    t1_init = a_param + (b_param - a_param) / 3.0
    t2_init = a_param + 2.0 * (b_param - a_param) / 3.0
    init_penalty = expected_penalty(t1_init, t2_init, a=a_param, b=b_param, c=c_param)

    t1_star, t2_star, opt_penalty = optimize_observations(a=a_param, b=b_param, c=c_param)
    fig_path = plot_results(t1_star, t2_star, a=a_param, b=b_param, c=c_param)

    print("Staleness Minimization Results (Triangular Distribution)")
    print(f"Parameters      : a={a_param}, b={b_param}, c={c_param}")
    print(f"Initial guess   : t1={t1_init:.6f}, t2={t2_init:.6f}, E[P]={init_penalty:.8f}")
    print(f"Optimal points  : t1*={t1_star:.6f}, t2*={t2_star:.6f}")
    print(f"Minimum penalty : E[P*]={opt_penalty:.8f}")
    print(f"Saved figure to : {fig_path}")
