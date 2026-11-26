# Staleness Minimization of Sensing Under Multiple Real-Time Observations

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![MATLAB](https://img.shields.io/badge/MATLAB-R2020a%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)

Numerical computation and optimization of expected quadratic delay (**staleness**) for a triangularly distributed event on $[0, 1]$ monitored by two real-time observation points ($t_1 < t_2$), implemented in both **Python** and **MATLAB**.

**Authors:** Melike Arslan, Leonardo Badia

---

## Mathematical Model Summary

Consider a random event $X \in [a, b]$ distributed according to a triangular PDF $f(x; a, b, c)$ with mode $c \in [a, b]$:

$$
f(x; a, b, c) =
\begin{cases}
\dfrac{2(x - a)}{(b - a)(c - a)}, & a \le x < c, \\[8pt]
\dfrac{2}{b - a}, & x = c, \\[8pt]
\dfrac{2(b - x)}{(b - a)(b - c)}, & c < x \le b, \\[8pt]
0, & \text{otherwise.}
\end{cases}
$$

Given two observation instants $a < t_1 < t_2 < b$, the total expected quadratic staleness penalty is:

$$
\mathbb{E}[P(t_1, t_2)] = \int_{a}^{t_1} (t_1 - x)^2 f(x)\, dx + \int_{t_1}^{t_2} (t_2 - x)^2 f(x)\, dx + \int_{t_2}^{b} (b - x)^2 f(x)\, dx
$$

The optimization problem finds $(t_1^*, t_2^*)$ minimizing $\mathbb{E}[P(t_1, t_2)]$ subject to $a < t_1 < t_2 < b$. For full derivations and variable definitions, see [`docs/theory.md`](docs/theory.md).

---

## Example Output

![Optimal observation points](figures/optimal_points.png)

*Triangular PDF with the optimal observation instants $t_1^*$ and $t_2^*$ marked.*

---

## Project Structure

```text
staleness-minimization-sensing/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── python/
│   ├── __init__.py              # Makes `python/` a package for clean imports
│   ├── staleness.py             # Core PDF, expected penalty, optimization, and plotting
│   ├── test_staleness.py        # pytest unit test suite
│   └── requirements.txt         # Python dependencies including pytest
├── matlab/
│   ├── staleness_optimization.m # Main MATLAB optimization and plotting script
│   └── triangular_pdf.m         # Vectorized triangular PDF function
├── docs/
│   └── theory.md                # Detailed mathematical formulation
└── figures/
    └── .gitkeep                 # Output directory for generated plots
```

---

## Installation

### Python (3.9+)

```bash
git clone https://github.com/melikee46/staleness-minimization-sensing.git
cd staleness-minimization-sensing
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r python/requirements.txt
```

### MATLAB (R2020a+)

No external toolboxes are required. Clone the repository and open the `matlab/` folder in MATLAB:

```matlab
cd('path/to/staleness-minimization-sensing/matlab')
```

---

## Usage Examples

### Python

Run the full optimization and generate the plot in `figures/`:

```bash
python3 python/staleness.py
```

Or import the module in your own script:

```python
from python.staleness import expected_penalty, optimize_observations, plot_results

t1_opt, t2_opt, min_penalty = optimize_observations(a=0.0, b=1.0, c=0.5)
print(f"Optimal observations: t1*={t1_opt:.4f}, t2*={t2_opt:.4f}, E[P*]={min_penalty:.6f}")

plot_results(t1_opt, t2_opt, a=0.0, b=1.0, c=0.5)
```

Run the test suite:

```bash
pytest python/test_staleness.py -v
```

### MATLAB

Run the main script from the MATLAB Command Window:

```matlab
run('matlab/staleness_optimization.m')
```

This prints the initial and optimal observation points along with the minimum expected penalty, plots the triangular PDF with `xline` markers at $t_1^*$ and $t_2^*$, and saves the figure to `figures/staleness_optimization_matlab.png`.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{arslan2025staleness,
  author       = {Arslan, Melike and Badia, Leonardo},
  title        = {Staleness Minimization of Sensing Under Multiple Real-Time Observations},
  year         = {2025},
  howpublished = {\url{https://github.com/melikee46/staleness-minimization-sensing}}
}
```
