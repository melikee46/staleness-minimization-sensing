# Mathematical Theory: Staleness Minimization Under Two Real-Time Observations

## 1. Problem Formulation

Consider a sensing system monitoring a random event that occurs at time $X \in [a, b]$ (typically normalized to the unit interval $[0, 1]$). The system schedules two real-time observation (sensing) instants $t_1$ and $t_2$ within the window such that:

$$a < t_1 < t_2 < b$$

When an event occurs at time $x$:
- If $x \in [a, t_1]$, it is detected at the first observation $t_1$, incurring a detection delay of $(t_1 - x)$.
- If $x \in (t_1, t_2]$, it is detected at the second observation $t_2$, incurring a detection delay of $(t_2 - x)$.
- If $x \in (t_2, b]$, it is detected at the end of the monitoring horizon $b$, incurring a detection delay of $(b - x)$.

To penalize larger staleness (age of information / detection delay) more heavily, we adopt a **quadratic delay penalty** (squared staleness). The objective is to choose $(t_1^*, t_2^*)$ so as to minimize the expected quadratic delay $\mathbb{E}[P(t_1, t_2)]$.

---

## 2. Triangular Probability Density Function

The event occurrence time $X$ follows a triangular distribution on $[a, b]$ with mode $c \in [a, b]$ ($a < b$). Its probability density function (PDF) $f(x; a, b, c)$ is defined as:

$$
f(x; a, b, c) =
\begin{cases}
\dfrac{2(x - a)}{(b - a)(c - a)}, & a \le x < c, \\[10pt]
\dfrac{2}{b - a}, & x = c, \\[10pt]
\dfrac{2(b - x)}{(b - a)(b - c)}, & c < x \le b, \\[10pt]
0, & \text{otherwise.}
\end{cases}
$$

When $a = 0$, $b = 1$, and $c = 0.5$, the distribution is symmetric around $0.5$ with peak density $f(0.5) = 2$.

---

## 3. Expected Penalty Over the Three Regions

Partitioning the support $[a, b]$ at $t_1$ and $t_2$ yields three disjoint regions:

1. **Region 1 ($[a, t_1]$):** Events detected at $t_1$:
   $$P_1(t_1) = \int_{a}^{t_1} (t_1 - x)^2 f(x; a, b, c)\, dx$$

2. **Region 2 ($[t_1, t_2]$):** Events detected at $t_2$:
   $$P_2(t_1, t_2) = \int_{t_1}^{t_2} (t_2 - x)^2 f(x; a, b, c)\, dx$$

3. **Region 3 ($[t_2, b]$):** Events detected at the horizon $b$:
   $$P_3(t_2) = \int_{t_2}^{b} (b - x)^2 f(x; a, b, c)\, dx$$

---

## 4. Total Expected Penalty

Summing the contributions across all three regions gives the total expected quadratic staleness:

$$
\mathbb{E}[P(t_1, t_2)] = \int_{a}^{t_1} (t_1 - x)^2 f(x)\, dx + \int_{t_1}^{t_2} (t_2 - x)^2 f(x)\, dx + \int_{t_2}^{b} (b - x)^2 f(x)\, dx
$$

---

## 5. Optimization Problem

The optimal observation schedule $(t_1^*, t_2^*)$ solves the constrained minimization problem:

$$
\begin{aligned}
\min_{t_1, t_2} \quad & \mathbb{E}[P(t_1, t_2)] \\
\text{subject to} \quad & a < t_1 < t_2 < b
\end{aligned}
$$

In both the Python (`scipy.optimize.minimize` with `method="Nelder-Mead"`) and MATLAB (`fminsearch`) implementations, the ordering constraint $a < t_1 < t_2 < b$ is enforced via a barrier that returns $+\infty$ whenever the constraint is violated.

---

## 6. Variables and Notation

| Symbol | Description | Default Value |
| :--- | :--- | :--- |
| $a$ | Lower bound of the observation window | $0.0$ |
| $b$ | Upper bound (horizon) of the observation window | $1.0$ |
| $c$ | Mode (peak) of the triangular event distribution ($a \le c \le b$) | $0.5$ |
| $t_1$ | First real-time observation instant ($a < t_1 < t_2$) | — |
| $t_2$ | Second real-time observation instant ($t_1 < t_2 < b$) | — |
| $\mathbb{E}[P]$ | Total expected quadratic delay (staleness penalty) | — |
