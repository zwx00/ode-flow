# =============================================================================
# ode_flow_panel.py
# =============================================================================
# Interactive ODE visualizer implemented with Matplotlib + Panel
# - Demo 1: Newton's Cooling (slope field + solution curve)
# - Demo 2: Lotka–Volterra predator–prey (streamplot + nullclines + trajectory)
#
# Run locally:
#   pip install panel matplotlib numpy
#   panel serve ode_flow_panel.py --autoreload --show
# =============================================================================

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import panel as pn  # type: ignore

pn.extension("mathjax")

# --------------------------- numerics ----------------------------------------

def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate_rk4(f, t_span, y0, h):
    t0, t1 = float(t_span[0]), float(t_span[1])
    n = int(np.ceil(abs(t1 - t0) / abs(h))) + 1
    h = np.sign(t1 - t0) * abs(h)
    T = np.empty(n)
    Y = np.empty((n, len(np.atleast_1d(y0))))
    t = t0
    y = np.asarray(y0, dtype=float)
    for i in range(n):
        T[i] = t
        Y[i] = y
        if (h > 0 and t + h > t1) or (h < 0 and t + h < t1):
            y = rk4_step(f, t, y, t1 - t)
            t = t1
        elif i < n - 1:
            y = rk4_step(f, t, y, h)
            t = t + h
    return T, Y


# --------------------------- models -----------------------------------------
# Cooling
COOL_K = 0.5
T_ROOM = 22.0


def cooling_f(x, y):  # y' = -k (y - T_room)
    return -COOL_K * (y - T_ROOM)


# Lotka–Volterra
A, B, C, D = 1.0, 0.8, 1.2, 0.6


def lv_f(x, y):
    return A * x - B * x * y


def lv_g(x, y):
    return -C * y + D * x * y


# --------------------------- figure builders --------------------------------

def build_cooling_figure(
    y0: float = 60.0,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    density: int = 21,
    arrow_frac: float = 0.75,
) -> Figure:
    """Slope field with constant-length arrows and a single solution curve."""
    xlim = (0.0, 10.0 * float(x_scale))
    ylim = (10.0, 90.0 * float(y_scale))

    x = np.linspace(*xlim, int(density))
    y = np.linspace(*ylim, int(density))
    X, Y = np.meshgrid(x, y)

    M = cooling_f(X, Y)
    magnitude = np.abs(M)
    U = np.ones_like(M)
    V = M
    norm = np.sqrt(U ** 2 + V ** 2) + 1e-12
    U = U / norm
    V = V / norm

    # length of arrows in data units relative to grid spacing
    dx = (xlim[1] - xlim[0]) / max(density - 1, 1)
    dy = (ylim[1] - ylim[0]) / max(density - 1, 1)
    length = arrow_frac * np.hypot(dx, dy)
    U = U * length
    V = V * length

    # Integrate one trajectory
    def dyn(t, state):
        x_val, y_val = state
        return np.array([1.0, cooling_f(x_val, y_val)])

    _, Yf = integrate_rk4(dyn, (0.0, xlim[1]), np.array([0.0, float(y0)]), h=0.05)

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    q = ax.quiver(
        X,
        Y,
        U,
        V,
        magnitude,
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.004,
        headwidth=3.5,
        headlength=5.5,
        headaxislength=4.5,
        pivot="mid",
    )
    ax.plot(Yf[:, 0], Yf[:, 1], color="#7e57c2", linewidth=2.5, label="solution")

    ax.set(
        title="Cooling coffee — normalized arrows colored by |slope|",
        xlim=xlim,
        ylim=ylim,
        xlabel="time (minutes)",
        ylabel="temperature (°C)",
    )
    ax.legend(loc="upper left")
    cbar = fig.colorbar(q, ax=ax)
    cbar.set_label("magnitude")
    return fig


def build_lv_figure(
    x0: float = 2.0,
    y0: float = 1.0,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    density: float = 1.4,
) -> Figure:
    """Phase portrait with streamlines, nullclines and one trajectory."""
    xlim = (0.0, 6.0 * float(x_scale))
    ylim = (0.0, 6.0 * float(y_scale))

    xx = np.linspace(*xlim, 200)
    yy = np.linspace(*ylim, 200)
    X, Y = np.meshgrid(xx, yy)

    U = lv_f(X, Y)
    V = lv_g(X, Y)
    speed = np.hypot(U, V) + 1e-12

    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    strm = ax.streamplot(
        X,
        Y,
        U,
        V,
        color=speed,
        cmap="viridis",
        density=float(density),
        arrowsize=1.6,
        linewidth=1.2,
    )

    # Nullclines
    ax.contour(X, Y, U, levels=[0], colors="k", linewidths=1.5)
    ax.contour(X, Y, V, levels=[0], colors="k", linestyles="--", linewidths=1.5)

    # One trajectory
    def dyn(t, state):
        x_val, y_val = state
        x_val = max(0.0, float(x_val))
        y_val = max(0.0, float(y_val))
        return np.array([lv_f(x_val, y_val), lv_g(x_val, y_val)])

    _, Yf = integrate_rk4(dyn, (0.0, 25.0), np.array([float(x0), float(y0)]), h=0.02)
    ax.plot(Yf[:, 0], Yf[:, 1], color="#7e57c2", linewidth=2.2, label="trajectory")
    ax.scatter([x0], [y0], s=20, color="#1f77b4", zorder=3, label="start")

    ax.set(
        title="Predator–prey — streamlines colored by speed",
        xlim=xlim,
        ylim=ylim,
        xlabel="rabbits (x)",
        ylabel="foxes (y)",
        aspect="equal",
    )
    ax.legend(loc="upper right")
    cbar = fig.colorbar(strm.lines, ax=ax)
    cbar.set_label("magnitude")
    return fig


# --------------------------- UI ---------------------------------------------

demo = pn.widgets.RadioButtonGroup(
    name="Demo",
    options={"Cooling (first-order)": "cooling", "Predator–Prey (system)": "lv"},
    value="cooling",
    button_type="primary",
)

# Cooling controls
cool_y0 = pn.widgets.FloatInput(name="initial temperature (y0)", value=60.0, step=0.1)
cool_xscale = pn.widgets.FloatInput(name="x scale", value=1.0, step=0.1, start=0.1)
cool_yscale = pn.widgets.FloatInput(name="y scale", value=1.0, step=0.1, start=0.1)
cool_density = pn.widgets.IntSlider(name="density", value=21, start=9, end=61, step=1)
cool_arrow = pn.widgets.FloatSlider(name="arrow length (0–1 of cell diag)", value=0.75, start=0.2, end=1.2, step=0.05)

cool_controls = pn.Card(
    pn.GridBox(
        cool_y0,
        cool_xscale,
        cool_yscale,
        cool_density,
        cool_arrow,
        ncols=2,
    ),
    title="Cooling controls",
)

# LV controls
lv_x0 = pn.widgets.FloatInput(name="initial rabbits (x0)", value=2.0, step=0.1, start=0.1)
lv_y0 = pn.widgets.FloatInput(name="initial foxes (y0)", value=1.0, step=0.1, start=0.1)
lv_xscale = pn.widgets.FloatInput(name="x scale", value=1.0, step=0.1, start=0.1)
lv_yscale = pn.widgets.FloatInput(name="y scale", value=1.0, step=0.1, start=0.1)
lv_density = pn.widgets.FloatSlider(name="stream density", value=1.4, start=0.6, end=2.0, step=0.1)

lv_controls = pn.Card(
    pn.GridBox(
        lv_x0,
        lv_y0,
        lv_xscale,
        lv_yscale,
        lv_density,
        ncols=2,
    ),
    title="Predator–Prey controls",
)

# Plot pane and dynamic binding
plot_pane = pn.pane.Matplotlib(height=600, sizing_mode="stretch_width", tight=True)


def _update_plot(demo_value, **kwargs):
    if demo_value == "cooling":
        fig = build_cooling_figure(
            y0=cool_y0.value,
            x_scale=cool_xscale.value,
            y_scale=cool_yscale.value,
            density=cool_density.value,
            arrow_frac=cool_arrow.value,
        )
    else:
        fig = build_lv_figure(
            x0=lv_x0.value,
            y0=lv_y0.value,
            x_scale=lv_xscale.value,
            y_scale=lv_yscale.value,
            density=lv_density.value,
        )
    plot_pane.object = fig


# Trigger updates when any control changes
for w in [
    demo,
    cool_y0,
    cool_xscale,
    cool_yscale,
    cool_density,
    cool_arrow,
    lv_x0,
    lv_y0,
    lv_xscale,
    lv_yscale,
    lv_density,
]:
    w.param.watch(lambda *_: _update_plot(demo.value), "value")


# Conditional visibility
@pn.depends(demo, watch=True)
def _toggle_controls(demo_value):
    cool_controls.visible = demo_value == "cooling"
    lv_controls.visible = demo_value == "lv"


# Initial render
_update_plot("cooling")
_toggle_controls("cooling")

# Layout
header = pn.pane.Markdown("## Interactive ODE Visualizer", sizing_mode="stretch_width")

# Equations — render with Matplotlib mathtext (reliable everywhere)

def _make_eq_pane(title: str, latex: str) -> pn.pane.Matplotlib:
    fig, ax = plt.subplots(figsize=(8, 1.4), constrained_layout=True)
    ax.axis("off")
    # Title on its own line to avoid baseline/kerning issues with mathtext
    ax.text(0.02, 0.75, title, fontsize=16, ha="left", va="center", fontweight="bold")
    # Equation below, left-aligned
    ax.text(0.02, 0.3, f"${latex}$", fontsize=22, ha="left", va="center")
    return pn.pane.Matplotlib(fig, tight=True, height=100, sizing_mode="stretch_width")

cooling_eq = _make_eq_pane(
    "Cooling (Newton’s law)", r"\frac{dy}{dt} = -k\,(y - T_{\mathrm{room}})"
)

lv_eq = _make_eq_pane(
    "Predator–prey (Lotka–Volterra)", r"\frac{dx}{dt} = A\,x - B\,x\,y\;,\quad\frac{dy}{dt} = -C\,y + D\,x\,y"
)

# Plain-language explanation of equation variables (dynamic)
explanation = pn.pane.Markdown(sizing_mode="stretch_width")

@pn.depends(demo, watch=True)
def _update_explanation(_=None):
    if demo.value == "cooling":
        explanation.object = (
            "**Variables (Cooling):** "
            "- y(t): object temperature in °C. "
            "- t: time in minutes. "
            "- k > 0: cooling rate constant (larger k → faster cooling). "
            "- T_room: ambient room temperature (°C).\n\n"
            "In words: the object cools toward the room temperature at a rate proportional to the temperature difference."
        )
    else:
        explanation.object = (
            "**Variables (Predator–prey):** "
            "- x(t): rabbits (prey). "
            "- y(t): foxes (predators). "
            "- A: rabbit intrinsic growth rate. "
            "- B: predation rate coefficient (rabbit loss per encounter). "
            "- C: fox natural death rate (without rabbits). "
            "- D: fox growth per rabbit encounter.\n\n"
            "In words: rabbits grow on their own but are removed by foxes; foxes decline without rabbits but increase when prey is abundant."
        )

# Materialize initial text
_update_explanation()

controls_row = pn.Row(cool_controls, lv_controls, sizing_mode="stretch_width")
app = pn.Column(header, cooling_eq, lv_eq, demo, explanation, controls_row, plot_pane, sizing_mode="stretch_both")

# Make servable for `panel serve`
app.servable()

# Allow running via `python ode_flow_panel.py` as well
if __name__ == "__main__":
    pn.serve(app, show=True, autoreload=True) 