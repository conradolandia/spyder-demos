#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 15:31:56 2026

@author: andi
"""

"""
2D & classic matplotlib plot demos for the Spyder IDE.

Pairs of plots: polar + heatmap, quiver + filled contours,
streamlines + hexbin, plus a ridgeline density and a shaded relief map.
"""

# Third party imports
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm
import matplotlib.colors

plt.style.use("dark_background")


def generate_polar_plot(ax, face_color="#395979"):
    """Generate an example polar slice plot."""
    n_slices = 20
    theta = np.linspace(0.0, 2 * np.pi, n_slices, endpoint=False)
    radii = 10 * np.random.rand(n_slices)
    width = np.pi / 4 * np.random.rand(n_slices)

    ax.set_facecolor(face_color)
    bars = ax.bar(theta, radii, width=width, bottom=0.0)

    for radius, plot_bar in zip(radii, bars):
        plot_bar.set_facecolor(plt.cm.viridis(radius / 10.0))
        plot_bar.set_alpha(0.5)

    ax.set_title("Polar Plot")


def generate_heatmap(ax, face_color="#395979"):
    """Random 2D heatmap with a colourbar."""
    data = np.random.rand(20, 20)

    ax.set_facecolor(face_color)
    image = ax.imshow(data, cmap="viridis", interpolation="nearest")

    ax.set_title("Heatmap")
    plt.colorbar(image, ax=ax)


def generate_quiver_plot(ax, face_color="#395979"):
    """2D vector field drawn with arrows."""
    x = np.linspace(-2, 2, 20)
    y = np.linspace(-2, 2, 20)
    x, y = np.meshgrid(x, y)
    u, v = -y, x

    ax.set_facecolor(face_color)
    ax.quiver(x, y, u, v, color="gold")
    ax.set_aspect("equal")
    ax.set_title("Quiver Field")


def generate_contourf_plot(ax, face_color="#395979"):
    """Filled contour plot of a smooth 2D function."""
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    x, y = np.meshgrid(x, y)
    z = np.sin(x) * np.cos(y)

    ax.set_facecolor(face_color)
    contour = ax.contourf(x, y, z, levels=20, cmap="viridis")
    plt.colorbar(contour, ax=ax)
    ax.set_title("Filled Contours")


def generate_stream_plot(ax, face_color="#395979"):
    """Streamlines of a swirling vector field, coloured by local speed."""
    n = 200
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    x, y = np.meshgrid(x, y)

    r2 = x**2 + y**2
    u = -y / (r2 + 0.6)
    v = x / (r2 + 0.6)
    speed = np.sqrt(u**2 + v**2)

    ax.set_facecolor(face_color)
    strm = ax.streamplot(x, y, u, v, color=speed, cmap="plasma", density=1.4)
    plt.colorbar(strm.lines, ax=ax, label="speed")
    ax.set_title("Streamlines")


def generate_hexbin_plot(ax, face_color="#395979"):
    """Hexbin density of a two-cluster point cloud."""
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(0, 1, 2000), rng.normal(3, 0.8, 1500)])
    y = np.concatenate([rng.normal(0, 1, 2000), rng.normal(2, 1.2, 1500)])

    ax.set_facecolor(face_color)
    hb = ax.hexbin(x, y, gridsize=35, cmap="magma", mincnt=1)
    plt.colorbar(hb, ax=ax)
    ax.set_title("Hexbin Density")


def generate_ridgeline_plot(ax, face_color="#395979"):
    """Stacked 'joyplot' of overlapping Gaussian densities."""
    n_layers = 8
    x = np.linspace(0, 10, 300)
    rng = np.random.default_rng(42)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, n_layers))

    ax.set_facecolor(face_color)
    for i in range(n_layers):
        mu = rng.uniform(2, 8)
        sigma = rng.uniform(0.5, 1.5)
        y = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        baseline = (n_layers - 1 - i) * 0.6
        ax.fill_between(x, baseline, baseline + y, color=colors[i], alpha=0.85)
        ax.plot(x, baseline + y, color="white", lw=0.6, alpha=0.6)

    ax.set_yticks([])
    ax.set_title("Ridgeline Density")


def generate_relief_plot(ax, face_color="#395979"):
    """Shaded-relief map from synthetic terrain (2D LightSource demo)."""
    n = 256
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    x, y = np.meshgrid(x, y)

    z = (
        2.0 * np.exp(-(x**2 + y**2))
        + 0.8 * np.exp(-((x - 1.5)**2 + (y - 0.5)**2) * 2)
        + 0.4 * np.sin(3 * x) * np.cos(2 * y)
    )

    light = matplotlib.colors.LightSource(315, 45)
    rgb = light.shade(z, cmap=matplotlib.cm.gist_earth)

    ax.set_facecolor(face_color)
    ax.imshow(rgb, origin="lower", extent=[x.min(), x.max(), y.min(), y.max()])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Shaded Relief")


def create_figure(plots, figsize=(12, 5), face_color="#395979"):
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(face_color)

    for i, (func, projection) in enumerate(plots, start=1):
        ax = fig.add_subplot(1, len(plots), i, projection=projection)
        func(ax, face_color)

    plt.tight_layout()
    return fig


def main():
    create_figure([
        (generate_polar_plot, "polar"),
        (generate_heatmap, None),
    ], face_color='#000')

    create_figure([
        (generate_quiver_plot, None),
        (generate_contourf_plot, None),
    ], face_color='#000')
    
    create_figure([(generate_ridgeline_plot, None)], figsize=(7, 5), face_color='#000')

    create_figure([
        (generate_stream_plot, None),
        (generate_hexbin_plot, None),
    ], face_color='#000')

    #create_figure([(generate_relief_plot, None)], figsize=(6, 5))

    plt.show()


if __name__ == "__main__":
    main()