#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 15:37:06 2026

@author: andi
"""

"""
3D & mathematical matplotlib plot demos for the Spyder IDE.

Pairs of plots: terrain + torus, sphere + Möbius strip,
surface + trisurface, wireframe + contours, scatter + 3D quiver,
bars + helix, plus a trefoil knot and a Lorenz attractor.
"""

# Third party imports
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm
import matplotlib.colors

plt.style.use("dark_background")


def generate_terrain_plot(ax, face_color="#395979"):
    """Synthetic terrain rendered as a shaded 3D surface."""
    n = 120
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    x, y = np.meshgrid(x, y)

    z = (
        1.5 * np.exp(-(x**2 + y**2))
        + 0.7 * np.exp(-((x - 1.5)**2 + (y - 0.5)**2) * 2)
        + 0.3 * np.sin(3 * x) * np.cos(2 * y)
    )

    light = matplotlib.colors.LightSource(315, 45)
    rgb = light.shade(z, cmap=matplotlib.cm.gist_earth)

    ax.set_facecolor(face_color)
    ax.plot_surface(
        x, y, z,
        facecolors=rgb,
        linewidth=0,
        antialiased=False,
        shade=False,
    )
    ax.set_title("Terrain DEM")


def generate_torus_plot(ax, face_color="#395979"):
    """Colored 3D torus."""
    R = 3.0  # Major radius
    r = 1.0  # Minor radius

    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, 2 * np.pi, 50)
    u, v = np.meshgrid(u, v)

    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)

    norm = matplotlib.colors.Normalize(vmin=z.min(), vmax=z.max())
    facecolors = matplotlib.cm.plasma(norm(z))

    ax.set_facecolor(face_color)
    ax.plot_surface(
        x, y, z,
        facecolors=facecolors,
        linewidth=0,
        antialiased=True,
        shade=False,
    )
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("Parametric Torus")


def generate_sphere_plot(ax, face_color="#395979"):
    """Parametric sphere."""
    u = np.linspace(0, 2 * np.pi, 80)
    v = np.linspace(0, np.pi, 40)
    u, v = np.meshgrid(u, v)

    x = np.cos(u) * np.sin(v)
    y = np.sin(u) * np.sin(v)
    z = np.cos(v)

    ax.set_facecolor(face_color)
    ax.plot_surface(x, y, z, cmap="coolwarm", linewidth=0, antialiased=True)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("Sphere")


def generate_mobius_plot(ax, face_color="#395979"):
    """Möbius strip."""
    u = np.linspace(0, 2 * np.pi, 200)
    v = np.linspace(-0.5, 0.5, 20)
    u, v = np.meshgrid(u, v)

    x = (1 + v * np.cos(u / 2)) * np.cos(u)
    y = (1 + v * np.cos(u / 2)) * np.sin(u)
    z = v * np.sin(u / 2)

    ax.set_facecolor(face_color)
    ax.plot_surface(x, y, z, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_box_aspect((1, 1, 0.6))
    ax.set_title("Möbius Strip")


def generate_surface_plot(ax, face_color="#395979"):
    """Mathematical surface z = sin(x) cos(y)."""
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    x, y = np.meshgrid(x, y)
    z = np.sin(x) * np.cos(y)

    ax.set_facecolor(face_color)
    ax.plot_surface(x, y, z, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_title("Surface Plot")


def generate_trisurface_plot(ax, face_color="#395979"):
    """Triangulated surface from scattered points."""
    n = 1000
    theta = 2 * np.pi * np.random.rand(n)
    r = np.random.rand(n)

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = np.sin(8 * r)

    ax.set_facecolor(face_color)
    ax.plot_trisurf(x, y, z, cmap="viridis", linewidth=0.2)
    ax.set_title("Triangulated Surface")


def generate_wireframe_plot(ax, face_color="#395979"):
    """3D wireframe surface."""
    x = np.linspace(-2, 2, 40)
    y = np.linspace(-2, 2, 40)
    x, y = np.meshgrid(x, y)
    z = np.cos(np.sqrt(x**2 + y**2))

    ax.set_facecolor(face_color)
    ax.plot_wireframe(x, y, z, color="cyan", linewidth=0.6)
    ax.set_title("Wireframe")


def generate_contour3d_plot(ax, face_color="#395979"):
    """3D contour lines of z = sin(x) cos(y)."""
    x = np.linspace(-3, 3, 80)
    y = np.linspace(-3, 3, 80)
    x, y = np.meshgrid(x, y)
    z = np.sin(x) * np.cos(y)

    ax.set_facecolor(face_color)
    ax.contour3D(x, y, z, 50, cmap="plasma")
    ax.set_title("3D Contours")


def generate_scatter3d(ax, face_color="#395979"):
    """Random 3D scatter plot."""
    n = 300
    x = np.random.randn(n)
    y = np.random.randn(n)
    z = np.random.randn(n)
    colors = np.sqrt(x**2 + y**2 + z**2)

    ax.set_facecolor(face_color)
    ax.scatter(x, y, z, c=colors, cmap="viridis", s=20)
    ax.set_title("3D Scatter")


def generate_quiver3d_plot(ax, face_color="#395979"):
    """3D vector field drawn with arrows."""
    n = 5
    g = np.linspace(-1, 1, n)
    X, Y, Z = np.meshgrid(g, g, g)

    U = -Y
    V = X
    W = 0.3 * Z

    ax.set_facecolor(face_color)
    ax.quiver(
        X, Y, Z, U, V, W,
        length=0.3, normalize=True, color="gold",
    )
    ax.set_title("3D Vector Field")


def generate_bar3d_plot(ax, face_color="#395979"):
    """3D bar chart."""
    n = 5
    x = np.arange(n)
    y = np.arange(n)
    x, y = np.meshgrid(x, y)
    x, y = x.ravel(), y.ravel()

    z = np.zeros_like(x)
    dx = dy = 0.6
    dz = np.random.rand(n * n) * 4 + 1

    ax.set_facecolor(face_color)
    ax.bar3d(
        x, y, z, dx, dy, dz,
        shade=True,
        color=plt.cm.plasma(dz / dz.max()),
    )
    ax.set_title("3D Bars")


def generate_helix_plot(ax, face_color="#395979"):
    """3D helix."""
    t = np.linspace(0, 20 * np.pi, 1000)
    x = np.cos(t)
    y = np.sin(t)
    z = t

    ax.set_facecolor(face_color)
    ax.plot(x, y, z, color="gold", linewidth=2)
    ax.set_title("3D Helix")


def generate_knot_plot(ax, face_color="#395979"):
    """Trefoil knot."""
    t = np.linspace(0, 2 * np.pi, 600)

    x = np.sin(t) + 2 * np.sin(2 * t)
    y = np.cos(t) - 2 * np.cos(2 * t)
    z = -np.sin(3 * t)

    ax.set_facecolor(face_color)
    ax.plot(x, y, z, color="cyan", linewidth=3)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("Trefoil Knot")


def generate_lorenz_plot(ax, face_color="#395979"):
    """Lorenz attractor trajectory."""
    dt = 0.01
    steps = 5000
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    points = np.empty((steps, 3))
    points[0] = (0.0, 1.0, 1.05)

    for i in range(steps - 1):
        x, y, z = points[i]
        points[i + 1] = (
            x + sigma * (y - x) * dt,
            y + (x * (rho - z) - y) * dt,
            z + (x * y - beta * z) * dt,
        )

    ax.set_facecolor(face_color)
    ax.plot(
        points[:, 0], points[:, 1], points[:, 2],
        color="lime", linewidth=0.5,
    )
    ax.set_title("Lorenz Attractor")


def create_figure(plots, figsize=(12, 5), face_color="#395979"):
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(face_color)

    for i, (func, projection) in enumerate(plots, start=1):
        ax = fig.add_subplot(1, len(plots), i, projection=projection)
        func(ax)

    plt.tight_layout()
    return fig


def main():
    create_figure([
        (generate_terrain_plot, "3d"),
        (generate_torus_plot, "3d"),
    ])

    create_figure([
        (generate_sphere_plot, "3d"),
        (generate_mobius_plot, "3d"),
    ])

    create_figure([
        (generate_surface_plot, "3d"),
        (generate_trisurface_plot, "3d"),
    ])

    create_figure([
        (generate_wireframe_plot, "3d"),
        (generate_contour3d_plot, "3d"),
    ])

    create_figure([
        (generate_scatter3d, "3d"),
        (generate_quiver3d_plot, "3d"),
    ])

    create_figure([
        (generate_bar3d_plot, "3d"),
        (generate_helix_plot, "3d"),
    ])

    create_figure([(generate_knot_plot, "3d")], figsize=(5, 5))
    create_figure([(generate_lorenz_plot, "3d")], figsize=(5, 5))

    plt.show()


if __name__ == "__main__":
    main()