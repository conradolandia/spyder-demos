import numpy as np
import matplotlib
import matplotlib.pyplot as plt


def generate_torus_plot(ax, face_color="#395979"):
    """Generate a colored 3D torus."""
    R = 3.0  # Major radius
    r = 1.0  # Minor radius

    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, 2 * np.pi, 50)

    u, v = np.meshgrid(u, v)

    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)

    norm = matplotlib.colors.Normalize(
        vmin=z.min(),
        vmax=z.max(),
    )

    facecolors = matplotlib.cm.plasma(norm(z))

    ax.set_facecolor(face_color)

    ax.plot_surface(
        x,
        y,
        z,
        facecolors=facecolors,
        linewidth=0,
        antialiased=True,
        shade=False,
    )

    ax.set_box_aspect((1, 1, 1))
    ax.set_title("Parametric Torus")


def generate_trisurface_plot(ax, face_color="#395979"):
    """Generate a triangulated surface."""

    n = 1000
    theta = 2 * np.pi * np.random.rand(n)
    r = np.random.rand(n)

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = np.sin(8 * r)

    ax.set_facecolor(face_color)

    ax.plot_trisurf(
        x,
        y,
        z,
        cmap="viridis",
        linewidth=0.2,
    )

    ax.set_title("Triangulated Surface")


def plot_figures(face_color="#395979",
                 figsize=(8, 5),
                 seed=None):
    """Render the torus and the triangulated surface side by side."""
    if seed is not None:
        np.random.seed(seed)

    fig = plt.figure(figsize=figsize, facecolor=face_color)
    fig.patch.set_facecolor(face_color)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.tick_params(colors="white")
    ax1.xaxis.label.set_color("white")
    ax1.yaxis.label.set_color("white")
    ax1.zaxis.label.set_color("white")
    ax1.title.set_color("white")
    
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.tick_params(colors="white")
    ax2.xaxis.label.set_color("white")
    ax2.yaxis.label.set_color("white")
    ax2.zaxis.label.set_color("white")
    ax2.title.set_color("white")

    generate_torus_plot(ax1, face_color=face_color)
    generate_trisurface_plot(ax2, face_color=face_color)

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    plot_figures(seed=0)