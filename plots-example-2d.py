#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 15:31:56 2026

@author: andi
"""

"""
2D matplotlib plot demos for the Spyder IDE.

Pairs of plots: wind rose + temperature heatmap, wind quiver +
temperature contours, streamlines + penguin hexbin, plus a monthly
temperature ridgeline and a Jacksboro shaded-relief map.
"""

# Third party imports
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm
import matplotlib.colors
from scipy.stats import gaussian_kde

from plot_demo_data import (
    load_chicago_daily_2025,
    load_chicago_hourly_2025,
    load_great_lakes_snapshot,
    load_jacksboro_dem,
    load_penguins,
)

plt.style.use("dark_background")


def generate_wind_rose(ax, face_color="#395979"):
    """Wind rose from hourly Chicago O'Hare wind in 2025."""
    hourly = load_chicago_hourly_2025()
    direction = hourly["wind_dir_deg"].to_numpy(dtype=float)
    speed = hourly["wind_ms"].to_numpy(dtype=float)
    valid = np.isfinite(direction) & np.isfinite(speed)
    direction = np.mod(direction[valid], 360.0)
    speed = speed[valid]

    n_sectors = 16
    edges = np.linspace(0.0, 360.0, n_sectors + 1)
    counts, _ = np.histogram(direction, bins=edges)
    mean_speed = np.zeros(n_sectors)
    for i in range(n_sectors):
        mask = (direction >= edges[i]) & (direction < edges[i + 1])
        if np.any(mask):
            mean_speed[i] = speed[mask].mean()

    theta = np.deg2rad(edges[:-1] + 180.0 / n_sectors)
    width = 2 * np.pi / n_sectors * 0.9
    frequency = 100.0 * counts / counts.sum()

    ax.set_facecolor(face_color)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    bars = ax.bar(theta, frequency, width=width, bottom=0.0)

    speed_norm = matplotlib.colors.Normalize(
        vmin=mean_speed.min(), vmax=mean_speed.max()
    )
    for value, plot_bar in zip(mean_speed, bars):
        plot_bar.set_facecolor(plt.cm.viridis(speed_norm(value)))
        plot_bar.set_alpha(0.9)

    ax.set_title("Chicago O'Hare wind rose, 2025")
    ax.text(
        0.5, -0.12, "Radius: frequency (%)",
        transform=ax.transAxes, ha="center", va="top", fontsize=9,
    )


def generate_temperature_heatmap(ax, face_color="#395979"):
    """Chicago daily high temperature by month and day of month."""
    daily = load_chicago_daily_2025()
    grid = np.full((12, 31), np.nan)
    for date, temp in zip(daily["date"], daily["temp_max_c"]):
        grid[date.month - 1, date.day - 1] = temp

    ax.set_facecolor(face_color)
    cmap = plt.cm.coolwarm.copy()
    cmap.set_bad("#2a2a2a")
    image = ax.imshow(
        np.ma.masked_invalid(grid),
        cmap=cmap,
        interpolation="nearest",
        aspect="auto",
        origin="upper",
    )
    ax.set_xticks(np.arange(0, 31, 5))
    ax.set_xticklabels(np.arange(1, 32, 5))
    ax.set_yticks(np.arange(12))
    ax.set_yticklabels(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
    ax.set_xlabel("Day of month")
    ax.set_ylabel("Month")
    ax.set_title("Chicago daily high temperature, 2025")
    plt.colorbar(image, ax=ax, label="Daily high (°C)")


def generate_wind_quiver(ax, face_color="#395979"):
    """10 m wind vectors over the Great Lakes."""
    field = load_great_lakes_snapshot()

    ax.set_facecolor(face_color)
    quiver = ax.quiver(
        field["lon"],
        field["lat"],
        field["u10"],
        field["v10"],
        field["speed_10"],
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=4,
        width=0.004,
    )
    plt.colorbar(quiver, ax=ax, label="Wind speed (m/s)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.set_title("Great Lakes 10 m wind, 15 Jan 2025 12:00 UTC")


def generate_temperature_contours(ax, face_color="#395979"):
    """Filled contours of 2 m temperature over the Great Lakes."""
    field = load_great_lakes_snapshot()

    ax.set_facecolor(face_color)
    contour = ax.contourf(
        field["lon"], field["lat"], field["temp_c"],
        levels=16, cmap="coolwarm",
    )
    plt.colorbar(contour, ax=ax, label="2 m temperature (°C)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Great Lakes 2 m temperature, 15 Jan 2025 12:00 UTC")


def generate_wind_streamlines(ax, face_color="#395979"):
    """Streamlines of 10 m wind over the Great Lakes."""
    field = load_great_lakes_snapshot()

    ax.set_facecolor(face_color)
    strm = ax.streamplot(
        field["lon"],
        field["lat"],
        field["u10"],
        field["v10"],
        color=field["speed_10"],
        cmap="viridis",
        density=1.2,
    )
    plt.colorbar(strm.lines, ax=ax, label="Wind speed (m/s)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Great Lakes surface wind streamlines, 15 Jan 2025 12:00 UTC")


def generate_penguin_hexbin(ax, face_color="#395979"):
    """Hexbin density of Palmer penguin bill measurements."""
    penguins = load_penguins()

    ax.set_facecolor(face_color)
    hb = ax.hexbin(
        penguins["bill_length_mm"],
        penguins["bill_depth_mm"],
        gridsize=22,
        cmap="magma",
        mincnt=1,
    )
    plt.colorbar(hb, ax=ax, label="Count")
    ax.set_xlabel("Bill length (mm)")
    ax.set_ylabel("Bill depth (mm)")
    ax.set_title("Palmer penguins bill length vs depth")


def generate_temperature_ridgeline(ax, face_color="#395979"):
    """Monthly densities of Chicago daily high temperature."""
    daily = load_chicago_daily_2025()
    months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    temps = daily["temp_max_c"].to_numpy(dtype=float)
    month_ids = daily["date"].dt.month.to_numpy()
    x = np.linspace(np.nanmin(temps) - 2, np.nanmax(temps) + 2, 300)
    colors = plt.cm.coolwarm(np.linspace(0.15, 0.85, 12))

    ax.set_facecolor(face_color)
    for i, month in enumerate(range(1, 13)):
        sample = temps[month_ids == month]
        density = gaussian_kde(sample)(x)
        density = density / density.max()
        baseline = (11 - i) * 0.7
        ax.fill_between(x, baseline, baseline + density, color=colors[i], alpha=0.85)
        ax.plot(x, baseline + density, color="white", lw=0.6, alpha=0.6)

    ax.set_yticks([(11 - i) * 0.7 + 0.15 for i in range(12)])
    ax.set_yticklabels(months)
    ax.set_xlabel("Daily high temperature (°C)")
    ax.set_title("Chicago daily high temperature by month, 2025")


def generate_relief_plot(ax, face_color="#395979"):
    """Shaded-relief map of the Jacksboro fault DEM."""
    dem = load_jacksboro_dem(stride=2)
    elevation = dem["elevation_m"]
    light = matplotlib.colors.LightSource(315, 45)
    rgb = light.shade(elevation, cmap=matplotlib.cm.gist_earth)

    ax.set_facecolor(face_color)
    ax.imshow(
        rgb,
        origin="upper",
        extent=[dem["lon"].min(), dem["lon"].max(),
                dem["lat"].min(), dem["lat"].max()],
        aspect="auto",
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Jacksboro fault shaded relief")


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
        (generate_wind_rose, "polar"),
        (generate_temperature_heatmap, None),
    ], face_color='#000')

    create_figure([
        (generate_wind_quiver, None),
        (generate_temperature_contours, None),
    ], face_color='#000')

    create_figure(
        [(generate_temperature_ridgeline, None)],
        figsize=(7, 5),
        face_color='#000',
    )

    create_figure([
        (generate_wind_streamlines, None),
        (generate_penguin_hexbin, None),
    ], face_color='#000')

    #create_figure([(generate_relief_plot, None)], figsize=(6, 5))

    plt.show()


if __name__ == "__main__":
    main()
