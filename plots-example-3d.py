#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 15:37:06 2026

@author: andi
"""

"""
3D matplotlib plot demos for the Spyder IDE.

Pairs of plots: Jacksboro terrain + Great Lakes temperature surface,
Earth temperature globe + penguin body-mass surface, Chicago
day-hour temperature surface + Jacksboro triangulation, wireframe +
3D temperature contours, penguin scatter + Great Lakes wind vectors,
penguin counts + AAPL price/volume path, plus a weekly Chicago weather
trajectory and a delay embedding of Chicago daily high temperature.
"""

# Third party imports
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm
import matplotlib.colors
from matplotlib.lines import Line2D
from matplotlib.tri import Triangulation
from scipy.interpolate import griddata

from plot_demo_data import (
    load_aapl_2025,
    load_chicago_daily_2025,
    load_chicago_hourly_2025,
    load_chicago_hourly_week,
    load_earth_temperature,
    load_great_lakes_snapshot,
    load_jacksboro_dem,
    load_penguins,
)

plt.style.use("dark_background")


def generate_terrain_plot(ax, face_color="#395979"):
    """Jacksboro fault DEM rendered as a shaded 3D surface."""
    dem = load_jacksboro_dem(stride=4)
    elevation = dem["elevation_m"]
    light = matplotlib.colors.LightSource(315, 45)
    rgb = light.shade(elevation, cmap=matplotlib.cm.gist_earth)

    ax.set_facecolor(face_color)
    ax.plot_surface(
        dem["lon"], dem["lat"], elevation,
        facecolors=rgb,
        linewidth=0,
        antialiased=False,
        shade=False,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Elevation (m)")
    ax.set_title("Jacksboro fault digital elevation model")


def generate_lakes_temperature_surface(ax, face_color="#395979"):
    """Great Lakes 2 m temperature as a 3D surface."""
    field = load_great_lakes_snapshot()

    ax.set_facecolor(face_color)
    ax.plot_surface(
        field["lon"], field["lat"], field["temp_c"],
        cmap="coolwarm",
        linewidth=0,
        antialiased=True,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("2 m temperature (°C)")
    ax.set_title("Great Lakes 2 m temperature surface, 15 Jan 2025 12:00 UTC")


def generate_earth_temperature_globe(ax, face_color="#395979"):
    """Earth globe coloured by 2 m mean temperature."""
    field = load_earth_temperature()
    lon = np.deg2rad(field["lon"])
    lat = np.deg2rad(field["lat"])

    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)

    norm = matplotlib.colors.Normalize(
        vmin=np.nanmin(field["temp_c"]),
        vmax=np.nanmax(field["temp_c"]),
    )
    facecolors = matplotlib.cm.coolwarm(norm(field["temp_c"]))

    ax.set_facecolor(face_color)
    ax.plot_surface(
        x, y, z,
        facecolors=facecolors,
        linewidth=0,
        antialiased=True,
        shade=False,
    )
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.set_title("Earth 2 m mean temperature, 15 Jan 2025")


def generate_penguin_mass_surface(ax, face_color="#395979"):
    """Interpolated Palmer penguin body mass over bill measurements."""
    penguins = load_penguins()
    colors = {"Adelie": "#4cc9f0", "Chinstrap": "#f72585", "Gentoo": "#b8f2e6"}

    ax.set_facecolor(face_color)
    handles = []
    for species, group in penguins.groupby("species"):
        length = group["bill_length_mm"].to_numpy(dtype=float)
        depth = group["bill_depth_mm"].to_numpy(dtype=float)
        mass = group["body_mass_g"].to_numpy(dtype=float)
        grid_length = np.linspace(length.min(), length.max(), 24)
        grid_depth = np.linspace(depth.min(), depth.max(), 24)
        grid_length, grid_depth = np.meshgrid(grid_length, grid_depth)
        grid_mass = griddata(
            (length, depth), mass, (grid_length, grid_depth), method="linear"
        )
        valid = np.isfinite(grid_mass)
        x = grid_length[valid]
        y = grid_depth[valid]
        z = grid_mass[valid]
        triangulation = Triangulation(x, y)
        triangles = triangulation.triangles
        edges = np.stack([
            np.hypot(
                x[triangles[:, 0]] - x[triangles[:, 1]],
                y[triangles[:, 0]] - y[triangles[:, 1]],
            ),
            np.hypot(
                x[triangles[:, 1]] - x[triangles[:, 2]],
                y[triangles[:, 1]] - y[triangles[:, 2]],
            ),
            np.hypot(
                x[triangles[:, 2]] - x[triangles[:, 0]],
                y[triangles[:, 2]] - y[triangles[:, 0]],
            ),
        ], axis=1)
        triangulation.set_mask(edges.max(axis=1) > 1.6)
        color = colors.get(species, "white")
        ax.plot_trisurf(
            triangulation,
            z,
            color=color,
            linewidth=0.1,
            antialiased=True,
            alpha=0.85,
        )
        handles.append(
            Line2D([0], [0], color=color, lw=3, label=species)
        )
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    ax.set_xlabel("Bill length (mm)")
    ax.set_ylabel("Bill depth (mm)")
    ax.set_zlabel("Body mass (g)")
    ax.set_title("Palmer penguins body mass surface")


def generate_chicago_temperature_surface(ax, face_color="#395979"):
    """Chicago 2 m temperature as a day-of-year by hour surface."""
    hourly = load_chicago_hourly_2025().dropna(subset=["temp_c"])
    day = hourly["time"].dt.day_of_year.to_numpy()
    hour = hourly["time"].dt.hour.to_numpy()
    temp = hourly["temp_c"].to_numpy(dtype=float)

    day_axis = np.arange(1, 366)
    hour_axis = np.arange(24)
    grid_day, grid_hour = np.meshgrid(day_axis, hour_axis)
    grid_temp = np.full(grid_day.shape, np.nan)
    grid_temp[hour, day - 1] = temp

    ax.set_facecolor(face_color)
    ax.plot_surface(
        grid_day, grid_hour, grid_temp,
        cmap="coolwarm",
        linewidth=0,
        antialiased=True,
    )
    ax.set_xlabel("Day of year")
    ax.set_ylabel("Hour")
    ax.set_zlabel("2 m temperature (°C)")
    ax.view_init(elev=28, azim=-58)
    ax.set_box_aspect((2.0, 1.0, 0.9))
    ax.set_title("Chicago 2 m temperature by day and hour, 2025")


def generate_jacksboro_trisurface(ax, face_color="#395979"):
    """Triangulated Jacksboro elevation from sampled DEM points."""
    dem = load_jacksboro_dem(stride=6)
    lon = dem["lon"].ravel()
    lat = dem["lat"].ravel()
    elevation = dem["elevation_m"].ravel()

    ax.set_facecolor(face_color)
    ax.plot_trisurf(lon, lat, elevation, cmap="gist_earth", linewidth=0.15)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Elevation (m)")
    ax.set_title("Jacksboro elevation from sampled points")


def generate_jacksboro_wireframe(ax, face_color="#395979"):
    """Wireframe of the Jacksboro fault DEM."""
    dem = load_jacksboro_dem(stride=8)

    ax.set_facecolor(face_color)
    ax.plot_wireframe(
        dem["lon"], dem["lat"], dem["elevation_m"],
        color="cyan",
        linewidth=0.5,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Elevation (m)")
    ax.set_title("Jacksboro fault elevation wireframe")


def generate_lakes_temperature_contours(ax, face_color="#395979"):
    """3D contour lines of Great Lakes 2 m temperature."""
    field = load_great_lakes_snapshot()

    ax.set_facecolor(face_color)
    ax.contour3D(
        field["lon"], field["lat"], field["temp_c"],
        16, cmap="coolwarm",
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("2 m temperature (°C)")
    ax.set_title("Great Lakes 2 m temperature contours, 15 Jan 2025 12:00 UTC")


def generate_penguin_scatter(ax, face_color="#395979"):
    """3D scatter of Palmer penguin bill measurements and body mass."""
    penguins = load_penguins()
    colors = {"Adelie": "#4cc9f0", "Chinstrap": "#f72585", "Gentoo": "#b8f2e6"}

    ax.set_facecolor(face_color)
    handles = []
    for species, group in penguins.groupby("species"):
        ax.scatter(
            group["bill_length_mm"],
            group["bill_depth_mm"],
            group["body_mass_g"],
            c=colors.get(species, "white"),
            s=18,
            label=species,
        )
        handles.append(
            Line2D(
                [0], [0], marker="o", color="none",
                markerfacecolor=colors.get(species, "white"),
                markersize=6, label=species,
            )
        )
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    ax.set_xlabel("Bill length (mm)")
    ax.set_ylabel("Bill depth (mm)")
    ax.set_zlabel("Body mass (g)")
    ax.set_title("Palmer penguins bill measurements and body mass")


def generate_lakes_wind_quiver(ax, face_color="#395979"):
    """Great Lakes wind vectors at 10 m and 100 m."""
    field = load_great_lakes_snapshot()
    lon = field["lon"]
    lat = field["lat"]

    # Subsample so the arrow field stays readable.
    sl = (slice(None, None, 2), slice(None, None, 2))
    lon_s = lon[sl]
    lat_s = lat[sl]

    def unit_components(u, v, speed, length=2.2):
        safe = np.where(speed > 0.0, speed, 1.0)
        return length * u / safe, length * v / safe

    u10, v10 = unit_components(field["u10"][sl], field["v10"][sl], field["speed_10"][sl])
    u100, v100 = unit_components(
        field["u100"][sl], field["v100"][sl], field["speed_100"][sl]
    )
    zeros = np.zeros(lon_s.shape)

    ax.set_facecolor(face_color)
    ax.quiver(
        lon_s, lat_s, np.full(lon_s.shape, 10.0),
        u10, v10, zeros,
        length=1.0, normalize=False, color="#f4d35e",
        linewidth=1.1, arrow_length_ratio=0.35,
    )
    ax.quiver(
        lon_s, lat_s, np.full(lon_s.shape, 100.0),
        u100, v100, zeros,
        length=1.0, normalize=False, color="#4cc9f0",
        linewidth=1.1, arrow_length_ratio=0.35,
    )
    ax.legend(
        handles=[
            Line2D([0], [0], color="#f4d35e", lw=2, label="10 m"),
            Line2D([0], [0], color="#4cc9f0", lw=2, label="100 m"),
        ],
        loc="upper left",
        fontsize=8,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Height (m)")
    ax.set_title("Great Lakes wind vectors at 10 m and 100 m")


def generate_penguin_count_bars(ax, face_color="#395979"):
    """3D bars of Palmer penguin counts by species and island."""
    penguins = load_penguins()
    species = ["Adelie", "Chinstrap", "Gentoo"]
    islands = ["Torgersen", "Dream", "Biscoe"]
    counts = np.zeros((len(species), len(islands)))
    for i, name in enumerate(species):
        for j, island in enumerate(islands):
            counts[i, j] = np.sum(
                (penguins["species"] == name) & (penguins["island"] == island)
            )

    x, y = np.meshgrid(np.arange(len(islands)), np.arange(len(species)))
    x = x.ravel()
    y = y.ravel()
    dz = counts.ravel()

    ax.set_facecolor(face_color)
    ax.bar3d(
        x, y, np.zeros_like(dz), 0.6, 0.6, dz,
        shade=True,
        color=plt.cm.viridis(dz / max(dz.max(), 1)),
    )
    ax.set_xticks(np.arange(len(islands)) + 0.3)
    ax.set_xticklabels(islands)
    ax.set_yticks(np.arange(len(species)) + 0.3)
    ax.set_yticklabels(species)
    ax.set_zlabel("Count")
    ax.set_title("Palmer penguin counts by species and island")


def generate_aapl_path(ax, face_color="#395979"):
    """3D path of AAPL daily close and volume."""
    prices = load_aapl_2025()
    day = np.arange(len(prices))
    close = prices["close"].to_numpy(dtype=float)
    volume = prices["volume"].to_numpy(dtype=float) / 1e6

    ax.set_facecolor(face_color)
    ax.plot(day, close, volume, color="#f4d35e", linewidth=1.4)
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Close (USD)")
    ax.set_zlabel("Volume (million shares)")
    ax.set_title("AAPL daily close and volume, 2025")


def generate_chicago_weather_trajectory(ax, face_color="#395979"):
    """3D trajectory of Chicago hourly temperature, humidity, and pressure."""
    week = load_chicago_hourly_week().dropna()

    ax.set_facecolor(face_color)
    ax.plot(
        week["temp_c"],
        week["humidity_pct"],
        week["pressure_hpa"],
        color="#4cc9f0",
        linewidth=1.6,
    )
    ax.set_xlabel("2 m temperature (°C)")
    ax.set_ylabel("Relative humidity (%)")
    ax.set_zlabel("Surface pressure (hPa)")
    ax.set_title("Chicago hourly weather trajectory, one week in January 2025")


def generate_chicago_delay_embedding(ax, face_color="#395979"):
    """Delay embedding of Chicago daily high temperature."""
    daily = load_chicago_daily_2025().dropna(subset=["temp_max_c"])
    temp = daily["temp_max_c"].to_numpy(dtype=float)
    lag = 7

    ax.set_facecolor(face_color)
    ax.plot(
        temp[:-2 * lag],
        temp[lag:-lag],
        temp[2 * lag:],
        color="#90ee90",
        linewidth=0.8,
    )
    ax.set_xlabel("T(t) (°C)")
    ax.set_ylabel("T(t-7 days) (°C)")
    ax.set_zlabel("T(t-14 days) (°C)")
    ax.set_title("Delay embedding of Chicago daily high temperature, 2025")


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
        (generate_lakes_temperature_surface, "3d"),
    ])

    create_figure([
        (generate_earth_temperature_globe, "3d"),
        (generate_penguin_mass_surface, "3d"),
    ])

    create_figure([
        (generate_chicago_temperature_surface, "3d"),
        (generate_jacksboro_trisurface, "3d"),
    ])

    create_figure([
        (generate_jacksboro_wireframe, "3d"),
        (generate_lakes_temperature_contours, "3d"),
    ])

    create_figure([
        (generate_penguin_scatter, "3d"),
        (generate_lakes_wind_quiver, "3d"),
    ])

    create_figure([
        (generate_penguin_count_bars, "3d"),
        (generate_aapl_path, "3d"),
    ])

    #create_figure(
    #    [(generate_chicago_weather_trajectory, "3d")], figsize=(5, 5)
    #)
    #create_figure(
    #    [(generate_chicago_delay_embedding, "3d")], figsize=(5, 5)
    #)

    plt.show()


if __name__ == "__main__":
    main()
