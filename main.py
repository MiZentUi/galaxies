#!/usr/bin/env python3
from __future__ import annotations

import logging
import os
from math import pi
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
    from scipy.spatial import distance
except Exception as e:
    raise ImportError("scipy is required. Install: pip install scipy") from e

try:
    import plotly.graph_objects as go
    HAVE_PLOTLY = True
except Exception:
    HAVE_PLOTLY = False

try:
    from sklearn.cluster import DBSCAN
    HAVE_SKLEARN = True
except Exception:
    HAVE_SKLEARN = False

import matplotlib.pyplot as plt


logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("galaxy_pp")

# default parameters
BOX_SIZE = 100.0
N_POISSON = 10000
NUM_PARENTS = 100
MEAN_OFFSPRING = NUM_PARENTS
SIGMA = 3.0
SEED = 42
DIST_SCALE = 10**6 * 5
RADIUS_SCALE = 10**2 * 5

GALAXY_TYPES = [
    "E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7",
    "S0",
    "Sa", "Sb", "Sc", "Sd",
    "SBa", "SBb", "SBc", "SBd",
    "Irr",
]


def wrap_periodic(delta: np.ndarray, box_size: float) -> np.ndarray:
    """Periodic wrapping of coordinate differences."""
    delta = np.abs(delta)
    return np.minimum(delta, box_size - delta)


def pairwise_periodic_distances(points: np.ndarray, box_size: float) -> np.ndarray:
    """Full NxN matrix of pairwise distances with periodic boundaries."""
    N = points.shape[0]
    if N == 0:
        return np.empty((0, 0))
    diffs = points[:, None, :] - points[None, :, :]
    diffs = wrap_periodic(diffs, box_size)
    d2 = np.sum(diffs**2, axis=2)
    np.fill_diagonal(d2, np.inf)
    return np.sqrt(d2)


def ripley_K_3D(points: np.ndarray, r_vals: Iterable[float], box_size: float) -> np.ndarray:
    """3D Ripley's K estimator with periodic boundaries."""
    N = points.shape[0]
    if N < 2:
        return np.zeros_like(np.asarray(list(r_vals), dtype=float))
    V = box_size**3
    d = pairwise_periodic_distances(points, box_size)
    K = []
    for r in r_vals:
        count_ordered = np.sum(d <= r)
        K_r = V / (N * (N - 1)) * count_ordered
        K.append(K_r)
    return np.array(K)



def generate_poisson(N: int, box_size: float, seed: Optional[int] = None) -> np.ndarray:
    """Uniform 3D Poisson process."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, box_size, size=(N, 3))
    return pts


def generate_neyman_scott(
    num_parents: int, mean_offspring: float, sigma: float, box_size: float, seed: Optional[int] = None
) -> np.ndarray:
    """Neyman–Scott process: uniform parents + Gaussian offspring."""
    rng = np.random.default_rng(seed)
    parents = rng.uniform(0, box_size, size=(num_parents, 3))
    offspring_list: List[np.ndarray] = []
    for p in parents:
        k = rng.poisson(mean_offspring)
        if k <= 0:
            continue
        offs = rng.normal(loc=0.0, scale=sigma, size=(k, 3)) + p
        offs = np.mod(offs, box_size)
        offspring_list.append(offs)
    if not offspring_list:
        return np.empty((0, 3))
    return np.vstack(offspring_list)



def plot_3d_plotly(points: np.ndarray, labels: Optional[np.ndarray] = None, title: str = "3D point cloud", out_html: Optional[Path] = None) -> None:
    """3D scatter plot via Plotly."""
    if not HAVE_PLOTLY:
        log.info("Plotly not available.")
        return
    fig = go.Figure()
    if labels is None:
        fig.add_trace(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2],
                                   mode='markers', marker=dict(size=3), name='points'))
    else:
        unique = np.unique(labels)
        for lab in unique:
            mask = labels == lab
            lab_name = f"cluster {lab}" if lab != -1 else "noise"
            fig.add_trace(go.Scatter3d(x=points[mask, 0], y=points[mask, 1], z=points[mask, 2],
                                       mode='markers', marker=dict(size=3), name=lab_name))
    fig.update_layout(title=title, scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
                      margin=dict(l=0, r=0, t=30, b=0))
    if out_html:
        fig.write_html(str(out_html))
    else:
        fig.show()


def plot_k_function(r_vals: np.ndarray, K_empirical: np.ndarray, title: str = "Ripley's K (3D)", out_html: Optional[Path] = None) -> None:
    """Plot empirical and theoretical K(r)."""
    K_theor = 4.0 / 3.0 * pi * r_vals**3
    if HAVE_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r_vals, y=K_empirical, mode='lines+markers', name='Empirical K(r)'))
        fig.add_trace(go.Scatter(x=r_vals, y=K_theor, mode='lines', name='CSR K_P(r)'))
        fig.update_layout(title=title, xaxis_title='r', yaxis_title='K(r)')
        if out_html:
            fig.write_html(str(out_html))
        else:
            fig.show()
    else:
        plt.figure()
        plt.plot(r_vals, K_empirical, marker='o', label='Empirical K(r)')
        plt.plot(r_vals, K_theor, label='CSR K_P(r)')
        plt.title(title)
        plt.xlabel('r')
        plt.ylabel('K(r)')
        plt.legend()
        if out_html:
            plt.savefig(str(out_html))
            plt.close()
        else:
            plt.show()


def save_hist(data: np.ndarray, title: str, out_png: Path) -> None:
    """Histogram helper."""
    plt.figure()
    plt.hist(data, bins=40)
    plt.title(title)
    plt.xlabel("distance")
    plt.ylabel("count")
    plt.savefig(str(out_png))
    plt.close()



def random_galaxy_name(rng: np.random.Generator) -> str:
    """Random catalog-style galaxy name."""
    prefix = rng.choice(["NGC", "IC", "MCG", "UGC", "PGC", "ESO", "ZWG"]) 
    num = rng.integers(1, 9999)
    return f"{prefix} {num}"


def xyz_to_radec_dist(x: float, y: float, z: float, scale: float = 1.0, center: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
    """Convert cube coordinates to RA, Dec, Distance."""
    x *= scale
    y *= scale
    z *= scale

    if center is not None:
        x -= float(center[0])
        y -= float(center[1])
        z -= float(center[2])
    dist = np.sqrt(x * x + y * y + z * z)
    ra = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
    dec = np.degrees(np.arcsin(z / dist)) if dist != 0 else 0.0
    return ra, dec, dist


def random_quaternions(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random unit quaternions (w,x,y,z)."""
    u1 = rng.random(n)
    u2 = rng.random(n)
    u3 = rng.random(n)
    q1 = np.sqrt(1 - u1) * np.sin(2 * np.pi * u2)
    q2 = np.sqrt(1 - u1) * np.cos(2 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2 * np.pi * u3)
    return np.stack([q4, q1, q2, q3], axis=1)


def export_space_engine_catalogue(
    points: np.ndarray,
    out_csv: Path,
    seed: int,
    box_size: float,
    galaxy_types: List[str],
    dist_scale: float,
    radius_scale: float,
) -> None:
    """Export galaxy catalog for Space Engine."""
    if points.shape[0] == 0:
        log.info("No points to export.")
        return

    rng = np.random.default_rng(seed)

    tree = cKDTree(points)
    neigh = tree.query_ball_point(points, r=2.0)
    local_counts = np.array([len(l) for l in neigh])

    if local_counts.max() == local_counts.min():
        abs_mags = np.full_like(local_counts, -19.0, dtype=float)
    else:
        scaled = (local_counts - local_counts.min()) / (local_counts.max() - local_counts.min())
        abs_mags = -22.0 + (1.0 - scaled) * 6.0

    radius = 5000.0 * radius_scale
    quats = random_quaternions(points.shape[0], rng)
    center = np.array([box_size / 2.0, box_size / 2.0, box_size / 2.0])

    rows = []
    used_names = set()
    for i, (x, y, z) in enumerate(points):
        ra, dec, dist = xyz_to_radec_dist(x, y, z, dist_scale, center=center)
        name = random_galaxy_name(rng)
        while name in used_names:
            name = random_galaxy_name(rng)
        used_names.add(name)

        rows.append([
            name,
            rng.choice(galaxy_types),
            float(ra),
            float(dec),
            float(dist),
            float(abs_mags[i]),
            float(radius),
            float(quats[i, 0]),
            float(quats[i, 1]),
            float(quats[i, 2]),
            float(quats[i, 3]),
        ])

    columns = [
        "Name", "Type", "RA", "Dec", "Dist", "AbsMagn",
        "Radius", "Quat.w", "Quat.x", "Quat.y", "Quat.z",
    ]

    df_final = pd.DataFrame(rows, columns=columns)
    df_final.to_csv(out_csv, index=False)
    log.info(f"Saved: {out_csv} ({df_final.shape[0]} objects)")


def export_poisson_sample(
    pois: np.ndarray,
    out_csv: Path,
    seed: int,
    box_size: float,
    galaxy_types: List[str],
    dist_scale: float,
    radius_scale: float,
    sample_size: int = 2000,
) -> None:
    """Export a Poisson sample to Space Engine format."""
    if pois.shape[0] == 0:
        log.info("No Poisson points to export.")
        return

    rng2 = np.random.default_rng(seed)
    n_sample = min(sample_size, pois.shape[0])
    idx = rng2.choice(pois.shape[0], size=n_sample, replace=False)

    rows = []
    quats_p = random_quaternions(n_sample, rng2)
    center = np.array([box_size / 2.0, box_size / 2.0, box_size / 2.0])
    for j, ii in enumerate(idx):
        x, y, z = pois[ii]
        ra, dec, dist = xyz_to_radec_dist(x, y, z, dist_scale, center=center)
        name = random_galaxy_name(rng2)
        abs_mag = -18.0
        rad = 4000.0 * radius_scale
        rows.append([
            name,
            rng2.choice(galaxy_types),
            float(ra), float(dec), float(dist), float(abs_mag), float(rad),
            float(quats_p[j, 0]), float(quats_p[j, 1]), float(quats_p[j, 2]), float(quats_p[j, 3]),
        ])

    columns = [
        "Name", "Type", "RA", "Dec", "Dist", "AbsMagn",
        "Radius", "Quat.w", "Quat.x", "Quat.y", "Quat.z",
    ]

    df_pois = pd.DataFrame(rows, columns=columns)
    df_pois.to_csv(out_csv, index=False)
    log.info(f"Saved: {out_csv} ({df_pois.shape[0]} objects)")


def main() -> None:
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    log.info("Generating data...")
    pois = generate_poisson(N_POISSON, BOX_SIZE, seed=SEED)
    ns = generate_neyman_scott(NUM_PARENTS, MEAN_OFFSPRING, SIGMA, BOX_SIZE, seed=SEED + 1)
    log.info(f"Poisson: {pois.shape[0]} points")
    log.info(f"Neyman-Scott: {ns.shape[0]} points")

    # Ripley K
    log.info("Computing Ripley's K...")
    r_vals = np.linspace(0.5, 20.0, 40)
    K_pois = ripley_K_3D(pois, r_vals, BOX_SIZE)
    K_ns = ripley_K_3D(ns, r_vals, BOX_SIZE)

    # Saving K plots
    log.info("Saving K-function plots...")
    if HAVE_PLOTLY:
        plot_k_function(r_vals, K_pois, title="Ripley's K — Poisson (CSR)", out_html=out_dir / "K_poisson.html")
        plot_k_function(r_vals, K_ns, title="Ripley's K — Neyman-Scott", out_html=out_dir / "K_ns.html")
    else:
        plot_k_function(r_vals, K_pois, title="Ripley's K — Poisson (CSR)", out_html=out_dir / "K_poisson.png")
        plot_k_function(r_vals, K_ns, title="Ripley's K — Neyman-Scott", out_html=out_dir / "K_ns.png")

    # Nearest-neighbor histograms
    log.info("Nearest-neighbor histograms...")
    d_pois = pairwise_periodic_distances(pois, BOX_SIZE)
    nnd_pois = np.min(d_pois, axis=1)
    save_hist(nnd_pois, "Nearest neighbor distances — Poisson", out_dir / "nnd_poisson.png")

    d_ns = pairwise_periodic_distances(ns, BOX_SIZE)
    nnd_ns = np.min(d_ns, axis=1)
    save_hist(nnd_ns, "Nearest neighbor distances — Neyman-Scott", out_dir / "nnd_ns.png")

    # DBSCAN
    if HAVE_SKLEARN and ns.shape[0] > 0:
        log.info("DBSCAN clustering...")
        db = DBSCAN(eps=2.5, min_samples=10)
        labels = db.fit_predict(ns)
        unique, counts = np.unique(labels, return_counts=True)
        log.info("Cluster labels (first 20):")
        for lab, cnt in zip(unique[:20], counts[:20]):
            log.info(f"  {lab}: {cnt}")
    else:
        if not HAVE_SKLEARN:
            log.info("sklearn not installed — DBSCAN skipped.")
        labels = np.full(ns.shape[0], -1, dtype=int)

    # 3D visualization
    if HAVE_PLOTLY and ns.shape[0] > 0:
        log.info("Generating 3D HTML plots...")
        plot_3d_plotly(ns, labels=labels, title="Neyman-Scott — DBSCAN", out_html=out_dir / "ns_points.html")
        plot_3d_plotly(pois, labels=None, title="Poisson", out_html=out_dir / "poisson_points.html")
    else:
        log.info("No Plotly — skipping 3D plots.")

    # Export Space Engine catalogs
    log.info("Exporting Space Engine catalogues...")
    export_space_engine_catalogue(ns, out_dir / "neyman_scott_space_engine_catalogue.csv",
                                  seed=SEED + 123, box_size=BOX_SIZE,
                                  galaxy_types=GALAXY_TYPES,
                                  dist_scale=DIST_SCALE, radius_scale=RADIUS_SCALE)

    export_poisson_sample(pois, out_dir / "poisson_space_engine_sample.csv",
                          seed=SEED + 999, box_size=BOX_SIZE,
                          galaxy_types=GALAXY_TYPES,
                          dist_scale=DIST_SCALE, radius_scale=RADIUS_SCALE,
                          sample_size=2000)

    log.info("Done. Files saved to 'output'.")


if __name__ == "__main__":
    main()
