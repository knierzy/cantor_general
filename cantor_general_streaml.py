import itertools
from html import escape
from io import BytesIO
from pathlib import Path
import os
import shutil

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
import streamlit as st
import math
from functools import partial
from importlib.metadata import version as package_version

# ------------------------------------------------------------
# Find Chromium / Chrome for Kaleido PNG export
# ------------------------------------------------------------
chromium_path = (
    shutil.which("chromium")
    or shutil.which("chromium-browser")
    or shutil.which("google-chrome")
    or shutil.which("google-chrome-stable")
)

if chromium_path:
    os.environ["BROWSER_PATH"] = chromium_path


st.set_page_config(layout="wide", page_title="Cantor Diagram")

st.title("Cantor Diagram – Four-Parameter Compositional Visualization")
st.caption("")



st.caption(
    "Define four compositional parameters, create subgroup fields from parameter ranges, "
    "and optionally add sample points manually or from Excel."
)
# Example workbooks bundled with the GitHub repository.
examples_dir = Path(__file__).resolve().parent / "examples"

with st.expander("Example datasets", expanded=True):
    st.write(
        "Download the example Excel files to explore the visualization and "
        "classification functionalities of the Cantor Diagram app."
    )
    example_files = [
        ("ranges_clay_mineral_subgroups_.xlsx",
         "Download example subgroup ranges (.xlsx)",
         "Clay mineral assemblages from 13 compositional subgroups."),
        ("example_datapoints_.xlsx",
         "Download example observations (.xlsx)",
         "Six individual clay mineral compositions for distance-based classification."),
    ]
    for filename, button_label, description in example_files:
        try:
            file_data = (examples_dir / filename).read_bytes()
        except OSError:
            st.warning(f"Example file currently unavailable: {filename}")
        else:
            st.download_button(
                label=button_label,
                data=file_data,
                file_name=filename,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"example_download_{filename}",
            )
        st.caption(description)
    st.info(
        "Upload the downloaded files in the corresponding data input sections below. "
        "For this example, define A = Smectite, B = Illite, "
        "C = Kaolinite and D = Chlorite."
    )

# Bounded, session-local cache. Exact input keys are used rather than sampled
# DataFrame hashes, so scientific results are never reused for changed data.
def memo_current(name, key, compute):
    state_key = "_cantor_performance_" + name
    current = st.session_state.get(state_key)
    if current is None or current[0] != key:
        current = (key, compute())
        st.session_state[state_key] = current
    return current[1]


def read_excel_cached(uploaded_file, slot):
    data = uploaded_file.getvalue()
    # Return a copy: callers clean, rename or normalize the imported data.
    return memo_current("excel_" + slot, data,
                        lambda: pd.read_excel(BytesIO(data))).copy(deep=True)


# ============================================================
# Core Cantor-grid geometry
# ============================================================

RECTANGLES = [
    (0, 100, "AB99"), (100, 99, "AB98"), (199, 98, "AB97"), (297, 97, "AB96"), (394, 96, "AB95"),
    (490, 95, "AB94"), (585, 94, "AB93"), (679, 93, "AB92"), (772, 92, "AB91"), (864, 91, "AB90"),
    (955, 90, "AB89"), (1045, 89, "AB88"), (1134, 88, "AB87"), (1222, 87, "AB86"), (1309, 86, "AB85"),
    (1395, 85, "AB84"), (1480, 84, "AB83"), (1564, 83, "AB82"), (1647, 82, "AB81"), (1729, 81, "AB80"),
    (1810, 80, "AB79"), (1890, 79, "AB78"), (1969, 78, "AB77"), (2047, 77, "AB76"), (2124, 76, "AB75"),
    (2200, 75, "AB74"), (2275, 74, "AB73"), (2349, 73, "AB72"), (2422, 72, "AB71"), (2494, 71, "AB70"),
    (2565, 70, "AB69"), (2635, 69, "AB68"), (2704, 68, "AB67"), (2772, 67, "AB66"), (2839, 66, "AB65"),
    (2905, 65, "AB64"), (2970, 64, "AB63"), (3034, 63, "AB62"), (3097, 62, "AB61"), (3159, 61, "AB60"),
    (3220, 60, "AB59"), (3280, 59, "AB58"), (3339, 58, "AB57"), (3397, 57, "AB56"), (3454, 56, "AB55"),
    (3510, 55, "AB54"), (3565, 54, "AB53"), (3619, 53, "AB52"), (3672, 52, "AB51"), (3724, 51, "AB50"),
    (3775, 50, "AB49"), (3825, 49, "AB48"), (3874, 48, "AB47"), (3922, 47, "AB46"), (3969, 46, "AB45"),
    (4015, 45, "AB44"), (4060, 44, "AB43"), (4104, 43, "AB42"), (4147, 42, "AB41"), (4189, 41, "AB40"),
    (4230, 40, "AB39"), (4270, 39, "AB38"), (4309, 38, "AB37"), (4347, 37, "AB36"), (4384, 36, "AB35"),
    (4420, 35, "AB34"), (4455, 34, "AB33"), (4489, 33, "AB32"), (4522, 32, "AB31"), (4554, 31, "AB30"),
    (4585, 30, "AB29"), (4615, 29, "AB28"), (4644, 28, "AB27"), (4672, 27, "AB26"), (4699, 26, "AB25"),
    (4725, 25, "AB24"), (4750, 24, "AB23"), (4774, 23, "AB22"), (4797, 22, "AB21"), (4819, 21, "AB20"),
    (4840, 20, "AB19"), (4860, 19, "AB18"), (4879, 18, "AB17"), (4897, 17, "AB16"), (4914, 16, "AB15"),
    (4930, 15, "AB14"), (4945, 14, "AB13"), (4959, 13, "AB12"), (4972, 12, "AB11"), (4984, 11, "AB10"),
    (4995, 10, "AB9"), (5005, 9, "AB8"), (5014, 8, "AB7"), (5022, 7, "AB6"), (5029, 6, "AB5"),
    (5035, 5, "AB4"), (5040, 4, "AB3"), (5044, 3, "AB2"), (5047, 2, "AB1")
]

X_LABELS = {
    50: "AB99", 440: "AB95", 915: "AB90", 1350: "AB85",
    1760: "AB80", 2158: "AB75", 2540: "AB70",
    2870: "AB65", 3195: "AB60", 3480: "AB55",
    3755: "AB50", 3995: "AB45", 4209: "AB40",
    4405: "AB35", 4570: "AB30", 4830: "AB20",
}

SUBGROUP_COLORS = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
]


def normalize_to_100_lrm(values):
    arr = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0) or arr.sum() <= 0:
        raise ValueError("All parameter values must be finite, non-negative, and have a positive sum.")

    scaled = arr / arr.sum() * 100.0
    ints = np.floor(scaled).astype(int)
    rem = scaled - ints
    missing = int(100 - ints.sum())

    if missing > 0:
        for idx in np.argsort(-rem)[:missing]:
            ints[idx] += 1
    elif missing < 0:
        for idx in np.argsort(rem)[:abs(missing)]:
            if ints[idx] > 0:
                ints[idx] -= 1

    return ints


def calculate_raw_position(a, b, c, d):
    """
    Original (pre-rotation) Cantor coordinates.
    x = C
    y = row start determined by A+B, plus B.
    """
    if int(a + b + c + d) != 100:
        return None, None

    ab = int(a + b)
    ab_index = 99 - ab

    if ab_index < 0 or ab_index >= len(RECTANGLES):
        return None, None

    row_start, _, _ = RECTANGLES[ab_index]
    return float(c), float(row_start + b + 0.5)


def calculate_final_position(a, b, c, d):
    # The original garnet script rotates all traces at the end.
    raw_x, raw_y = calculate_raw_position(a, b, c, d)
    if raw_x is None:
        return None, None
    return raw_y, raw_x


def build_gray_cantor_grid_traces(grid_opacity=1.0):
    """
    Reproduces the gray triangular Cantor-grid domain from the original garnet app.
    Coordinates are added directly in final (rotated) orientation.
    """
    traces = []
    for i, (row_start, height, label) in enumerate(RECTANGLES):
        width = i + 1
        gradient_steps = 5 if i >= 90 else 10

        gray_start = 200
        gray_end = 230

        for step in range(gradient_steps):
            gray = int(gray_start + (gray_end - gray_start) * (step / max(gradient_steps - 1, 1)))
            alpha = (0.8 - (0.6 * (step / max(gradient_steps - 1, 1)))) * grid_opacity
            fill = f"rgba({gray},{gray},{gray},{alpha})"

            raw_y0 = row_start + (step / gradient_steps) * height
            raw_y1 = row_start + ((step + 1) / gradient_steps) * height

            # raw rectangle was x=[0,width], y=[raw_y0,raw_y1]
            # after original rotation: x<-raw_y, y<-raw_x
            traces.append(
                go.Scatter(
                    x=[raw_y0, raw_y1, raw_y1, raw_y0, raw_y0],
                    y=[0, 0, width, width, 0],
                    fill="toself",
                    mode="none",
                    fillcolor=fill,
                    hoverinfo="skip",
                    showlegend=False
                )
            )

        # Internal grid lines (the original vertical lines become horizontal after rotation)
        for raw_x in range(1, width):
            traces.append(
                go.Scatter(
                    x=[row_start, row_start + height],
                    y=[raw_x, raw_x],
                    mode="lines",
                    line=dict(color=f"rgba(100,100,100,{0.65 * grid_opacity:.3f})", width=0.8),
                    hoverinfo="skip",
                    showlegend=False
                )
            )
    return traces


def add_gray_cantor_grid(fig, grid_opacity=1.0):
    # Preserve every original trace, its order, styling and coordinates.
    # Reuse the prebuilt grid only when its opacity is unchanged.
    traces = memo_current("gray_grid", grid_opacity,
                          lambda: build_gray_cantor_grid_traces(grid_opacity))
    fig.add_traces(traces)


def build_subgroup_points(ranges):
    """
    Constrained Cartesian product:
    all integer A/B/C/D combinations inside the four ranges with A+B+C+D = 100.
    """
    (amin, amax), (bmin, bmax), (cmin, cmax), (dmin, dmax) = ranges
    rows = []

    # Faster than a full 4-D product: D follows from the closure constraint.
    for a in range(amin, amax + 1):
        for b in range(bmin, bmax + 1):
            ab = a + b
            if ab < 1 or ab > 99:
                continue
            for c in range(cmin, cmax + 1):
                d = 100 - a - b - c
                if d < dmin or d > dmax:
                    continue

                x, y = calculate_final_position(a, b, c, d)
                if x is not None:
                    rows.append((a, b, c, d, ab, x, y))

    return pd.DataFrame(rows, columns=["A", "B", "C", "D", "AB", "x", "y"])


def convex_hull_2d(points):
    """
    Monotonic-chain convex hull; avoids an additional scipy dependency.
    Returns hull vertices in order.
    """
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0]-o[0]) * (b[1]-o[1]) - (a[1]-o[1]) * (b[0]-o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def rgba_with_alpha(color, alpha):
    """
    Return an rgba(...) string with the requested alpha.

    Supports both:
    - rgba(r,g,b,a)
    - rgb(r,g,b)
    - hexadecimal colors such as #4E79A7
    """
    color = str(color).strip()

    if color.startswith("#"):
        hex_color = color.lstrip("#")
        if len(hex_color) == 3:
            hex_color = "".join(ch * 2 for ch in hex_color)
        if len(hex_color) != 6:
            raise ValueError(f"Unsupported hex color: {color}")

        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    if color.startswith("rgba("):
        parts = color.replace("rgba(", "").replace(")", "").split(",")
        return f"rgba({parts[0].strip()},{parts[1].strip()},{parts[2].strip()},{alpha})"

    if color.startswith("rgb("):
        parts = color.replace("rgb(", "").replace(")", "").split(",")
        return f"rgba({parts[0].strip()},{parts[1].strip()},{parts[2].strip()},{alpha})"

    raise ValueError(f"Unsupported color format: {color}")


def add_subgroup_fields(fig, subgroup_results, hull_width=1.0, subfield_width=1.0, color_map=None, fill_opacity=0.28):
    """
    Draw subgroup fields as translucent colored rectangles with matching colored outlines.

    For every AB slice, the valid constrained Cartesian-product compositions
    define a rectangular subfield in the final Cantor-grid coordinates.
    No colored subgroup points are plotted.
    """
    for idx, sg in enumerate(subgroup_results):
        pts = sg["points"]
        if pts.empty:
            continue

        color = (color_map or {}).get(sg["name"], SUBGROUP_COLORS[idx % len(SUBGROUP_COLORS)])

        # Subgroup rectangles use the exact color assigned by the active
        # color scale. The fill is translucent so the Cantor grid remains
        # visible; the rectangle boundary uses the SAME color with higher
        # opacity, making it appear slightly more intense without adding
        # any black/dark contour.
        fill = rgba_with_alpha(color, fill_opacity)
        # Preserve visible boundaries while softening them with the fill.
        boundary_opacity = 0.35 + (fill_opacity - 0.05) / 0.90 * 0.60
        subfield_line_color = rgba_with_alpha(color, boundary_opacity)

        # The outer convex hull is a solid black line.
        hull_line_color = "black"

        first_trace = True

        for ab, group in pts.groupby("AB"):
            x_min = float(group["x"].min()) - 0.45
            x_max = float(group["x"].max()) + 0.45
            y_min = float(group["y"].min()) - 0.45
            y_max = float(group["y"].max()) + 0.45

            # Clip subgroup rectangle to the valid Cantor-grid slice
            row = int(99 - ab)
            row_start, height, _ = RECTANGLES[row]

            valid_x_min = float(row_start)
            valid_x_max = float(row_start + height)
            valid_y_min = 0.0
            valid_y_max = float(100 - ab)

            x_min = max(x_min, valid_x_min)
            x_max = min(x_max, valid_x_max)
            y_min = max(y_min, valid_y_min)
            y_max = min(y_max, valid_y_max)

            # Colored rectangular subfield, matching the garnet-style display.
            fig.add_trace(
                go.Scatter(
                    x=[x_min, x_min, x_max, x_max, x_min],
                    y=[y_min, y_max, y_max, y_min, y_min],
                    mode="lines",
                    line=dict(color=subfield_line_color, width=subfield_width),
                    fill="toself",
                    fillcolor=fill,
                    name=sg["name"],
                    legendgroup=sg["name"],
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{sg['name']}</b><br>"
                        f"AB = {int(ab)}<br>"
                        f"A: {int(group['A'].min())}–{int(group['A'].max())}%<br>"
                        f"B: {int(group['B'].min())}–{int(group['B'].max())}%<br>"
                        f"C: {int(group['C'].min())}–{int(group['C'].max())}%<br>"
                        f"D: {int(group['D'].min())}–{int(group['D'].max())}%"
                        "<extra></extra>"
                    )
                )
            )
            first_trace = False

        # Thin outer boundary around the complete subgroup:
        # convex hull of all generated/scattered subfield positions.
        hull = convex_hull_2d(pts[["x", "y"]].to_numpy())
        if len(hull) >= 3:
            hull_x = [p[0] for p in hull] + [hull[0][0]]
            hull_y = [p[1] for p in hull] + [hull[0][1]]
            fig.add_trace(
                go.Scatter(
                    x=hull_x,
                    y=hull_y,
                    mode="lines",
                    line=dict(color=hull_line_color, width=hull_width),
                    fill=None,
                    hoverinfo="skip",
                    legendgroup=sg["name"],
                    showlegend=False
                )
            )
        elif len(hull) == 2:
            fig.add_trace(
                go.Scatter(
                    x=[hull[0][0], hull[1][0]],
                    y=[hull[0][1], hull[1][1]],
                    mode="lines",
                    line=dict(color=hull_line_color, width=hull_width),
                    hoverinfo="skip",
                    legendgroup=sg["name"],
                    showlegend=False
                )
            )


def subgroup_rectangles_by_ab(sg):
    """
    Return the visible rectangular subgroup field for each AB slice.

    The geometry is calculated exactly like in add_subgroup_fields(), including
    the +/- 0.45 padding and clipping to the valid Cantor-grid slice.
    """
    pts = sg["points"]
    rectangles = {}

    if pts.empty:
        return rectangles

    for ab, group in pts.groupby("AB"):
        x_min = float(group["x"].min()) - 0.45
        x_max = float(group["x"].max()) + 0.45
        y_min = float(group["y"].min()) - 0.45
        y_max = float(group["y"].max()) + 0.45

        row = int(99 - ab)
        row_start, height, _ = RECTANGLES[row]

        valid_x_min = float(row_start)
        valid_x_max = float(row_start + height)
        valid_y_min = 0.0
        valid_y_max = float(100 - ab)

        x_min = max(x_min, valid_x_min)
        x_max = min(x_max, valid_x_max)
        y_min = max(y_min, valid_y_min)
        y_max = min(y_max, valid_y_max)

        if x_max > x_min and y_max > y_min:
            rectangles[int(ab)] = (x_min, x_max, y_min, y_max)

    return rectangles


def subgroup_composition_sets(subgroups):
    return {sg["name"]: set(sg["points"][["A", "B", "C", "D"]].itertuples(index=False, name=None))
            for sg in subgroups if not sg["points"].empty}


def calculate_subgroup_field_overlaps(subgroup_results):
    """All nonempty intersections of two or more generated composition sets."""
    sets = subgroup_composition_sets(subgroup_results)
    overlaps = []
    names = list(sets)

    def extend(prefix, shared, start):
        for i in range(start, len(names)):
            name = names[i]
            common = sets[name] if shared is None else shared & sets[name]
            if not common:
                continue  # No superset of an empty intersection can overlap.
            members = prefix + [name]
            order = len(members)
            if order >= 2:
                percentages = {n: 100.0 * len(common) / len(sets[n]) for n in members}
                overlaps.append({"Names": members, "Order": order,
                                 "Shared_count": len(common), "Percentages": percentages,
                                 "Max_percent": max(percentages.values())})
            extend(members, common, i + 1)

    extend([], None, 0)
    return sorted(overlaps, key=lambda row: (row["Order"], row["Max_percent"]), reverse=True)


def add_overlap_hatching(
    fig,
    subgroup_results,
    hatch_spacing=0.65,      # kept for compatibility
    hatch_alpha=0.70,        # kept for compatibility
    hatch_width=1.60,        # kept for compatibility
    outline_alpha=1.0,
    outline_width=2.0,
    fill_alpha=1.0,
    outline_color="#A000FF"
):
    """
    Highlight ONLY the true geometric intersections of the individual
    subgroup rectangles.

    Each AB slice is treated separately.
    Overlap areas are indicated by an alternating colored/white outline.
    No additional fill and no X markers are drawn.
    """

    valid = [
        sg for sg in subgroup_results
        if not sg["points"].empty
    ]

    rect_maps = {
        sg["name"]: subgroup_rectangles_by_ab(sg)
        for sg in valid
    }

    # --------------------------------------------------------
    # Pairwise subgroup comparison
    # --------------------------------------------------------
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):

            name_a = valid[i]["name"]
            name_b = valid[j]["name"]

            rects_a = rect_maps[name_a]
            rects_b = rect_maps[name_b]

            # Only AB slices that exist in BOTH groups.
            common_abs = sorted(
                set(rects_a.keys()).intersection(rects_b.keys())
            )

            for ab in common_abs:

                ax0, ax1, ay0, ay1 = rects_a[ab]
                bx0, bx1, by0, by1 = rects_b[ab]

                # TRUE rectangle intersection.
                x0 = max(ax0, bx0)
                x1 = min(ax1, bx1)
                y0 = max(ay0, by0)
                y1 = min(ay1, by1)

                if x1 <= x0 or y1 <= y0:
                    continue

                # ------------------------------------------------
                # Overlap: alternating colored/white outline
                # ------------------------------------------------
                segment_length = 0.5
                colors = [outline_color, "white"]

                # Vertical sides
                for x_side in [x0, x1]:
                    y = y0
                    segment_index = 0

                    while y < y1:
                        y_end = min(y + segment_length, y1)

                        fig.add_trace(
                            go.Scatter(
                                x=[x_side, x_side],
                                y=[y, y_end],
                                mode="lines",
                                line=dict(
                                    color=colors[segment_index % 2],
                                    width=outline_width
                                ),
                                hoverinfo="skip",
                                showlegend=False
                            )
                        )

                        y = y_end
                        segment_index += 1

                # Horizontal top and bottom boundaries
                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y0, y0],
                        mode="lines",
                        line=dict(
                            color=outline_color,
                            width=outline_width
                        ),
                        hoverinfo="skip",
                        showlegend=False
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y1, y1],
                        mode="lines",
                        line=dict(
                            color=outline_color,
                            width=outline_width
                        ),
                        hoverinfo="skip",
                        showlegend=False
                    )
                )

def dynamic_axis_font_size(text, base_size, min_size):
    """
    Scale an axis-title font according to the visible title length.
    The title always remains on a single line; only the font size changes.
    """
    n = len(str(text))

    if n <= 30:
        return base_size
    elif n <= 45:
        return max(min_size, int(base_size * 0.88))
    elif n <= 60:
        return max(min_size, int(base_size * 0.75))
    elif n <= 80:
        return max(min_size, int(base_size * 0.62))
    elif n <= 100:
        return max(min_size, int(base_size * 0.52))
    else:
        return min_size


def build_dynamic_axis_titles(labels):
    """
    Build x/y titles from the current parameter names.

    Both titles remain on a single line. Long parameter names are handled
    automatically by reducing the corresponding axis-title font size.
    """
    x_title = f"{labels[0]}+{labels[1]} /// {labels[2]}+{labels[3]} (%)"
    y_title = (
        f"{labels[2]} (%) /// {labels[3]} (%) = "
        f"grid height − {labels[2]} (%)"
    )

    x_size = dynamic_axis_font_size(
        x_title,
        base_size=34,
        min_size=17
    )
    y_size = dynamic_axis_font_size(
        y_title,
        base_size=34,
        min_size=17
    )

    return x_title, y_title, x_size, y_size


def subgroup_statistics_from_generated(subgroup_results):
    """
    Calculate mean compositions and standard deviations for each subgroup
    from all valid integer compositions generated from its parameter ranges.

    These statistics define the diagonal-covariance Mahalanobis approximation.
    """
    means = {}
    sigmas = {}

    for sg in subgroup_results:
        pts = sg["points"]

        if pts.empty:
            continue

        comp = pts[["A", "B", "C", "D"]].astype(float)

        means[sg["name"]] = comp.mean(axis=0).to_numpy()

        # ddof=1 when possible; replace undefined/zero values below.
        if len(comp) > 1:
            sigma = comp.std(axis=0, ddof=1).to_numpy()
        else:
            sigma = np.zeros(4, dtype=float)

        # Same practical safeguard as in the garnet application:
        # avoid singular/infinite weighting for extremely narrow ranges.
        sigma = np.where(np.isfinite(sigma), sigma, 0.0)
        sigma = np.clip(sigma, 0.5, None)

        sigmas[sg["name"]] = sigma

    return means, sigmas


def log_euclidean_distance(mu_i, mu_j):
    """
    Log-Euclidean distance between two four-component subgroup centroids.

    Each component is transformed with ln(x + 1), so zeros are allowed:
        d = sqrt(sum((ln(mu_i + 1) - ln(mu_j + 1))^2))
    """
    x = np.asarray(mu_i, dtype=float)
    y = np.asarray(mu_j, dtype=float)

    return float(
        np.sqrt(
            np.sum(
                (np.log1p(x) - np.log1p(y)) ** 2
            )
        )
    )


def multiplicative_zero_replacement(comp, delta=0.5):
    """
    Replace zero components in a closed percentage composition multiplicatively.

    Each zero receives delta percentage points. The original positive components
    are reduced proportionally so that the total remains 100% and the ratios
    among the originally positive components remain unchanged.
    """
    comp = np.asarray(comp, dtype=float)

    if np.any(~np.isfinite(comp)) or np.any(comp < 0) or comp.sum() <= 0:
        return None

    comp = comp / comp.sum() * 100.0
    zero_mask = comp <= 0
    n_zero = int(zero_mask.sum())

    if n_zero == 0:
        return comp

    delta = float(delta)
    if not np.isfinite(delta) or delta <= 0:
        return None

    replacement_total = n_zero * delta
    if replacement_total >= 100.0:
        return None

    positive_mask = ~zero_mask
    positive_total = float(comp[positive_mask].sum())
    if positive_total <= 0:
        return None

    result = comp.copy()
    result[zero_mask] = delta

    scale = (100.0 - replacement_total) / positive_total
    result[positive_mask] = comp[positive_mask] * scale

    return result


def aitchison_distance(mu_i, mu_j, zero_replacement=0.5):
    """
    Aitchison distance between two four-component subgroup centroids.

    Zeros are handled by multiplicative zero replacement before the centered
    log-ratio (CLR) transformation. The replacement value is expressed in
    percentage points and defaults to 0.5%.
    """
    x = multiplicative_zero_replacement(mu_i, delta=zero_replacement)
    y = multiplicative_zero_replacement(mu_j, delta=zero_replacement)

    if x is None or y is None:
        return np.nan

    def clr(comp):
        logs = np.log(comp)
        return logs - logs.mean()

    clr_x = clr(x)
    clr_y = clr(y)
    return float(np.linalg.norm(clr_x - clr_y))


def diagonal_mahalanobis_distance(x, mu, sigma):
    """
    Mahalanobis distance using a diagonal covariance approximation.
    Each component deviation is scaled by the subgroup-specific standard deviation.
    """
    x = np.asarray(x, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    sigma = np.clip(sigma, 0.5, None)
    return float(np.sqrt(np.sum(((x - mu) / sigma) ** 2)))


def pooled_diagonal_mahalanobis_distance(mu_i, mu_j, sigma_i, sigma_j):
    """
    Symmetric subgroup-to-subgroup Mahalanobis distance using a pooled
    diagonal variance: var_pool = (sigma_i^2 + sigma_j^2) / 2.
    """
    mu_i = np.asarray(mu_i, dtype=float)
    mu_j = np.asarray(mu_j, dtype=float)
    sigma_i = np.asarray(sigma_i, dtype=float)
    sigma_j = np.asarray(sigma_j, dtype=float)
    pooled_sigma = np.sqrt((sigma_i ** 2 + sigma_j ** 2) / 2.0)
    pooled_sigma = np.clip(pooled_sigma, 0.5, None)
    return float(np.sqrt(np.sum(((mu_i - mu_j) / pooled_sigma) ** 2)))


# Adaptive distance color scale: 64% of color variation is concentrated
# in the densest interval spanning 10% of the observed distance range.
FOCUS_WINDOW_FRACTION = 0.10
FOCUS_COLOR_FRACTION = 0.64


def adaptive_distance_colorscale(base_scale, distances):
    """Return a Plotly colorscale with enhanced contrast in a dense interval.

    The reference distance (zero) is excluded when finding the dense subgroup
    cluster, but remains part of the displayed colorbar domain.
    """
    vals = np.asarray(list(distances), dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3 or float(np.max(vals)) <= 0:
        return base_scale

    maximum = float(np.max(vals))
    positive = np.sort(vals[vals > 0])
    if len(positive) < 2:
        return base_scale

    width = maximum * FOCUS_WINDOW_FRACTION
    # Find the width-10% window containing the most non-reference distances.
    best_count, best_lo = -1, float(positive[0])
    for lo in positive:
        count = int(np.searchsorted(positive, lo + width, side="right")
                    - np.searchsorted(positive, lo, side="left"))
        if count > best_count:
            best_count, best_lo = count, float(lo)

    left = min(best_lo, maximum - width)
    right = left + width
    a, b = left / maximum, right / maximum
    if a <= 1e-9 or b >= 1 - 1e-9:
        # One-sided interval: distribute the remaining color variation
        # over the only available outside segment.
        if a <= 1e-9:
            knots = [(0.0, 0.0), (b, FOCUS_COLOR_FRACTION), (1.0, 1.0)]
        else:
            knots = [(0.0, 0.0), (a, 1.0 - FOCUS_COLOR_FRACTION), (1.0, 1.0)]
    else:
        # Share the remaining 36% proportionally to the two outside lengths.
        remaining = 1.0 - FOCUS_COLOR_FRACTION
        left_share = remaining * a / (a + 1.0 - b)
        knots = [(0.0, 0.0), (a, left_share),
                 (b, left_share + FOCUS_COLOR_FRACTION), (1.0, 1.0)]

    # Plotly interpolates color stops; densely sample the transformed base
    # palette to preserve its appearance, including non-linear gradients.
    xs = np.unique(np.r_[np.linspace(0, 1, 257),
                         [k[0] for k in knots]])
    xp, fp = zip(*knots)
    transformed = np.interp(xs, xp, fp)
    colors = sample_colorscale(base_scale, transformed.tolist())
    return [[float(x), color] for x, color in zip(xs, colors)]


def subgroup_reference_distance_colors(
    subgroup_results,
    colorscale,
    reference_name=None,
    distance_metric="Aitchison",
    aitchison_zero_replacement=0.5
):
    """
    For plots without sample points:
    1) calculate the mean A/B/C/D composition of every subgroup,
    2) calculate all pairwise distances using the selected metric,
    3) use either a user-selected reference subgroup or, by default,
       automatically choose the subgroup with the largest mean distance
       to all other subgroups,
    4) color every subgroup continuously by its distance from that reference.

    Supported metrics:
    - Mahalanobis (symmetric pooled diagonal covariance approximation)
    - Aitchison (CLR geometry with zero replacement)
    - Log-Euclidean (ln(x + 1))
    """
    means, sigmas = subgroup_statistics_from_generated(subgroup_results)
    names = [sg["name"] for sg in subgroup_results if sg["name"] in means]

    if not names:
        return None, {}, {}, means, sigmas

    if len(names) == 1:
        ref_name = names[0]
        distances = {ref_name: 0.0}
        color_map = {ref_name: sample_colorscale(colorscale, [0.0])[0]}
        return ref_name, distances, color_map, means, sigmas

    pairwise = {name: {} for name in names}

    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            if i == j:
                pairwise[name_i][name_j] = 0.0
            elif name_j not in pairwise[name_i]:
                if distance_metric == "Mahalanobis":
                    d = pooled_diagonal_mahalanobis_distance(
                        means[name_i], means[name_j],
                        sigmas[name_i], sigmas[name_j]
                    )
                elif distance_metric == "Aitchison":
                    d = aitchison_distance(
                        means[name_i],
                        means[name_j],
                        zero_replacement=aitchison_zero_replacement
                    )
                else:
                    d = log_euclidean_distance(
                        means[name_i],
                        means[name_j]
                    )
                pairwise[name_i][name_j] = d
                pairwise[name_j][name_i] = d

    mean_distance = {
        name: float(
            np.mean(
                [d for other, d in pairwise[name].items() if other != name]
            )
        )
        for name in names
    }

    # Default: most compositionally distinct subgroup.
    automatic_ref_name = max(mean_distance, key=mean_distance.get)

    # User selection overrides the automatic reference when valid.
    if reference_name in names:
        ref_name = reference_name
    else:
        ref_name = automatic_ref_name

    distances = {
        name: float(pairwise[ref_name][name])
        for name in names
    }

    max_distance = max(distances.values()) if distances else 0.0

    if max_distance > 0:
        normalized = {
            name: d / max_distance
            for name, d in distances.items()
        }
    else:
        normalized = {name: 0.0 for name in names}

    color_map = {
        name: sample_colorscale(
            colorscale,
            [normalized[name]]
        )[0]
        for name in names
    }

    return ref_name, distances, color_map, means, sigmas


def classify_diagonal_mahalanobis(df_input, subgroup_results):
    """
    Assign every uploaded composition to the closest subgroup using
    Mahalanobis distance with a diagonal covariance approximation:

        d = sqrt(sum(((x_i - mu_i) / sigma_i)^2))

    Means and sigmas are calculated from each subgroup's constrained
    Cartesian product (A+B+C+D=100).
    """
    means, sigmas = subgroup_statistics_from_generated(subgroup_results)

    labels_out = []
    distances_out = []

    if not means:
        df_input["Nearest_Subfield"] = "Unclassified"
        df_input["Mahalanobis_Distance"] = np.nan
        return df_input, means, sigmas

    X = df_input[["A", "B", "C", "D"]].astype(float).to_numpy()

    for x in X:
        best_label = None
        best_distance = np.inf

        for name, mu in means.items():
            sigma = sigmas[name]
            d = float(np.sqrt(np.sum(((x - mu) / sigma) ** 2)))

            if d < best_distance:
                best_distance = d
                best_label = name

        labels_out.append(best_label)
        distances_out.append(best_distance)

    df_input["Nearest_Subfield"] = labels_out
    df_input["Mahalanobis_Distance"] = distances_out

    return df_input, means, sigmas


def classify_by_selected_distance(
    df_input,
    subgroup_results,
    distance_metric="Aitchison",
    aitchison_zero_replacement=0.5
):
    """
    Assign every sample composition to the closest subgroup centroid using
    the SAME distance metric selected in the plot settings.

    Supported metrics:
    - Mahalanobis: diagonal covariance approximation using subgroup-specific SDs
    - Aitchison: CLR geometry after multiplicative zero replacement
    - Log-Euclidean: Euclidean distance after ln(x + 1) transformation
    """
    means, sigmas = subgroup_statistics_from_generated(subgroup_results)

    labels_out = []
    distances_out = []

    if not means:
        df_input["Nearest_Subfield"] = "Unclassified"
        df_input["Classification_Distance"] = np.nan
        return df_input, means, sigmas

    X = df_input[["A", "B", "C", "D"]].astype(float).to_numpy()

    for x in X:
        best_label = None
        best_distance = np.inf

        for name, mu in means.items():
            if distance_metric == "Mahalanobis":
                d = diagonal_mahalanobis_distance(x, mu, sigmas[name])
            elif distance_metric == "Aitchison":
                d = aitchison_distance(
                    x,
                    mu,
                    zero_replacement=aitchison_zero_replacement
                )
            else:
                d = log_euclidean_distance(x, mu)

            if np.isfinite(d) and d < best_distance:
                best_distance = d
                best_label = name

        labels_out.append(best_label if best_label is not None else "Unclassified")
        distances_out.append(best_distance if np.isfinite(best_distance) else np.nan)

    df_input["Nearest_Subfield"] = labels_out
    df_input["Classification_Distance"] = distances_out

    return df_input, means, sigmas


def classification_summary(df_input, subgroup_results):
    """
    Return count and percentage for every defined subgroup.
    """
    subgroup_names = [
        sg["name"] for sg in subgroup_results if not sg["points"].empty
    ]

    counts = df_input["Nearest_Subfield"].value_counts()
    n = len(df_input)

    rows = []
    for name in subgroup_names:
        count = int(counts.get(name, 0))
        pct = (count / n * 100.0) if n else 0.0
        rows.append({
            "Subgroup": name,
            "Points": count,
            "Percent": round(pct, 1)
        })

    return pd.DataFrame(rows)


def read_uploaded_dataset(uploaded_file, labels):
    df = read_excel_cached(uploaded_file, "observations")
    generic = ["A", "B", "C", "D"]

    if all(label in df.columns for label in labels):
        data = df[labels].copy()
        data.columns = generic
    elif all(col in df.columns for col in generic):
        data = df[generic].copy()
    elif df.shape[1] >= 4:
        data = df.iloc[:, :4].copy()
        data.columns = generic
    else:
        raise ValueError("The Excel file must contain at least four parameter columns.")

    if "Locality" in df.columns:
        data["Locality"] = df["Locality"].astype(str)
    elif df.shape[1] >= 5:
        data["Locality"] = df.iloc[:, 4].astype(str)
    else:
        data["Locality"] = [f"Sample {i+1}" for i in range(len(data))]

    norm = np.vstack([normalize_to_100_lrm(row) for row in data[generic].to_numpy()])
    data[generic] = norm

    coords = [calculate_final_position(*row) for row in data[generic].to_numpy()]
    data["x"] = [p[0] for p in coords]
    data["y"] = [p[1] for p in coords]

    return data


def classify_by_ranges(row, subgroup_defs):
    hits = []
    vals = [row["A"], row["B"], row["C"], row["D"]]

    for sg in subgroup_defs:
        if all(sg["ranges"][i][0] <= vals[i] <= sg["ranges"][i][1] for i in range(4)):
            hits.append(sg["name"])

    return ", ".join(hits) if hits else "Unclassified"


# ============================================================
# 1. Parameter names
# ============================================================

st.header("1. Define parameter names")

c1, c2, c3, c4 = st.columns(4)
with c1:
    label_a = st.text_input("Parameter A", "A")
with c2:
    label_b = st.text_input("Parameter B", "B")
with c3:
    label_c = st.text_input("Parameter C", "C")
with c4:
    label_d = st.text_input("Parameter D", "D")

labels = [
    label_a.strip() or "A",
    label_b.strip() or "B",
    label_c.strip() or "C",
    label_d.strip() or "D"
]

if len(set(labels)) != 4:
    st.error("The four parameter names must be different.")
    st.stop()


# ============================================================
# 2. Subgroup definition
# ============================================================

st.header("2. Define subgroup fields")

definition_mode = st.radio(
    "Subgroup definition mode",
    ["Manual input", "Upload Excel file (ranges)", "Upload Excel file (raw data)"],
    index=1,
    horizontal=True
)

subgroup_defs = []

if definition_mode == "Manual input":

    if "subgroup_count_v3" not in st.session_state:
        st.session_state.subgroup_count_v3 = 1

    b1, b2, _ = st.columns([1, 1, 4])

    with b1:
        if st.button("+ Add subgroup"):
            st.session_state.subgroup_count_v3 += 1
            st.rerun()

    with b2:
        if st.button("− Remove last subgroup") and st.session_state.subgroup_count_v3 > 1:
            st.session_state.subgroup_count_v3 -= 1
            st.rerun()

    for i in range(st.session_state.subgroup_count_v3):
        with st.expander(f"Subgroup {i+1}", expanded=True):
            name = st.text_input(
                "Subgroup name",
                f"Subgroup {i+1}",
                key=f"name_v3_{i}"
            )

            ranges = []
            for j, label in enumerate(labels):
                left, right = st.columns(2)
                with left:
                    lo = st.number_input(
                        f"{label} minimum",
                        min_value=0,
                        max_value=100,
                        value=0,
                        step=1,
                        key=f"lo_v3_{i}_{j}"
                    )
                with right:
                    hi = st.number_input(
                        f"{label} maximum",
                        min_value=0,
                        max_value=100,
                        value=100,
                        step=1,
                        key=f"hi_v3_{i}_{j}"
                    )
                ranges.append((int(lo), int(hi)))

            sum_min = sum(r[0] for r in ranges)
            sum_max = sum(r[1] for r in ranges)

            if sum_min > 100 or sum_max < 100:
                st.error(
                    f"No 100% composition is possible: sum of minima = {sum_min}%, "
                    f"sum of maxima = {sum_max}%."
                )
            else:
                st.success(
                    f"Range check OK: minima sum to {sum_min}% and maxima to {sum_max}%."
                )

            subgroup_defs.append({
                "name": name.strip() or f"Subgroup {i+1}",
                "ranges": ranges
            })

elif definition_mode == "Upload Excel file (ranges)":
    st.markdown("""
Upload an Excel file containing one subgroup per row.

**Required columns:**

`Subgroup | A_min | A_max | B_min | B_max | C_min | C_max | D_min | D_max`

Example:

| Subgroup | A_min | A_max | B_min | B_max | C_min | C_max | D_min | D_max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Subgroup 1 | 55 | 75 | 10 | 30 | 5 | 20 | 2 | 10 |
| Subgroup 2 | 30 | 50 | 25 | 45 | 15 | 30 | 3 | 10 |
| Subgroup 3 | 15 | 35 | 20 | 40 | 35 | 55 | 3 | 10 |

The letters A–D refer to the parameter names defined above.
""")

    st.caption(
        'To explore the clay mineral example, upload the example subgroup ranges '
        'file available in the "Example datasets" section above.'
    )

    subgroup_file = st.file_uploader(
        "Upload subgroup definition file (.xlsx)",
        type=["xlsx"],
        key="subgroup_definition_uploader"
    )

    if subgroup_file is not None:
        try:
            sg_df = read_excel_cached(subgroup_file, "ranges")

            # Clean Excel column names (spaces / non-breaking spaces / capitalization)
            sg_df.columns = (
                sg_df.columns
                .astype(str)
                .str.replace("\u00a0", " ", regex=False)
                .str.strip()
            )

            # Accept subgroup header case-insensitively
            sg_df = sg_df.rename(columns={
                c: "Subgroup"
                for c in sg_df.columns
                if c.strip().lower() == "subgroup"
            })

            required_cols = [
                "Subgroup",
                "A_min", "A_max",
                "B_min", "B_max",
                "C_min", "C_max",
                "D_min", "D_max"
            ]

            missing_cols = [c for c in required_cols if c not in sg_df.columns]

            if missing_cols:
                st.error("Missing required columns: " + ", ".join(missing_cols))
            else:
                sg_df = sg_df[required_cols].copy()

                # Vollständig leere Subgruppen-Zeilen ignorieren
                sg_df = sg_df.dropna(subset=["Subgroup"])

                numeric_cols = required_cols[1:]

                for col in numeric_cols:
                    sg_df[col] = pd.to_numeric(sg_df[col], errors="coerce")

                if sg_df[numeric_cols].isna().any().any():
                    st.error("At least one range value is missing or not numeric.")
                else:
                    invalid_rows = []

                    for idx, row in sg_df.iterrows():
                        name = str(row["Subgroup"]).strip()
                        if not name or name.lower() == "nan":
                            name = f"Subgroup {idx + 1}"

                        ranges = [
                           (math.floor(row["A_min"]), math.ceil(row["A_max"])),
                           (math.floor(row["B_min"]), math.ceil(row["B_max"])),
                           (math.floor(row["C_min"]), math.ceil(row["C_max"])),
                           (math.floor(row["D_min"]), math.ceil(row["D_max"]))]

                        range_error = any(
                            lo < 0 or hi > 100 or lo > hi
                            for lo, hi in ranges
                        )
                        sum_min = sum(r[0] for r in ranges)
                        sum_max = sum(r[1] for r in ranges)
                        closure_error = sum_min > 100 or sum_max < 100

                        if range_error or closure_error:
                            invalid_rows.append(
                                (idx + 2, name, sum_min, sum_max, range_error)
                            )

                        subgroup_defs.append({
                            "name": name,
                            "ranges": ranges
                        })

                    preview = sg_df.copy()
                    preview.columns = [
                        "Subgroup",
                        f"{labels[0]} min", f"{labels[0]} max",
                        f"{labels[1]} min", f"{labels[1]} max",
                        f"{labels[2]} min", f"{labels[2]} max",
                        f"{labels[3]} min", f"{labels[3]} max"
                    ]

                    st.success(f"{len(subgroup_defs)} subgroup(s) loaded.")
                    st.dataframe(preview, use_container_width=False)

                    for row_no, name, sum_min, sum_max, range_error in invalid_rows:
                        if range_error:
                            st.error(
                                f"Row {row_no} ({name}): range values must satisfy "
                                "0 ≤ minimum ≤ maximum ≤ 100."
                            )
                        if sum_min > 100 or sum_max < 100:
                            st.error(
                                f"Row {row_no} ({name}): no 100% composition is possible "
                                f"(sum minima = {sum_min}%, sum maxima = {sum_max}%)."
                            )

        except Exception as exc:
            st.error(f"Could not read subgroup definition file: {exc}")

# Raw observations -> automatically derived subgroup range definitions.
if definition_mode == "Upload Excel file (raw data)":
    st.markdown(
        "Upload an Excel workbook with columns **Subgroup, A, B, C, D** "
        "(one observation per row). Raw values are normalized to 100% using "
        "the Largest Remainder Method before deriving subgroup ranges."
    )
    raw_file = st.file_uploader(
        "Upload subgroup raw data (.xlsx)", type=["xlsx"],
        key="subgroup_raw_definition_uploader"
    )
    if raw_file is not None:
        try:
            raw_df = read_excel_cached(raw_file, "raw")
            raw_df.columns = [str(c).replace("\u00a0", " ").strip() for c in raw_df.columns]
            aliases = {str(c).casefold(): c for c in raw_df.columns}
            required = ["Subgroup", "A", "B", "C", "D"]
            missing = [c for c in required if c.casefold() not in aliases]
            if missing:
                raise ValueError("Missing required columns: " + ", ".join(missing))
            raw_df = raw_df.rename(columns={aliases[c.casefold()]: c for c in required})
            raw_df = raw_df[required].copy()
            raw_df = raw_df.dropna(how="all")
            raw_df["Subgroup"] = raw_df["Subgroup"].astype("string").str.strip()
            if raw_df["Subgroup"].isna().any() or (raw_df["Subgroup"] == "").any():
                raise ValueError("Every observation must have a Subgroup name.")
            for col in ["A", "B", "C", "D"]:
                raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")
            values = raw_df[["A", "B", "C", "D"]].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any() or (values.sum(axis=1) <= 0).any():
                raise ValueError("All A–D values must be finite and non-negative, with a positive row sum.")
            if raw_df.empty:
                raise ValueError("The workbook contains no observations.")
            normalized = np.vstack([normalize_to_100_lrm(row) for row in values])
            raw_df[["A", "B", "C", "D"]] = normalized
            preview_rows = []
            for name, group in raw_df.groupby("Subgroup", sort=False):
                ranges = [(int(group[c].min()), int(group[c].max())) for c in ["A", "B", "C", "D"]]
                subgroup_defs.append({"name": str(name), "ranges": ranges})
                preview_rows.append({
                    "Subgroup": str(name), "Samples": len(group),
                    **{f"{c}_{side}": ranges[i][j]
                       for i, c in enumerate(["A", "B", "C", "D"])
                       for j, side in enumerate(["min", "max"])}
                })
            st.success(f"{len(subgroup_defs)} subgroup(s) derived from {len(raw_df)} observations.")
            st.dataframe(pd.DataFrame(preview_rows), use_container_width=True)
            output = BytesIO()
            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                pd.DataFrame(preview_rows).drop(columns="Samples").to_excel(writer, index=False, sheet_name="Ranges")
                raw_df.to_excel(writer, index=False, sheet_name="Normalized_raw_data")
            st.download_button("Download derived ranges (.xlsx)", data=output.getvalue(),
                               file_name="cantor_derived_ranges.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.caption("Subgroup fields use the full integer range combinations, not only measured points. "
                       "To show observations as points, upload them separately under Optional sample points.")
        except Exception as exc:
            subgroup_defs = []
            st.error(f"Could not process subgroup raw data: {exc}")

# ============================================================
# 3. Generate subgroup fields automatically
# ============================================================

st.header("3. Generate subgroup fields")

# Reuse generated compositions only while the exact current ranges match.
subgroup_key = tuple(
    (sg["name"], tuple(tuple(bounds) for bounds in sg["ranges"]))
    for sg in subgroup_defs
)

if len({sg["name"] for sg in subgroup_defs}) != len(subgroup_defs):
    st.error("Subgroup names must be unique.")
    st.stop()


def generate_current_subgroups():
    return [
        {"name": name, "ranges": ranges, "points": build_subgroup_points(ranges)}
        for name, ranges in subgroup_key
    ]


generated_subgroups = memo_current(
    "generated_subgroups", subgroup_key, generate_current_subgroups
)

if generated_subgroups:
    summary = pd.DataFrame([
        {
            "Subgroup": sg["name"],
            "Valid integer compositions": len(sg["points"]),
            "AB slices": sg["points"]["AB"].nunique() if not sg["points"].empty else 0
        }
        for sg in generated_subgroups
    ])

    st.dataframe(summary, use_container_width=False)

    empty = [sg["name"] for sg in generated_subgroups if sg["points"].empty]

    if empty:
        st.warning(
            "No valid compositions summing to 100 were generated for: "
            + ", ".join(empty)
        )
else:
    st.info("Define at least one valid subgroup field above.")

# ============================================================
# 4. Optional sample points
# ============================================================

st.header("4. Optional sample points")

sample_mode = st.radio(
    "Sample point input",
    ["No sample points", "Manual input", "Upload Excel file"],
    horizontal=True,
    help=(
        "Sample points are optional. Choose 'No sample points' to display only "
        "the Cantor grid and subgroup fields."
    )
)

df = None

if sample_mode == "Manual input":
    st.caption(
        "Enter one four-parameter composition. Values are automatically normalized "
        "to 100% using the Largest Remainder Method."
    )

    m1, m2, m3, m4, m5 = st.columns([1, 1, 1, 1, 2])

    with m1:
        manual_a = st.number_input(
            labels[0], min_value=0.0, value=25.0, step=1.0, key="manual_point_a"
        )
    with m2:
        manual_b = st.number_input(
            labels[1], min_value=0.0, value=25.0, step=1.0, key="manual_point_b"
        )
    with m3:
        manual_c = st.number_input(
            labels[2], min_value=0.0, value=25.0, step=1.0, key="manual_point_c"
        )
    with m4:
        manual_d = st.number_input(
            labels[3], min_value=0.0, value=25.0, step=1.0, key="manual_point_d"
        )
    with m5:
        manual_locality = st.text_input(
            "Locality / sample name", "Manual sample", key="manual_point_locality"
        )

    try:
        manual_norm = normalize_to_100_lrm(
            [manual_a, manual_b, manual_c, manual_d]
        )
        mx, my = calculate_final_position(*manual_norm)

        df = pd.DataFrame([{
            "A": int(manual_norm[0]),
            "B": int(manual_norm[1]),
            "C": int(manual_norm[2]),
            "D": int(manual_norm[3]),
            "Locality": manual_locality.strip() or "Manual sample",
            "x": mx,
            "y": my,
        }])

        st.caption(
            "Normalized composition: "
            f"{labels[0]}={manual_norm[0]}%, "
            f"{labels[1]}={manual_norm[1]}%, "
            f"{labels[2]}={manual_norm[2]}%, "
            f"{labels[3]}={manual_norm[3]}%."
        )
    except Exception as exc:
        st.error(str(exc))
        df = None

elif sample_mode == "Upload Excel file":
    st.markdown(
        f"""
Excel columns can be either:

**A, B, C, D, Locality**

or:

**{labels[0]}, {labels[1]}, {labels[2]}, {labels[3]}, Locality**
"""
    )

    st.caption(
        'To explore the classification of individual clay mineral compositions, '
        'upload the example observations file available in the "Example datasets" section above.'
    )

    uploaded_file = st.file_uploader(
        "Upload sample dataset (.xlsx)",
        type=["xlsx"],
        key="sample_dataset_uploader"
    )

    if uploaded_file is not None:
        try:
            df = read_uploaded_dataset(uploaded_file, labels)
        except Exception as exc:
            st.error(str(exc))
            df = None

# ============================================================
# 5. Plot settings
# ============================================================

st.header("5. Plot settings")

pc1, pc2, pc3, pc4 = st.columns(4)
with pc1:
    point_size = st.slider("Sample point size", 3, 40, 7, 1)
with pc2:
    colorscale = st.selectbox(
        "Sample color scale",
        ["Rainbow","Viridis", "Plasma", "Turbo", "Jet", "HSV",
           "Inferno", "Cividis", "RdYlBu", "YlOrRd"]
    )
with pc3:
    subgroup_hull_width = st.slider(
        "Subgroup convex hull line width",
        min_value=0.2,
        max_value=5.0,
        value=1.0,
        step=0.1,
        help="Controls the thickness of the dashed outer convex-hull line around each subgroup."
    )
with pc4:
    subgroup_subfield_width = st.slider(
        "Subfield boundary line width",
        min_value=0.1,
        max_value=5.0,
        value=3.0,
        step=0.1,
        help=(
            "Controls the thickness of the boundary around each individual "
            "AB/CD subfield. The boundary uses the same color as the subgroup "
            "fill, but with higher opacity."
        )
    )

show_locality_labels = st.checkbox("Show locality / sample labels", value=False, disabled=df is None or df.empty)
locality_label_size = st.slider("Locality label font size", 8, 40, 14, 1, disabled=not show_locality_labels or df is None or df.empty)
locality_arrow_length = st.slider("Locality arrow length (px)", 15, 150, 45, 5, disabled=not show_locality_labels or df is None or df.empty)

subgroup_transparency = st.slider(
    "Subgroup transparency (%)",
    min_value=0,
    max_value=95,
    value=72,
    step=5,
    help=(
        "Higher values make the colored subgroup fields and their boundaries "
        "less intense. Black convex-hull outlines remain unchanged."
    )
)
subgroup_fill_opacity = 1.0 - subgroup_transparency / 100.0

colorbar_mode = st.selectbox(
    "Distance colorbar distribution",
    ["Linear", "Adaptive (focus on clustered distances)"],
    index=0,
    help=(
        "Adaptive: allocates 64% of the color variation to the densest "
        "distance interval spanning 10% of the total distance range. "
        "With subgroup fields, the reference subgroup is excluded when "
        "finding this interval. With sample points, sample distances "
        "determine the focus."
    )
)

legend_scale = st.slider(
    "Statistics box size factor",
    min_value=0.5,
    max_value=1.8,
    value=0.6,
    step=0.05,
    help="Scales the in-plot statistics box and text. Useful when many subgroups are defined."
)

show_subgroups = st.checkbox("Show subgroup fields", value=True)
show_subgroup_labels = st.checkbox(
    "Show subgroup labels (first two letters)",
    value=True,
    key="show_subgroup_labels_v2",
    help="Places the first two letters in the upper part of each subgroup field using a height-dependent, limited vertical offset to reduce overlap with sample points."
)

subgroup_label_size = st.slider(
    "Subgroup label font size",
    min_value=8,
    max_value=40,
    value=18,
    step=1
)




cantor_grid_transparency = st.slider(
    "Cantor grid transparency (%)",
    min_value=0,
    max_value=95,
    value=0,
    step=5,
    help=(
        "Adjusts the transparency of the gray Cantor grid, including its "
        "gray background cells and fine internal grid lines. "
        "The grid is always displayed; subgroup colors and hulls are unaffected."
    )
)
cantor_grid_opacity = 1.0 - cantor_grid_transparency / 100.0
show_overlap_hatching = st.checkbox(
    "Highlight subgroup overlap",
    value=True,
    help="Highlights only true geometric intersections with a colored/white outline."
)

overlap_palette = {
    "Violet / White": "#A000FF",
    "Yellow / White": "#FFD700",
    "Magenta / White": "#FF00AA",
    "Black / White": "#000000",
    "Cyan / White": "#00BFFF",
}
overlap_style = st.selectbox(
    "Overlap outline color", list(overlap_palette),
    disabled=not show_overlap_hatching,
)
overlap_color = overlap_palette[overlap_style]
overlap_outline_width = st.slider(
    "Overlap outline width", 0.5, 6.0, 3.0, 0.1,
    disabled=not show_overlap_hatching,
)

# Multivariate distance metric. The recommended default depends on the task:
# - without samples: Aitchison for subgroup-to-reference comparison
# - with samples: diagonal Mahalanobis for assignment to differently dispersed fields
# Multivariate distance metric – same selection in both modes
metric_options = ["Mahalanobis", "Aitchison", "Log-Euclidean"]

distance_metric = st.selectbox(
    "Multivariate distance metric",
    metric_options,
    index=0 if df is not None and not df.empty else 1,
    key="distance_metric_samples_v38" if df is not None and not df.empty else "distance_metric_subgroups_v38",
    help=(
        "Choose Mahalanobis, Aitchison or Log-Euclidean distance. "
        "The selected metric is used for subgroup comparisons "
        "and sample classification."
    )
)
if distance_metric == "Aitchison":
    aitchison_zero_replacement = st.number_input(
        "Aitchison zero replacement δ (%)",
        min_value=0.01,
        max_value=10.0,
        value=0.5,
        step=0.05,
        format="%.2f",
        help=(
            "Each exact zero is replaced by δ percentage points. The positive "
            "components are reduced proportionally so that the composition remains "
            "closed and their mutual ratios are preserved. For integer percentage "
            "data, 0.5% is a practical default."
        )
    )
else:
    aitchison_zero_replacement = 0.5

distance_title = (
    "Mahalanobis distance (diagonal covariance)"
    if distance_metric == "Mahalanobis"
    else "Aitchison distance"
    if distance_metric == "Aitchison"
    else "Log-Euclidean distance"
)

colorbar_distance_title = f"{distance_metric} distance"

# Reference subgroup for the selected distance metric.
available_reference_groups = [
    sg["name"] for sg in generated_subgroups if not sg["points"].empty
]

reference_mode_options = ["Automatic (largest mean distance)"] + available_reference_groups

selected_reference_option = st.selectbox(
    "Reference subgroup",
    reference_mode_options,
    index=0,
    help=(
        f"Automatic selects the subgroup with the largest mean {distance_title.lower()} "
        "to all other subgroups. Alternatively, choose any subgroup as the reference "
        "for the displayed distances and color scale."
    )
)

selected_reference_name = (
    None
    if selected_reference_option == "Automatic (largest mean distance)"
    else selected_reference_option
)


# ============================================================
# 6. Plot
# ============================================================

# Sample-based classification is only calculated when sample points are present.
has_samples = df is not None and not df.empty

if has_samples:
    reference_subgroup = None
    subgroup_reference_distances = {}
    subgroup_distance_color_map = {}

    # Classify samples with the SAME metric selected above for subgroup distances.
    sample_key = (tuple(df.columns), tuple(df.itertuples(index=False, name=None)))
    classified_df, subgroup_means, subgroup_sigmas = memo_current(
        "classification",
        (subgroup_key, sample_key, distance_metric, aitchison_zero_replacement),
        lambda: classify_by_selected_distance(
            df.copy(deep=True),
            generated_subgroups,
            distance_metric=distance_metric,
            aitchison_zero_replacement=aitchison_zero_replacement
        )
    )
    df = classified_df.copy(deep=True)

    classification_distance_title = distance_title
    classification_distance_column = "Classification_Distance"
    classification_method_note = (
        "diagonal covariance approximation; subgroup-specific standard deviations"
        if distance_metric == "Mahalanobis"
        else f"CLR geometry; multiplicative zero replacement δ={aitchison_zero_replacement:.2f}%"
        if distance_metric == "Aitchison"
        else "ln(x + 1) transformed Euclidean geometry"
    )

    df["Inside_Range_Field"] = df.apply(
        lambda r: classify_by_ranges(r, subgroup_defs),
        axis=1
    )

    df["Subgroup"] = df["Nearest_Subfield"]
    summary_df = classification_summary(df, generated_subgroups)

    if "Locality" in df.columns and len(df) == 1:
        first_locality = str(df["Locality"].iloc[0])
    else:
        first_locality = None
else:
    (
        reference_subgroup,
        subgroup_reference_distances,
        subgroup_distance_color_map,
        subgroup_means,
        subgroup_sigmas,
    ) = memo_current(
        "reference_distances",
        (subgroup_key, colorscale, selected_reference_name, distance_metric, aitchison_zero_replacement),
        lambda: subgroup_reference_distance_colors(
            generated_subgroups,
            colorscale,
            reference_name=selected_reference_name,
            distance_metric=distance_metric,
            aitchison_zero_replacement=aitchison_zero_replacement
        )
    )

    if colorbar_mode.startswith("Adaptive") and subgroup_reference_distances:
        active_distance_colorscale = adaptive_distance_colorscale(
            colorscale, subgroup_reference_distances.values()
        )
        max_d = max(subgroup_reference_distances.values())
        subgroup_distance_color_map = {
            name: sample_colorscale(
                active_distance_colorscale, [d / max_d if max_d > 0 else 0.0]
            )[0]
            for name, d in subgroup_reference_distances.items()
        }
    else:
        active_distance_colorscale = colorscale

    summary_df = pd.DataFrame(columns=["Subgroup", "Points", "Percent"])
    first_locality = "no sample points"

reference_is_automatic = selected_reference_name is None


# Garnet-style plot dimensions. These also control the PNG export.
st.subheader("Diagram dimensions")
plot_col1, plot_col2 = st.columns(2)
with plot_col1:
    PLOT_WIDTH = st.number_input(
        "Plot width (px)", min_value=1000, max_value=5000,
        value=2260, step=100, key="cantor_plot_width"
    )
with plot_col2:
    PLOT_HEIGHT = st.number_input(
        "Plot height (px)", min_value=600, max_value=3500,
        value=1200, step=50, key="cantor_plot_height"
    )


# Exact pairwise and higher-order overlap of generated integer compositions.
# Percentages use the number of valid compositions in each participating subgroup.
subgroup_field_overlaps = memo_current(
    "overlaps", subgroup_key,
    lambda: calculate_subgroup_field_overlaps(generated_subgroups)
)

# Compact in-figure summary: count distinct subgroups involved in overlap,
# and number of overlapping pairs. Higher-order intersections are not additional pairs.
overlap_pairs = [o for o in subgroup_field_overlaps if o["Order"] == 2]
overlapping_names = set(name for o in overlap_pairs for name in o["Names"])
overlap_summary_text = (
    f"{len(overlapping_names)} overlapping subgroups "
    f"({len(overlap_pairs)} pair(s))"
)


def adaptive_statistics_box_width(entries, plot_width, scale=1.0):
    """Estimate text widths in pixels, then convert to Plotly paper coordinates.

    entries contains (text, font_size, bold) tuples. The width is based on
    rendered font metrics when Pillow is available, with a safe fallback.
    """
    try:
        from PIL import ImageFont
    except ImportError:
        ImageFont = None

    def text_width(value, size, bold=False):
        value = str(value)
        size = max(8, int(size))
        if ImageFont is not None:
            font_names = (["DejaVuSans-Bold.ttf", "Arialbd.ttf"] if bold
                          else ["DejaVuSans.ttf", "Arial.ttf"])
            for font_name in font_names:
                try:
                    font = ImageFont.truetype(font_name, size)
                    return float(font.getlength(value))
                except (OSError, AttributeError):
                    pass
        # Weighted approximation if no suitable TrueType font is installed.
        return sum(0.35 if ch in "ilI.,:;!| '" else
                   0.95 if ch in "MW@%" else 0.58 for ch in value) * size * (1.08 if bold else 1)

    max_text_px = max((text_width(t, fs, bold) for t, fs, bold in entries), default=0)
    # The Plotly plot uses a 70 px right margin, so paper x=1 spans this width.
    available_px = max(1, float(plot_width) - 70.0)
    # Extra room for colored square, whitespace and the annotation's left edge.
    desired_px = max_text_px + 38 * scale
    return min(0.90, max(0.12, desired_px / available_px))


# Automatically show the current Streamlit A/B/C/D assignments in the plot.
# Escape HTML because Plotly annotations support HTML-like formatting.
parameter_mapping_plain = (
    f"A = {labels[0]}    B = {labels[1]} | "
    f"C = {labels[2]}    D = {labels[3]}"
)
parameter_mapping_html = (
    f"<b>A</b> = {escape(labels[0])}&nbsp;&nbsp;&nbsp;"
    f"<b>B</b> = {escape(labels[1])}<br>"
    f"<b>C</b> = {escape(labels[2])}&nbsp;&nbsp;&nbsp;"
    f"<b>D</b> = {escape(labels[3])}"
)
parameter_mapping_fs = max(15, int(27 * legend_scale))
overlap_header_fs = max(16, int(29 * legend_scale))
overlap_fs = max(15, int(26 * legend_scale))
parameter_mapping_height_px = 2 * parameter_mapping_fs * 1.45 + 18 * legend_scale

if has_samples:
    # Dynamic statistics-box sizing.
    # Height grows with subgroup count, while the user can scale the whole box.
    n_subgroups = max(len(summary_df), 1)
    title_fs = int(40 * legend_scale)
    method_fs = int(23 * legend_scale)
    locality_fs = int(30 * legend_scale)
    square_fs = int(42 * legend_scale)
    group_fs = int(31 * legend_scale)
    count_fs = int(26 * legend_scale)

    # Dynamic vertical statistics-box size.
    # Calculate the required height in PIXELS from the actual font sizes and
    # convert it to Plotly paper coordinates. This keeps the rectangle around
    # the complete legend even when the plot height or legend scale changes.

    title_line_px = title_fs * 1.35
    method_line_px = method_fs * 1.45
    locality_line_px = locality_fs * 1.35 if first_locality is not None else 0

    # Each subgroup row must accommodate the large coloured square as well as
    # the group/count text. A little extra spacing prevents glyphs touching.
    subgroup_line_px = max(
        square_fs * 1.10,
        group_fs * 1.40,
        count_fs * 1.40
    )

    # The HTML contains <br><br> after the method block and after locality.
    gap_after_methods_px = 20 * legend_scale
    gap_before_groups_px = 26 * legend_scale

    # Top/bottom breathing room inside the white rectangle.
    padding_top_px = 18 * legend_scale
    padding_bottom_px = 24 * legend_scale

    overlap_header_px = overlap_header_fs * 1.4
    overlap_block_px = (18 * legend_scale + overlap_header_fs * 1.45 + overlap_fs * 1.45 + 12 * legend_scale)

    legend_height_px = (
        padding_top_px
        + title_line_px
        + method_line_px
        + gap_after_methods_px
        + locality_line_px
        + gap_before_groups_px
        + n_subgroups * subgroup_line_px
        + overlap_block_px
        + parameter_mapping_height_px
        + padding_bottom_px
    )

    legend_height = legend_height_px / PLOT_HEIGHT

    # Keep the rectangle inside the plotting domain.
    legend_height = min(0.94, max(0.24, legend_height))

    legend_y1 = 0.98
    legend_y0 = max(0.02, legend_y1 - legend_height)

    width_entries = [
        ("Subgroup classification", title_fs, True),
        (classification_distance_title, method_fs, False),
        ("◧◨ Subgroup field overlap", overlap_header_fs, True),
        (overlap_summary_text, overlap_fs, False),
        (parameter_mapping_plain, parameter_mapping_fs, False),
    ]
    if first_locality is not None:
        width_entries.append((f"Locality: {first_locality}", locality_fs, False))
    for _, row in summary_df.iterrows():
        # Include the colored square, group label and point count on one line.
        width_entries.append((
            f"■  {row['Subgroup']}  {int(row['Points'])} points ({float(row['Percent']):.1f}%)",
            max(group_fs, count_fs), True
        ))
    legend_x0 = 0.015
    legend_x1 = min(0.98, legend_x0 + adaptive_statistics_box_width(
        width_entries, PLOT_WIDTH, legend_scale
    ))

    # Separate the classification heading from the selected distance metric.
    classification_heading_html = (
        f"<span style='font-size:{title_fs}px; font-weight:bold;'>Subgroup classification</span><br>"
        f"<span style='font-size:{method_fs}px;'>{classification_distance_title}</span>"
    )

    stats_legend_text = (
        f"{classification_heading_html}<br>"
        + (f"<span style='font-size:{locality_fs}px;'>Locality: {escape(first_locality)}</span><br><br>" if first_locality is not None else "<br>")
    )

    for idx, row in summary_df.iterrows():
        subgroup_name = row["Subgroup"]
        count = int(row["Points"])
        pct = float(row["Percent"])
        color = SUBGROUP_COLORS[idx % len(SUBGROUP_COLORS)]

        stats_legend_text += (
            f'<span style="color:{color}; font-size:{square_fs}px; vertical-align:middle;">■</span> '
            f'<span style="font-size:{group_fs}px; font-weight:bold; vertical-align:middle;">{subgroup_name}</span> '
            f'<span style="font-size:{count_fs}px; vertical-align:middle;">'
            f'{count} points ({pct:.1f}%)'
            f'</span><br>'
        )

    stats_legend_text += (
        f"<br><span style='font-size:{overlap_header_fs}px; font-weight:bold;'>"
        f"<span style='font-family:Arial,sans-serif; font-weight:bold; color:{overlap_color};'>◧◨</span> Subgroup field overlap</span><br>"
        f"<span style='font-size:{overlap_fs}px;'>"
        f"{overlap_summary_text}</span><br>"
        f"<br><span style='font-size:{parameter_mapping_fs}px;'>"
        f"{parameter_mapping_html}</span>"
    )

else:
    # Keep a subgroup legend box visible even when no sample points are plotted.
    n_subgroups = max(len([sg for sg in generated_subgroups if not sg["points"].empty]), 1)

    title_fs = int(40 * legend_scale)
    square_fs = int(42 * legend_scale)
    group_fs = int(31 * legend_scale)

    subgroup_line_px = max(square_fs * 1.10, group_fs * 1.40)
    padding_top_px = 18 * legend_scale
    padding_bottom_px = 24 * legend_scale
    gap_before_groups_px = 18 * legend_scale
    reference_fs = int(27 * legend_scale)

    overlap_header_px = overlap_header_fs * 1.4
    overlap_block_px = (18 * legend_scale + overlap_header_fs * 1.45 + overlap_fs * 1.45 + 12 * legend_scale)

    legend_height_px = (
        padding_top_px
        + title_fs * 1.35
        + 3 * reference_fs * 1.35
        + gap_before_groups_px
        + n_subgroups * subgroup_line_px
        + overlap_block_px
        + parameter_mapping_height_px
        + padding_bottom_px
    )

    legend_height = min(0.94, max(0.18, legend_height_px / PLOT_HEIGHT))
    legend_y1 = 0.98
    legend_y0 = max(0.02, legend_y1 - legend_height)

    ref_text_for_width = reference_subgroup if reference_subgroup is not None else "not available"
    ref_note_for_width = (
        "automatic: largest mean distance" if reference_is_automatic else "user selected"
    )
    width_entries = [
        ("Multivariate Distance Measure:", title_fs, True),
        (distance_title, reference_fs, False),
        (f"Reference: {ref_text_for_width}", reference_fs, False),
        (f"({ref_note_for_width})", reference_fs, False),
        ("◧◨ Subgroup field overlap", overlap_header_fs, True),
        (overlap_summary_text, overlap_fs, False),
        (parameter_mapping_plain, parameter_mapping_fs, False),
    ]
    for sg in generated_subgroups:
        if sg["points"].empty:
            continue
        name = sg["name"]
        distance_value = subgroup_reference_distances.get(name, 0.0) if subgroup_reference_distances else 0.0
        width_entries.append((f"■  {name}  d={distance_value:.2f}", group_fs, True))
    legend_x0 = 0.015
    legend_x1 = min(0.98, legend_x0 + adaptive_statistics_box_width(
        width_entries, PLOT_WIDTH, legend_scale
    ))

    ref_text = reference_subgroup if reference_subgroup is not None else "not available"
    reference_note = (
        "automatic: largest mean distance"
        if reference_is_automatic
        else "user selected"
    )
    stats_legend_text = (
        f"<span style='font-size:{title_fs}px; font-weight:bold;'>Multivariate Distance Measure:</span><br>"
        f"<span style='font-size:{reference_fs}px;'>{distance_title}</span><br>"
        f"<span style='font-size:{reference_fs}px; font-style:italic;'>"
        f"Reference: {ref_text}<br>({reference_note})</span><br><br>"
    )

    sorted_legend_subgroups = sorted(
        [sg for sg in generated_subgroups if not sg["points"].empty],
        key=lambda sg: subgroup_reference_distances.get(sg["name"], np.inf)
    )

    for idx, sg in enumerate(sorted_legend_subgroups):
        color = subgroup_distance_color_map.get(
            sg["name"], SUBGROUP_COLORS[idx % len(SUBGROUP_COLORS)]
        )
        distance = subgroup_reference_distances.get(sg["name"], np.nan)
        distance_txt = f"{distance:.2f}" if np.isfinite(distance) else "n/a"

        stats_legend_text += (
            f'<span style="color:{color}; font-size:{square_fs}px; vertical-align:middle;">■</span> '
            f'<span style="font-size:{group_fs}px; font-weight:bold; vertical-align:middle;">'
            f'{sg["name"]}</span> '
            f'<span style="font-size:{int(23 * legend_scale)}px;">d={distance_txt}</span><br>'
        )

    stats_legend_text += (
        f"<br><span style='font-size:{overlap_header_fs}px; font-weight:bold;'>"
        f"<span style='font-family:Arial,sans-serif; font-weight:bold; color:{overlap_color};'>◧◨</span> Subgroup field overlap</span><br>"
        f"<span style='font-size:{overlap_fs}px;'>"
        f"{overlap_summary_text}</span><br>"
        f"<br><span style='font-size:{parameter_mapping_fs}px;'>"
        f"{parameter_mapping_html}</span>"
    )

fig = go.Figure()

# Background first
add_gray_cantor_grid(fig, grid_opacity=cantor_grid_opacity)

# Reference grid lines: same styling as the Pettijohn Cantor diagram.
# One vertical line at the centre of each AB rectangle, independent of
# the sparser overview axis labels.
REFERENCE_GRID_NAME = "cantor_reference_grid"
AB_GRID_TICKS = [(left + width / 2, label) for left, width, label in RECTANGLES]
grid_x_max = RECTANGLES[-1][0] + RECTANGLES[-1][1]

reference_shapes = []
for y in range(5, 100, 5):
    reference_shapes.append(dict(
        name=REFERENCE_GRID_NAME, type="line",
        x0=0, x1=grid_x_max, y0=y, y1=y,
        line=dict(color="rgba(0,0,0,0.25)", width=0.7, dash="dash"),
        layer="above"
    ))

for x, _ in AB_GRID_TICKS:
    reference_shapes.append(dict(
        name=REFERENCE_GRID_NAME, type="line",
        x0=x, x1=x, y0=0, y1=100,
        line=dict(color="rgba(0,0,0,0.24)", width=0.65, dash="dash"),
        layer="above"
    ))

fig.update_layout(shapes=reference_shapes)

# User-defined subgroup fields over the gray grid
if show_subgroups and generated_subgroups:
    nonempty_subgroups = [
        sg for sg in generated_subgroups if not sg["points"].empty
    ]
    active_subgroup_color_map = (
        subgroup_distance_color_map if not has_samples else None
    )
    add_subgroup_fields(
        fig,
        nonempty_subgroups,
        hull_width=subgroup_hull_width,
        subfield_width=subgroup_subfield_width,
        color_map=active_subgroup_color_map,
        fill_opacity=subgroup_fill_opacity
    )

    if show_subgroup_labels and not has_samples:
        for i, sg in enumerate(nonempty_subgroups):
            pts = sg["points"]
            if pts.empty:
                continue

            # Start from the centroid, then shift the abbreviation slightly
            # toward the upper-left part of the subgroup field. This reduces
            # collisions with sample points, which often lie near the centroid.
            x_min = float(pts["x"].min())
            x_max = float(pts["x"].max())
            y_min = float(pts["y"].min())
            y_max = float(pts["y"].max())

            x_span = max(x_max - x_min, 1.0)
            y_span = max(y_max - y_min, 1.0)

            label_x = float(pts["x"].mean()) - 0.08 * x_span

            # Dynamic vertical placement: move the abbreviation toward the upper
            # part of the subgroup field so it is less likely to overlap sample
            # points near the centroid. The displacement scales with field height,
            # but is limited so labels remain visually attached to their subgroup.
            y_offset = float(np.clip(0.20 * y_span, 0.8, 2.5))
            label_y = float(pts["y"].mean()) + y_offset

            # Prefer the upper part of the field. For very shallow subgroups the
            # label may sit only slightly above the field (max. 0.6 y-units), which
            # improves readability without making the assignment ambiguous.
            label_y = max(label_y, y_min + 0.72 * y_span)

            # Keep horizontal placement safely within the subgroup. Vertically,
            # allow only a very small excursion beyond the upper edge.
            label_x = min(max(label_x, x_min + 0.10 * x_span), x_max - 0.10 * x_span)
            label_y = min(max(label_y, y_min + 0.10 * y_span), y_max + 0.60)

            # First two alphabetic characters of the subgroup name, upper case.
            letters = "".join(ch for ch in str(sg["name"]) if ch.isalpha())
            short_label = (letters[:2] if len(letters) >= 2 else letters).upper()

            # Use a text trace instead of a layout annotation.
            # The statistics box later replaces layout.annotations, which
            # previously removed these subgroup labels.
            fig.add_trace(
                go.Scatter(
                    x=[label_x],
                    y=[label_y],
                    mode="text",
                    meta="subgroup_abbreviation",
                    text=[f"<b>{short_label}</b>"],
                    textposition="middle center",
                    textfont=dict(
                        size=subgroup_label_size,
                        color="black",
                        family="Arial Black"
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=sg["name"]
                )
            )

    if nonempty_subgroups:
        st.caption(
            "Subgroup fields drawn: "
            + ", ".join(sg["name"] for sg in nonempty_subgroups)
        )

    if show_overlap_hatching and nonempty_subgroups:
        add_overlap_hatching(
            fig,
            nonempty_subgroups,
            hatch_spacing=0.65,
            hatch_alpha=0.70,
            hatch_width=1.60,
            outline_alpha=0.75,
            outline_width=overlap_outline_width,
            outline_color=overlap_color
        )

# Continuous subgroup-distance colorbar when no sample points are plotted.
if (not has_samples) and reference_subgroup is not None and subgroup_reference_distances:
    max_ref_distance = max(subgroup_reference_distances.values())

    # Invisible marker solely to render the continuous colorbar.
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                size=0.1,
                color=[0.0],
                colorscale=active_distance_colorscale,
                cmin=0.0,
                cmax=max(max_ref_distance, 1e-9),
                showscale=True,
                colorbar=dict(
                    title="",
                    thickness=20,
                    len=0.92,
                    y=0.5,
                    yanchor="middle",
                    x=1.003,
                    xpad=4,
                    xanchor="left",
                    tickfont=dict(size=17)
                )
            ),
            hoverinfo="skip",
            showlegend=False
        )
    )

    # Vertical title beside the subgroup-distance colorbar.
    # Using an annotation instead of colorbar.title gives precise control
    # over rotation and spacing, avoiding overlap with tick labels.
    fig.add_annotation(
        x=1.082,
        y=0.5,
        xref="paper",
        yref="paper",
        text=colorbar_distance_title,
        textangle=-90,
        showarrow=False,
        font=dict(size=21, color="black"),
        xanchor="center",
        yanchor="middle",
        align="center"
    )

if has_samples:
    # Uploaded samples
    # The outer halo/colorbar represents the selected multivariate
    # classification distance of each sample to its assigned subgroup.
    sample_distances = pd.to_numeric(
        df[classification_distance_column], errors="coerce"
    ).astype(float)
    finite_sample_distances = sample_distances[np.isfinite(sample_distances)]
    max_sample_distance = (
        float(finite_sample_distances.max())
        if len(finite_sample_distances) > 0 else 1.0
    )
    max_sample_distance = max(max_sample_distance, 1e-9)

    sample_distance_colorscale = (
        adaptive_distance_colorscale(colorscale, finite_sample_distances)
        if colorbar_mode.startswith("Adaptive") else colorscale
    )

    hover_text = [
        (
            f"<b>{loc}</b><br>"
            f"{labels[0]}: {a:.0f}%<br>"
            f"{labels[1]}: {b:.0f}%<br>"
            f"{labels[2]}: {c:.0f}%<br>"
            f"{labels[3]}: {d:.0f}%<br>"
            f"Nearest subgroup: {sg}<br>"
            f"{classification_distance_title}: {dist:.3f}<br>"
            f"Inside defined range field: {inside}"
        )
        for loc, a, b, c, d, sg, dist, inside in zip(
            df["Locality"],
            df["A"], df["B"], df["C"], df["D"],
            df["Subgroup"],
            df[classification_distance_column],
            df["Inside_Range_Field"]
        )
    ]

    # ========================================================
    # Layered sample markers
    # Outer ring = selected multivariate distance to assigned subgroup
    # Inner core = nearest subgroup from the minimum selected classification distance
    # ========================================================

    subgroup_color_map = {
        sg["name"]: SUBGROUP_COLORS[i % len(SUBGROUP_COLORS)]
        for i, sg in enumerate(generated_subgroups)
        if not sg["points"].empty
    }

    inner_group_colors = [
        subgroup_color_map.get(name, "rgba(120,120,120,0.95)")
        for name in df["Subgroup"]
    ]

    outer_black_size = point_size + 10
    color_ring_size = point_size + 8

    # Larger inner subgroup core; no white separator ring.
    # This makes the categorical subgroup color visually dominant while
    # retaining a clearly visible continuous-value halo around it.
    inner_core_size = max(3, color_ring_size * 0.60)
    center_dot_size = max(2.5, point_size * 0.22)

    # 1) Black outer frame
    fig.add_trace(
        go.Scatter(
            x=df["x"].tolist(), y=df["y"].tolist(),
            meta="observation_marker",
            mode="markers",
            marker=dict(
                size=outer_black_size,
                color="rgba(0,0,0,0)",
                line=dict(color="black", width=1.5)
            ),
            hoverinfo="skip",
            showlegend=False
        )
    )

    # 2) Outer ring: selected multivariate classification distance
    fig.add_trace(
        go.Scatter(
            x=df["x"].tolist(), y=df["y"].tolist(),
            meta="observation_marker",
            mode="markers",
            marker=dict(
                size=color_ring_size,
                color=list(sample_distances),
                showscale=True,
                colorscale=sample_distance_colorscale,
                cmin=0.0,
                cmax=max_sample_distance,
                opacity=0.95,
                line=dict(width=0),
                colorbar=dict(
                    title=dict(
                        text=colorbar_distance_title,
                        side="right",
                        font=dict(size=20, color="black")
                    ),
                    tickfont=dict(size=17, color="black"),
                    x=1.003,
                    xanchor="left",
                    xpad=4,
                    thickness=20
                )
            ),
            hoverinfo="skip",
            showlegend=False
        )
    )

    # 3) Inner core: color of nearest subgroup by selected classification distance
    fig.add_trace(
        go.Scatter(
            x=df["x"].tolist(), y=df["y"].tolist(),
            meta="observation_marker",
            mode="markers",
            marker=dict(
                size=inner_core_size,
                color=inner_group_colors,
                line=dict(color="black", width=1),
                opacity=1
            ),
            text=list(hover_text),
            hovertemplate="%{text}<extra></extra>",
            name="Uploaded samples",
            showlegend=False
        )
    )

    # 4) Subgroup abbreviations on the topmost plot layer.
    # Draw these AFTER the sample markers so the labels remain visible.
    if show_subgroup_labels and show_subgroups:
        for sg in [g for g in generated_subgroups if not g["points"].empty]:
            pts = sg["points"]

            x_min = float(pts["x"].min())
            x_max = float(pts["x"].max())
            y_min = float(pts["y"].min())
            y_max = float(pts["y"].max())

            x_span = max(x_max - x_min, 1.0)
            y_span = max(y_max - y_min, 1.0)

            label_x = float(pts["x"].mean()) - 0.08 * x_span

            # Dynamic vertical placement: move the abbreviation toward the upper
            # part of the subgroup field so it is less likely to overlap sample
            # points near the centroid. The displacement scales with field height,
            # but is limited so labels remain visually attached to their subgroup.
            y_offset = float(np.clip(0.20 * y_span, 0.8, 2.5))
            label_y = float(pts["y"].mean()) + y_offset

            # Prefer the upper part of the field. For very shallow subgroups the
            # label may sit only slightly above the field (max. 0.6 y-units), which
            # improves readability without making the assignment ambiguous.
            label_y = max(label_y, y_min + 0.72 * y_span)

            # Keep horizontal placement safely within the subgroup. Vertically,
            # allow only a very small excursion beyond the upper edge.
            label_x = min(max(label_x, x_min + 0.10 * x_span), x_max - 0.10 * x_span)
            label_y = min(max(label_y, y_min + 0.10 * y_span), y_max + 0.60)

            letters = "".join(ch for ch in str(sg["name"]) if ch.isalpha())
            short_label = (letters[:2] if len(letters) >= 2 else letters).upper()

            fig.add_trace(
                go.Scatter(
                    x=[label_x],
                    y=[label_y],
                    mode="text",
                    meta="subgroup_abbreviation",
                    text=[f"<b>{short_label}</b>"],
                    textposition="middle center",
                    textfont=dict(size=subgroup_label_size, color="black", family="Arial Black"),
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=sg["name"]
                )
            )

    # 4) Small black centre point
    fig.add_trace(
        go.Scatter(
            x=df["x"].tolist(), y=df["y"].tolist(),
            meta="observation_marker",
            mode="markers",
            marker=dict(
                size=center_dot_size,
                color="black",
                line=dict(width=0)
            ),
            hoverinfo="skip",
            showlegend=False
        )
    )


# Draw subgroup abbreviations last, above overlap outlines and sample markers.
label_traces = [t for t in fig.data if t.meta == "subgroup_abbreviation"]
other_traces = [t for t in fig.data if t.meta != "subgroup_abbreviation"]
fig.data = tuple(other_traces + label_traces)

# Offset labels with arrows; choose candidate positions in display pixels.
sample_annotations = []
if has_samples and show_locality_labels:
    placed = []
    points = [(float(row.x), float(row.y), str(row.Locality))
              for row in df.itertuples() if pd.notna(row.x) and pd.notna(row.y)]
    sx, sy = (PLOT_WIDTH - 100) / 5100, (PLOT_HEIGHT - 100) / 100
    pixels = [(x*sx, (100-y)*sy) for x,y,_ in points]
    for i, (x, y, label) in enumerate(points):
        px, py = pixels[i]
        w, h = max(20, len(label)*locality_label_size*0.57), locality_label_size*1.35
        candidates = []
        for scale in (1, 1.5, 2):
            for dx, dy in ((1,-1),(-1,-1),(1,1),(-1,1),(0,-1),(0,1),(1,0),(-1,0)):
                ax, ay = dx*locality_arrow_length*scale, dy*locality_arrow_length*scale
                cx = px+ax+(w/2 if dx>0 else -w/2 if dx<0 else 0)
                cy = py+ay
                box = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
                overlap = sum(max(0,min(box[2],q[2])-max(box[0],q[0]))*max(0,min(box[3],q[3])-max(box[1],q[1])) for q in placed)
                covered = sum(box[0]-8<=u<=box[2]+8 and box[1]-8<=v<=box[3]+8 for u,v in pixels)
                outside = max(0,-box[0])+max(0,-box[1])+max(0,box[2]-5100*sx)+max(0,box[3]-100*sy)
                candidates.append((overlap+covered*10000+outside*100+scale, ax,ay,dx,box))
        _, ax, ay, dx, box = min(candidates, key=lambda v:v[0])
        placed.append(box)
        sample_annotations.append(dict(x=x,y=y,xref="x",yref="y",ax=ax,ay=ay,
            axref="pixel",ayref="pixel",text=escape(label),showarrow=True,
            arrowhead=2,arrowsize=1.6,arrowwidth=1,arrowcolor="black",
            standoff=outer_black_size/2+2,xanchor="left" if dx>0 else "right" if dx<0 else "center",
            font=dict(size=locality_label_size,color="black",family="Arial"),
            bgcolor="rgba(255,255,255,0.75)",borderpad=2))


tickvals = list(X_LABELS.keys())
ticktext = [
    f"{ab}<br>CD{str(100 - int(ab[2:])).zfill(2)}"
    for ab in X_LABELS.values()
]

# Layout aligned more closely with the original garnet application.
# In particular, do not draw a heavy bottom x-axis line; instead use
# explicit top and left frame lines, as in the garnet plot.

x_axis_title, y_axis_title, x_axis_title_size, y_axis_title_size = build_dynamic_axis_titles(labels)

fig.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white",
    autosize=False,
    width=PLOT_WIDTH,
    height=PLOT_HEIGHT,
    xaxis=dict(
        title=dict(
            text=x_axis_title,
            font=dict(size=x_axis_title_size, color="black", family="Arial Black")
        ),
        range=[-30, RECTANGLES[-1][0] + RECTANGLES[-1][1] + 20],
        tickvals=tickvals,
        ticktext=ticktext,
        tickangle=0,
        tickfont=dict(size=19, color="black"),
        automargin=True,
        showgrid=False,
        zeroline=False,
        showline=False,
        ticks=""
    ),
    yaxis=dict(
        title=dict(
            text=y_axis_title,
            font=dict(size=y_axis_title_size, color="black", family="Arial Black")
        ),
        range=[0, 100],
        constrain="domain",
        dtick=5,
        tickfont=dict(size=19, color="black"),
        automargin=True,
        showgrid=False,
        zeroline=False,
        showline=False,
        ticks=""
    ),
    showlegend=False,
    margin=dict(l=0, r=70, t=20, b=5),
    hoverlabel=dict(font_size=24)
)

# Garnet-style plot frame: left vertical border and thin top border.
x_min_frame = -30
x_max_frame = RECTANGLES[-1][0] + RECTANGLES[-1][1]

fig.add_shape(
    type="line",
    x0=x_min_frame,
    x1=x_min_frame,
    y0=0,
    y1=100,
    line=dict(color="#555555", width=0.8),
    layer="above"
)

fig.add_shape(
    type="line",
    x0=x_min_frame,
    x1=x_max_frame,
    y0=100,
    y1=100,
    line=dict(color="#555555", width=0.8),
    layer="above"
)

# ========================================================
# IN-PLOT STATISTICS / SUBGROUP BOX
# ========================================================

# Plotly automatically sizes the annotation background to its rendered HTML text.
# Unlike a separately positioned shape, the border follows the text when
# Streamlit resizes the chart to the available browser width.
fig.update_layout(
    annotations=sample_annotations + [
        dict(
            x=legend_x0,
            y=legend_y1,
            xref="paper",
            yref="paper",
            text=stats_legend_text,
            showarrow=False,
            font=dict(size=max(16, int(28 * legend_scale)), color="black"),
            bgcolor="white",
            bordercolor="black",
            borderwidth=3,
            borderpad=max(7, int(12 * legend_scale)),
            xanchor="left",
            yanchor="top",
            align="left",
            textangle=0
        )
    ],
    showlegend=False
)


# Interactive inset is rendered entirely in the browser, without Streamlit reruns.
import streamlit.components.v1 as components
import json

show_zoom_inset = st.checkbox("Enable interactive zoom inset", value=False)
enable_layout_editor = st.checkbox("Enable layout editor", value=False)

# Browser-side layout editor
layout_editor_js = r"""
(function(){
 const gd=document.getElementById('{plot_id}');
 const panel=document.createElement('div');
 panel.style.cssText='background:white;color:#222;border:1px solid #ddd;border-radius:8px;padding:8px;font:14px Arial;margin:4px 0';
 panel.innerHTML=`
   <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
     <button type="button" data-action="toggle">Edit layout</button>
     <span data-role="hint">Arrange labels and statistics before export.</span>
   </div>
   <div data-role="controls" hidden style="margin-top:8px">
     <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
       <label>Object <select data-role="object" style="max-width:230px"></select></label>
       <button type="button" data-action="smaller">−</button>
       <label>Size <input type="number" data-role="size" min="25" max="200" step="5" value="100" style="width:65px"> %</label>
       <button type="button" data-action="larger">+</button>
       <button type="button" data-action="original-size">100%</button>
       <button type="button" data-action="undo">Undo</button>
       <button type="button" data-action="reset">Reset all</button>
     </div>
   </div>`;
 gd.insertAdjacentElement('beforebegin',panel);
 const exportPanel=document.createElement('div');
 exportPanel.style.cssText='padding:10px;background:white;color:#222;font:14px Arial;display:flex;gap:8px;align-items:center;flex-wrap:wrap';
 exportPanel.innerHTML=`<b>Export edited figure</b>
   <label>PNG resolution <select data-role="resolution"><option value="1">1×</option><option value="2" selected>2×</option><option value="3">3×</option><option value="4">4×</option></select></label>
   <button type="button" data-action="png">Download edited PNG</button><span data-role="status" role="status"></span>`;
 gd.insertAdjacentElement('afterend',exportPanel);
 for(const p of [panel,exportPanel])p.querySelectorAll('button,select,input').forEach(el=>{
   el.style.cssText+=';font:inherit;border:1px solid #aaa;border-radius:6px;padding:6px 9px;background:white;color:#222;';
 });
 const control=k=>panel.querySelector('[data-role="'+k+'"]');
 const action=k=>panel.querySelector('[data-action="'+k+'"]');
 const hint=control('hint'), list=control('object'), size=control('size');
 let objects=new Map(),history=[],selected=null,editing=false,busy=false,rebuilding=false,drag=null;
 const clean=s=>String(s||'').split(/<br\s*\/?\s*>/i)[0].replace(/<[^>]*>/g,'').trim();
 const style=document.createElement('style');
 style.textContent=`
   .cantor-editing [data-cantor-editable]{pointer-events:bounding-box!important;cursor:grab!important;touch-action:none}
   .cantor-editing [data-cantor-editable] *{pointer-events:auto!important}
   .cantor-editing [data-cantor-editable]:hover,.cantor-editing [data-cantor-selected]{filter:drop-shadow(0 0 1.3px #2684ff)}
 `;
 document.head.appendChild(style);

 // Register graphical elements only
 function collect(){
   objects=new Map();history=[];selected=null;list.replaceChildren();
   const add=(id,obj)=>{
     obj.state={x:obj.original.x,y:obj.original.y,scale:100};
     objects.set(id,obj);
     const o=document.createElement('option');o.value=id;o.textContent=obj.label;list.appendChild(o);
   };
   (gd._fullLayout.annotations||[]).forEach((a,i)=>{
     if(!a.text||a.visible===false)return;
     // Observation arrow tips stay fixed; only pixel offsets are editable.
     const arrow=a.showarrow&&a.axref==='pixel'&&a.ayref==='pixel';
     if(a.showarrow&&!arrow)return;
     add('a'+i,{type:arrow?'arrow':'annotation',index:i,label:clean(a.text)+(a.xref==='x2'?' (inset)':''),
       xref:a.xref,yref:a.yref,original:{x:arrow?a.ax:a.x,y:arrow?a.ay:a.y,font:a.font.size,
       width:a.width||null,text:a.text,borderpad:a.borderpad,borderwidth:a.borderwidth}});
   });
   gd._fullData.forEach((t,i)=>{
     if(t.meta==='subgroup_abbreviation'&&t.mode==='text'&&t.x?.length===1&&t.y?.length===1){
       add('t'+i,{type:'text',index:i,uid:t.uid,label:'Subgroup: '+(t.legendgroup||clean(t.text?.[0]))+(t.xaxis==='x2'?' (inset)':''),
         xref:t.xaxis||'x',yref:t.yaxis||'y',original:{x:t.x[0],y:t.y[0],font:t.textfont.size}});
     }
     if(t.marker?.showscale&&t.marker.colorbar){
       const c=t.marker.colorbar;
       add('c'+i,{type:'colorbar',index:i,uid:t.uid,label:'Color scale',original:{x:c.x,y:c.y,
         font:c.tickfont.size,title:c.title?.font?.size,len:c.len,thickness:c.thickness,
         lenmode:c.lenmode,thicknessmode:c.thicknessmode}});
     }
   });
   selected=objects.keys().next().value||null;refresh();
 }
 function tag(){
   gd.querySelectorAll('[data-cantor-editable]').forEach(n=>{
     n.removeAttribute('data-cantor-editable');n.removeAttribute('data-cantor-selected');
   });
   if(!editing||rebuilding)return;
   for(const [id,obj] of objects){
     let node;
     if(obj.type==='annotation'||obj.type==='arrow'){
       node=gd.querySelector('g.annotation[data-index="'+obj.index+'"]');
       if(obj.type==='arrow')node=node?.querySelector('g.annotation-text-g');
     }else if(obj.type==='text'){
       node=gd.querySelector('g.trace'+CSS.escape(obj.uid||'')+' g.textpoint');
     }else if(obj.type==='colorbar'){
       node=gd.querySelector('g.colorbar.cb'+CSS.escape(obj.uid||''))||gd.querySelector('g.colorbar');
     }
     if(node){node.setAttribute('data-cantor-editable',id);if(id===selected)node.setAttribute('data-cantor-selected','1');}
   }
 }
 function refresh(){
   list.value=selected||'';size.value=selected?objects.get(selected).state.scale:100;
   const locked=busy||rebuilding||!editing;
   for(const k of ['smaller','larger','original-size'])action(k).disabled=locked||!selected;
   size.disabled=locked||!selected;list.disabled=locked;
   action('undo').disabled=locked||!history.length;
   action('reset').disabled=locked;action('toggle').disabled=busy||rebuilding;
   tag();
 }
 function select(id){selected=objects.has(id)?id:null;refresh();}
 list.onchange=()=>select(list.value);
 gd.on('plotly_afterplot',tag);

 // Apply changes to labels, never to measurements
 async function apply(id,state){
   const obj=objects.get(id),o=obj.original,s=state.scale/100;
   const font=n=>Math.max(1,n*s);
   if(obj.type==='annotation'||obj.type==='arrow'){
     const p='annotations['+obj.index+'].',u={};
     u[p+(obj.type==='arrow'?'ax':'x')]=state.x;
     u[p+(obj.type==='arrow'?'ay':'y')]=state.y;
     u[p+'font.size']=font(o.font);
     if(o.width!==null)u[p+'width']=o.width*s;
     if(o.borderpad!=null)u[p+'borderpad']=o.borderpad*s;
     if(o.borderwidth!=null)u[p+'borderwidth']=o.borderwidth*s;
     u[p+'text']=o.text.replace(/font-size:\s*([\d.]+)px/gi,(_,n)=>'font-size:'+font(Number(n))+'px');
     await Plotly.relayout(gd,u);
   }else if(obj.type==='text'){
     await Plotly.restyle(gd,{'x':[[state.x]],'y':[[state.y]],'textfont.size':font(o.font)},[obj.index]);
   }else{
     const u={'marker.colorbar.x':state.x,'marker.colorbar.y':state.y,
       'marker.colorbar.tickfont.size':font(o.font),
       'marker.colorbar.len':o.lenmode==='fraction'?Math.min(1,o.len*s):o.len*s,
       'marker.colorbar.thickness':o.thicknessmode==='fraction'?Math.min(1,o.thickness*s):o.thickness*s};
     if(o.title!=null)u['marker.colorbar.title.font.size']=font(o.title);
     await Plotly.restyle(gd,u,[obj.index]);
   }
   obj.state={...state};
 }
 async function change(id,next,remember=true){
   if(busy||rebuilding||!objects.has(id))return;
   const before={...objects.get(id).state};
   if(before.x===next.x&&before.y===next.y&&before.scale===next.scale)return;
   busy=true;refresh();
   try{
     await apply(id,next);if(remember)history.push([id,before]);
     hint.textContent=objects.get(id).label+' updated.';
   }catch(e){try{await apply(id,before)}catch(_){}hint.textContent='Layout update failed: '+e.message;}
   finally{busy=false;refresh();}
 }
 function resize(v){
   if(!editing||busy||rebuilding||!selected)return;
   const n=Math.max(25,Math.min(200,Number(v)||100));size.value=n;
   change(selected,{...objects.get(selected).state,scale:n});
 }
 size.onchange=()=>resize(size.value);
 action('smaller').onclick=()=>resize(objects.get(selected).state.scale-5);
 action('larger').onclick=()=>resize(objects.get(selected).state.scale+5);
 action('original-size').onclick=()=>resize(100);
 action('toggle').onclick=()=>{
   editing=!editing;gd.classList.toggle('cantor-editing',editing);
   control('controls').hidden=!editing;
   action('toggle').textContent=editing?'Finish editing':'Edit layout';
   hint.textContent=editing?'Click and drag an object, or adjust its size. Data points remain fixed.':'Arrange labels and statistics before export.';
   refresh();
 };
 action('undo').onclick=async()=>{
   if(busy||rebuilding||!history.length)return;
   const [id,old]=history.pop();select(id);await change(id,old,false);
 };
 async function restore(){
   for(const [id,obj] of objects){
     const o=obj.original,s=obj.state;
     if(s.x!==o.x||s.y!==o.y||s.scale!==100)await apply(id,{x:o.x,y:o.y,scale:100});
   }
   history=[];
 }
 action('reset').onclick=async()=>{
   if(busy||rebuilding)return;
   busy=true;refresh();
   try{await restore();hint.textContent='Original layout restored.'}
   catch(e){hint.textContent='Reset failed: '+e.message}
   finally{busy=false;refresh();}
 };

 // SVG drag preview, then update Plotly
 const point=(e,inv)=>new DOMPoint(e.clientX,e.clientY).matrixTransform(inv);
 gd.addEventListener('pointerdown',e=>{
   if(!editing||busy||rebuilding||drag||e.button!==0)return;
   const node=e.target.closest('[data-cantor-editable]');
   if(!node||!gd.contains(node))return;
   const id=node.getAttribute('data-cantor-editable');
   if(!objects.has(id))return;
   const matrix=node.parentNode.getScreenCTM(),root=node.ownerSVGElement.getScreenCTM();
   if(!matrix||!root)return;
   e.preventDefault();e.stopImmediatePropagation();select(id);
   const inv=matrix.inverse(),rootInv=root.inverse();
   drag={id,node,inv,rootInv,start:point(e,inv),rootStart:point(e,rootInv),pointer:e.pointerId,
     before:{...objects.get(id).state},transform:node.getAttribute('transform'),dx:0,dy:0};
   gd.setPointerCapture(e.pointerId);
 },true);
 gd.addEventListener('pointermove',e=>{
   if(!drag||drag.pointer!==e.pointerId)return;
   e.preventDefault();e.stopImmediatePropagation();
   const p=point(e,drag.inv),q=point(e,drag.rootInv);
   drag.dx=q.x-drag.rootStart.x;drag.dy=q.y-drag.rootStart.y;
   drag.node.setAttribute('transform','translate('+(p.x-drag.start.x)+' '+(p.y-drag.start.y)+') '+(drag.transform||''));
 },true);
 function axisDelta(ref,axis,delta){
   const fl=gd._fullLayout;
   if(ref==='paper')return delta/(axis==='x'?fl._size.w:fl._size.h);
   const a=fl[axis+'axis'+String(ref||axis).slice(1)];
   return a?delta*(a.range[1]-a.range[0])/a._length:0;
 }
 function endDrag(e,cancel=false){
   if(!drag||drag.pointer!==e.pointerId)return;
   e.preventDefault();e.stopImmediatePropagation();const d=drag;drag=null;
   if(d.transform===null)d.node.removeAttribute('transform');else d.node.setAttribute('transform',d.transform);
   if(gd.hasPointerCapture(e.pointerId))gd.releasePointerCapture(e.pointerId);
   if(cancel||Math.abs(d.dx)+Math.abs(d.dy)<2)return;
   const obj=objects.get(d.id);let x=d.before.x,y=d.before.y;
   if(obj.type==='arrow'){x+=d.dx;y+=d.dy;}
   else if(obj.type==='colorbar'){x+=axisDelta('paper','x',d.dx);y+=axisDelta('paper','y',-d.dy);}
   else{x+=axisDelta(obj.xref,'x',d.dx);y+=axisDelta(obj.yref,'y',-d.dy);}
   change(d.id,{...d.before,x,y});
 }
 gd.addEventListener('pointerup',e=>endDrag(e),true);
 gd.addEventListener('pointercancel',e=>endDrag(e,true),true);
 gd.addEventListener('click',e=>{
   if(editing&&e.target.closest('[data-cantor-editable]')){e.preventDefault();e.stopImmediatePropagation();}
 },true);

 // Clear edits before rebuilding an inset
 gd._cantorEditor={
   beforeInset:async()=>{
     while(busy)await new Promise(r=>setTimeout(r,25));
     rebuilding=true;refresh();
     try{await restore()}catch(e){hint.textContent='Layout reset failed: '+e.message;}
   },
   afterInset:()=>{
     rebuilding=false;collect();
     hint.textContent='Inset updated. Layout edits can now be made.';
   }
 };
 const png=exportPanel.querySelector('[data-action="png"]');
 const status=exportPanel.querySelector('[data-role="status"]');
 png.onclick=async()=>{
   if(busy||rebuilding||drag){status.textContent='Finish the layout update first.';return;}
   png.disabled=true;status.textContent='Preparing PNG…';
   try{
     await Plotly.downloadImage(gd,{format:'png',filename:'cantor_grid_edited',
       width:gd._fullLayout.width,height:gd._fullLayout.height,
       scale:Number(exportPanel.querySelector('[data-role="resolution"]').value)});
     status.textContent='';
   }catch(e){status.textContent='PNG export failed: '+e.message;}
   finally{png.disabled=false;}
 };
 collect();
})();
"""

if not show_zoom_inset and not enable_layout_editor:
    st.plotly_chart(fig, use_container_width=True)
elif not show_zoom_inset:
    html = fig.to_html(full_html=False, include_plotlyjs=True, post_script=layout_editor_js,
                       config=dict(responsive=True, displaylogo=False))
    html = '<style>body{margin:0} .plotly-graph-div{width:100%!important}</style>' + html
    components.html(html, height=int(PLOT_HEIGHT)+180, scrolling=True)
    st.caption("Use Download edited PNG above to export layout changes.")
else:
    c1, c2, c3 = st.columns(3)
    inset_width = c1.slider("Inset width (%)", 15, 50, 38)
    inset_height = c2.slider("Inset height (%)", 15, 50, 38)
    inset_connections = c3.checkbox("Show connecting lines", value=True)
    st.caption("Use Draw rectangle in the toolbar and drag over a region. Draw again to replace it. Reset inset removes it. Use Download PNG with inset for export.")
    inset_options = json.dumps(dict(width=inset_width/100, height=inset_height/100,
                                    connections=inset_connections, legendRight=legend_x1,
                                    abTicks=AB_GRID_TICKS, gridName=REFERENCE_GRID_NAME,
                                    exportWidth=int(PLOT_WIDTH), exportHeight=int(PLOT_HEIGHT)))
    inset_js = r"""
(function() {
 const gd = document.getElementById('{plot_id}');
 const opt = __OPTIONS__;
 const baseShapes = JSON.parse(JSON.stringify(gd.layout.shapes || []));
 const baseData = gd.data.map(t=>t.meta==="subgroup_abbreviation" ? {...t,x:Array.from(t.x),y:Array.from(t.y),textfont:{...t.textfont}} : t);
 const baseAnnotations = JSON.parse(JSON.stringify(gd.layout.annotations || []));
 const baseCount = baseData.length;
 const xr = gd.layout.xaxis.range.slice(), yr = gd.layout.yaxis.range.slice();
 let busy = false;
 let current = null;
 const bar = document.createElement('div');
 bar.style.cssText = 'display:flex;gap:12px;padding:5px;font:14px Arial';
 gd.parentNode.insertBefore(bar, gd);
 function button(label, fn) { const b=document.createElement('button'); b.textContent=label; b.onclick=fn; bar.appendChild(b); }
 button('Draw rectangle', () => Plotly.relayout(gd,{dragmode:'drawrect'}));
 button('Reset inset', () => render(null));
 button('Download PNG with inset', () => Plotly.downloadImage(gd,{format:'png',filename:'cantor_grid_inset',width:gd._fullLayout.width,height:gd._fullLayout.height,scale:2}));
 function intersects(t,r) {
   if (!t.x || !t.y || !t.x.length || !t.y.length) return false;
   // Colorbar-only traces have no finite coordinates; sample halos must be copied.
   const xs=Array.from(t.x).filter(Number.isFinite), ys=Array.from(t.y).filter(Number.isFinite);
   return xs.length && ys.length && Math.max(...xs)>=r.x0 && Math.min(...xs)<=r.x1 && Math.max(...ys)>=r.y0 && Math.min(...ys)<=r.y1;
 }
 function paperX(x){return (x-xr[0])/(xr[1]-xr[0]);}
 function paperY(y){return (y-yr[0])/(yr[1]-yr[0]);}
 // Recalculate labels in actual display pixels whenever an inset is drawn.
 const canvas=document.createElement('canvas'), ctx=canvas.getContext('2d');
 function positionLabels(r,left,right,bottom,top){
   const sz=gd._fullLayout._size, W=sz.w,H=sz.h;
   const inset=[left*W,(1-top)*H,right*W,(1-bottom)*H];
   const fixed=baseAnnotations.filter(a=>!(a.showarrow&&a.xref==='x'&&a.yref==='y'));
   const samples=baseAnnotations.filter(a=>a.showarrow&&a.xref==='x'&&a.yref==='y');
   const legend=gd.querySelector('.annotation[data-index="'+(baseAnnotations.length-1)+'"]');
   const plotRect=gd.getBoundingClientRect();
   const blocked=[inset.map((v,i)=>v+(i<2?-8:8))];
   if(legend){const q=legend.getBoundingClientRect();blocked.push([q.left-plotRect.left-sz.l-5,q.top-plotRect.top-sz.t-5,q.right-plotRect.left-sz.l+5,q.bottom-plotRect.top-sz.t+5]);}
   const inside=a=>a.x>=r.x0&&a.x<=r.x1&&a.y>=r.y0&&a.y<=r.y1;
   const main=a=>[paperX(a.x)*W,(1-paperY(a.y))*H];
   const zoom=a=>[inset[0]+(a.x-r.x0)/(r.x1-r.x0)*(inset[2]-inset[0]),inset[3]-(a.y-r.y0)/(r.y1-r.y0)*(inset[3]-inset[1])];
   const area=(a,b)=>Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
   function crosses(p,q,b){let lo=0,hi=1;for(let i=0;i<2;i++){let d=q[i]-p[i];if(Math.abs(d)<1e-9){if(p[i]<b[i]||p[i]>b[i+2])return false;}else{let u=(b[i]-p[i])/d,v=(b[i+2]-p[i])/d;lo=Math.max(lo,Math.min(u,v));hi=Math.min(hi,Math.max(u,v));if(lo>hi)return false;}}return true;}
   function arrange(items,project,bounds,obstacles,axis){
     const pts=items.map(project), placed=[], arrows=[], out=[];
     const order=items.map((a,i)=>i).sort((i,j)=>String(items[j].text).length-String(items[i].text).length);
     for(const i of order){const a=items[i],p=pts[i];
       if(obstacles.some(b=>p[0]>=b[0]&&p[0]<=b[2]&&p[1]>=b[1]&&p[1]<=b[3]))continue;
       const fs=a.font?.size||14;ctx.font=fs+'px Arial';
       const el=document.createElement('textarea');el.innerHTML=a.text;
       const w=ctx.measureText(el.value).width+12,h=fs*1.5+8;
       const length=Math.max(15,Math.abs(a.ax||a.ay||30));let best=null;
       for(const scale of [0.65,1,1.35,1.8,2.4,3.2,4.5])for(let k=0;k<16;k++){
         const angle=k*Math.PI/8,dx=Math.cos(angle),dy=Math.sin(angle);
         const ax=dx*length*scale,ay=dy*length*scale;
         const anchor=dx>0.25?'left':dx<-.25?'right':'center';
         const cx=p[0]+ax+(anchor==='left'?w/2:anchor==='right'?-w/2:0),cy=p[1]+ay;
         const b=[cx-w/2,cy-h/2,cx+w/2,cy+h/2],q=[p[0]+ax,p[1]+ay];
         if(b[0]<bounds[0]+3||b[1]<bounds[1]+3||b[2]>bounds[2]-3||b[3]>bounds[3]-3)continue;
         if(obstacles.some(o=>area(b,o)>0||crosses(p,q,o)))continue;
         let score=scale*10+Math.abs(scale-1)*15;
         for(const o of placed)score+=area(b,o)*100+(crosses(p,q,o)?5000:0);
         for(const v of pts)if(v!==p&&v[0]>=b[0]-7&&v[0]<=b[2]+7&&v[1]>=b[1]-7&&v[1]<=b[3]+7)score+=100000;
         for(const line of arrows)if(crosses(line[0],line[1],b))score+=5000;
         if(!best||score<best.score)best={score,b,q,ax,ay,anchor};
       }
       // If no safe location exists, keep the marker visible and omit its label.
       if(!best)continue;
       placed.push(best.b);arrows.push([p,best.q]);out.push({...a,xref:axis==='main'?'x':'x2',yref:axis==='main'?'y':'y2',ax:best.ax,ay:best.ay,xanchor:best.anchor,yanchor:'middle'});
     }return out;
   }
   return fixed.concat(arrange(samples,main,[0,0,W,H],blocked,'main'),arrange(samples.filter(inside),zoom,inset,[],'zoom'));
 }
 // Clip overview reference lines around the inset footprint, expressed
 // in main-axis coordinates. Build a separate, stronger inset grid.
 function referenceShapes(r,left,right,bottom,top){
   const X=p=>xr[0]+p*(xr[1]-xr[0]);
   const Y=p=>yr[0]+p*(yr[1]-yr[0]);
   const ix0=X(left),ix1=X(right),iy0=Y(bottom),iy1=Y(top);
   const out=[];
   const insetLine={color:'rgba(0,0,0,0.40)',width:1.7,dash:'dash'};
   for(const sh of baseShapes){
     if(sh.name!==opt.gridName){out.push(sh);continue;}
     const horizontal=sh.y0===sh.y1;
     const variable=horizontal?'x':'y';
     const lo=sh[variable+'0'],hi=sh[variable+'1'];
     const cut=horizontal?[ix0,ix1]:[iy0,iy1];
     const fixed=horizontal?sh.y0:sh.x0;
     const span=horizontal?[iy0,iy1]:[ix0,ix1];
     if(fixed>=span[0]&&fixed<=span[1]){
       for(const [a,b] of [[lo,Math.min(hi,cut[0])],[Math.max(lo,cut[1]),hi]]){
         if(b>a)out.push({...sh,[variable+'0']:a,[variable+'1']:b});
       }
     }else out.push(sh);
     // Rebuild from the original, uncut line positions, not the
     // overview fragments. Restrict every line to the selected region.
     if(horizontal && fixed>r.y0 && fixed<r.y1){
       out.push({...sh,xref:'x2',yref:'y2',x0:r.x0,x1:r.x1,line:insetLine});
     }else if(!horizontal && fixed>r.x0 && fixed<r.x1){
       out.push({...sh,xref:'x2',yref:'y2',y0:r.y0,y1:r.y1,line:insetLine});
     }
   }
   return out;
 }
 async function render(r) {
   if(busy) return; busy=true;
   try {
     if(gd._cantorEditor) await gd._cantorEditor.beforeInset();
     if(gd.data.length>baseCount) await Plotly.deleteTraces(gd,Array.from({length:gd.data.length-baseCount},(_,i)=>baseCount+i));
     current=r;
     if(!r){await Plotly.relayout(gd,{shapes:baseShapes,annotations:baseAnnotations,xaxis2:null,yaxis2:null,dragmode:'drawrect'});return;}
     const left=Math.min(0.94-opt.width,Math.max(0.30,opt.legendRight+0.035));
     const right=left+opt.width, top=0.94, bottom=top-opt.height;
     const shapes=referenceShapes(r,left,right,bottom,top);
     const line={color:'#333333',width:1.5};
     shapes.push({type:'rect',xref:'x',yref:'y',...r,line:{color:'black',width:3.5},fillcolor:'rgba(0,0,0,0)',editable:false});
     if(opt.connections){
       shapes.push({type:'line',xref:'paper',yref:'paper',x0:paperX(r.x0),y0:paperY(r.y1),x1:left,y1:bottom,line});
       shapes.push({type:'line',xref:'paper',yref:'paper',x0:paperX(r.x1),y0:paperY(r.y1),x1:right,y1:bottom,line});
     }
     // Use the real AB centres for inset ticks. Thin labels only when
     // necessary for readability; all grid lines remain visible.
     const allTicks=opt.abTicks.filter(v=>v[0]>=r.x0&&v[0]<=r.x1);
     const maxLabels=Math.max(2,Math.floor(gd._fullLayout._size.w*opt.width/45));
     const stride=Math.max(1,Math.ceil(allTicks.length/maxLabels));
     const ticks=allTicks.filter((v,i)=>i%stride===0);
     const annotations=positionLabels(r,left,right,bottom,top);
     await Plotly.relayout(gd,{shapes,annotations,xaxis2:{domain:[left,right],range:[r.x0,r.x1],anchor:'y2',fixedrange:true,showgrid:false,zeroline:false,showline:true,mirror:true,linecolor:'black',linewidth:3,tickvals:ticks.map(v=>v[0]),ticktext:ticks.map(v=>v[1]),tickfont:{size:17},ticks:'outside'},yaxis2:{domain:[bottom,top],range:[r.y0,r.y1],anchor:'x2',fixedrange:true,tick0:0,dtick:5,showgrid:false,zeroline:false,showline:true,mirror:true,linecolor:'black',linewidth:3,tickfont:{size:11},ticks:'outside'},dragmode:'drawrect'});
     const copies=[{type:'scatter',mode:'none',x:[r.x0,r.x1,r.x1,r.x0,r.x0],y:[r.y0,r.y0,r.y1,r.y1,r.y0],fill:'toself',fillcolor:'white',hoverinfo:'skip',showlegend:false,xaxis:'x2',yaxis:'y2'}];
     for(const t of baseData){if(t.meta!=="observation_marker" && !intersects(t,r))continue;const c={...t,xaxis:'x2',yaxis:'y2',showlegend:false};delete c.uid; if(c.marker)c.marker={...c.marker,showscale:false}; copies.push(c);}
     await Plotly.addTraces(gd,copies);
   } finally {
     busy=false;
     if(gd._cantorEditor) gd._cantorEditor.afterInset();
   }
 }
 gd.on('plotly_relayout',function(e){
   if(busy)return;
   if(!Object.keys(e).some(k=>k==='shapes'||k.startsWith('shapes[')))return;
   const ss=gd.layout.shapes||[];
   const sh=Array.from(ss).reverse().find(s=>s.type==='rect'&&s.editable!==false&&(!s.xref||s.xref==='x')&&(!s.yref||s.yref==='y'));
   if(!sh)return;
   const r={x0:Math.min(+sh.x0,+sh.x1),x1:Math.max(+sh.x0,+sh.x1),y0:Math.min(+sh.y0,+sh.y1),y1:Math.max(+sh.y0,+sh.y1)};
   if(r.x1-r.x0>0.01&&r.y1-r.y0>0.01)render(r);
 });
})();
""".replace("__OPTIONS__", inset_options)
    fig.update_layout(dragmode="drawrect", newshape=dict(line=dict(color="black", width=3.5), fillcolor="rgba(0,0,0,0)"))
    browser_scripts = inset_js + ("\n" + layout_editor_js if enable_layout_editor else "")
    html = fig.to_html(full_html=False, include_plotlyjs=True, post_script=browser_scripts,
                       config=dict(responsive=True, displaylogo=False, modeBarButtonsToAdd=["drawrect", "eraseshape"]))
    # Fit the original figure to the iframe width while preserving its aspect ratio.
    html = '<style>body{margin:0} .plotly-graph-div{width:100%!important}</style>' + html
    components.html(html, height=int(PLOT_HEIGHT)+(240 if enable_layout_editor else 65), scrolling=True)
    if enable_layout_editor:
        st.caption("Draw the inset first, then edit the layout. Redrawing or resetting the inset restores the original layout. Use Download edited PNG above to include the changes and inset.")
    else:
        st.caption("The regular PNG download below exports the overview only. Use the browser button above to include the inset.")



# ========================================================
# Export figure — same dimensions as the displayed figure
# ========================================================

st.subheader("Export figure")

def export_overview_png(figure, width, height):
    # Same export engine, dimensions and scale as the original.
    return figure.to_image(format="png", width=width, height=height, scale=2)


try:
    # Since Streamlit 1.52 the download data can be generated on demand.
    # Bind this run's figure and dimensions, not mutable global variables.
    streamlit_version = tuple(int(part) for part in package_version("streamlit").split(".")[:2])
    if streamlit_version >= (1, 52):
        png_data = partial(export_overview_png, fig, PLOT_WIDTH, PLOT_HEIGHT)
    else:
        # Backwards compatibility for older installations.
        png_data = export_overview_png(fig, PLOT_WIDTH, PLOT_HEIGHT)
    st.download_button(
        label="Download PNG",
        data=png_data,
        file_name="cantor_grid.png",
        mime="image/png",
        on_click="ignore" if streamlit_version >= (1, 52) else None,
    )
except Exception as exc:
    st.warning(
        "Figure export is currently unavailable. "
        "For PNG export, make sure Kaleido is installed. "
        f"Details: {exc}"
    )


# ========================================================
# Export detailed compositional subgroup overlap statistics
# ========================================================
st.subheader("Export subgroup overlap statistics")
st.caption(
    "Overlap is calculated from exact shared integer compositions generated from "
    "the subgroup ranges, not from plot areas or measured sample frequencies. "
    "Higher-order intersections are inclusive: their shared compositions also count in the corresponding lower-order intersections. "
    "The analysis uses the same composition domain as the diagram (1 <= A+B <= 99)."
)


def build_overlap_excel(subgroups, overlap_rows, labels):
    sets = subgroup_composition_sets(subgroups)
    pair_rows, multi_rows, slice_rows = [], [], []
    pair_shared = set()
    involved = set()
    for item in overlap_rows:
        names = item["Names"]
        shared = set.intersection(*(sets[name] for name in names))
        order = len(names)
        record = {f"Group {i+1}": name for i, name in enumerate(names)}
        record["Shared compositions"] = len(shared)
        for i, name in enumerate(names, 1):
            record[f"Group {i} total compositions"] = len(sets[name])
            record[f"Group {i} overlap (%)"] = item["Percentages"][name]
        if order == 2:
            pair_rows.append(record)
            pair_shared.update(shared)
            involved.update(names)
        else:
            multi_rows.append({"Intersection order": order, **record})
        by_ab = {}
        for comp in shared:
            by_ab.setdefault(comp[0]+comp[1], []).append(comp)
        for ab, comps in sorted(by_ab.items(), reverse=True):
            row = {"Intersection order": order, "Groups": " | ".join(names),
                   f"{labels[0]} + {labels[1]} (%)": ab,
                   f"{labels[2]} + {labels[3]} (%)": 100-ab,
                   "Shared compositions": len(comps)}
            for i, label in enumerate(labels):
                row[f"{label} min (%)"] = min(c[i] for c in comps)
                row[f"{label} max (%)"] = max(c[i] for c in comps)
            slice_rows.append(row)
    n = len(sets)
    possible = n*(n-1)//2
    max_order = max((item["Order"] for item in overlap_rows), default=0)
    order_counts = {}
    for item in overlap_rows:
        order_counts[item["Order"]] = order_counts.get(item["Order"], 0) + 1
    overview = pd.DataFrame([
        ("Valid subgroups", n),
        ("Subgroups involved in overlaps", len(involved)),
        ("Overlapping pairs", len(pair_rows)),
        ("Higher-order intersections (3+)", len(multi_rows)),
        ("Maximum intersection order", max_order),
        *[(f"Overlapping {k}-way combinations", order_counts.get(k, 0))
          for k in range(3, max_order + 1)],
        ("Possible subgroup pairs", possible),
        ("Percentage of possible pairs overlapping (%)", 100*len(pair_rows)/possible if possible else 0),
        ("Unique compositions shared by at least two subgroups", len(pair_shared)),
    ], columns=["Metric", "Value"])
    groups = pd.DataFrame([
        {"Subgroup": name, "Valid integer compositions": len(comps),
         "AB slices": len({c[0]+c[1] for c in comps}),
         "Overlapping other subgroups": sum(name in item["Names"] for item in overlap_rows if item["Order"] == 2)}
        for name, comps in sets.items()
    ], columns=["Subgroup", "Valid integer compositions", "AB slices", "Overlapping other subgroups"])
    def overlap_columns(order):
        return ([f"Group {i}" for i in range(1, order+1)] + ["Shared compositions"] +
                [col for i in range(1, order+1) for col in (f"Group {i} total compositions", f"Group {i} overlap (%)")])
    slice_columns = ["Intersection order", "Groups", f"{labels[0]} + {labels[1]} (%)",
                     f"{labels[2]} + {labels[3]} (%)", "Shared compositions"] + [
                         f"{label} {bound} (%)" for label in labels for bound in ("min", "max")]
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet, frame in [
            ("Overview", overview),
            ("Subgroup compositions", groups),
            ("Pairwise overlaps", pd.DataFrame(pair_rows, columns=overlap_columns(2))),
            ("Multi-way overlaps", pd.DataFrame(multi_rows, columns=["Intersection order"] + overlap_columns(max(3, max_order)))),
            ("Overlaps by AB slice", pd.DataFrame(slice_rows, columns=slice_columns)),
        ]:
            frame.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            from openpyxl.styles import Font, PatternFill
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="244568")
            for col in ws.columns:
                cells = list(col)
                if cells:
                    from openpyxl.utils import get_column_letter
                    width = min(65, max(14, max(len(str(c.value or "")) for c in cells) + 2))
                    ws.column_dimensions[get_column_letter(cells[0].column)].width = width
    return output.getvalue()

try:
    overlap_xlsx = memo_current(
        "overlap_excel", (subgroup_key, tuple(labels)),
        lambda: build_overlap_excel(generated_subgroups, subgroup_field_overlaps, labels)
    )
    st.download_button(
        "Download overlap statistics (Excel)",
        data=overlap_xlsx,
        file_name="cantor_grid_overlap_statistics.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
except Exception as exc:
    st.error(f"Overlap statistics export unavailable: {exc}")


if has_samples:
    # ========================================================
    # Statistical classification output
    # ========================================================
    st.subheader("Distance-based subgroup classification")

    st.caption(
        f"Classification -> {classification_distance_title}. "
        f"{classification_method_note}. Each sample is assigned to the subgroup "
        "with the smallest selected multivariate distance. For Mahalanobis, deviations "
        "from each subgroup centroid are scaled by that subgroup's component-wise standard deviations."
    )

    if not summary_df.empty:
        st.dataframe(summary_df, use_container_width=False)

    if subgroup_means:
        stats_rows = []
        for sg_name in subgroup_means:
            mu = subgroup_means[sg_name]
            sigma = subgroup_sigmas[sg_name]

            stats_rows.append({
                "Subgroup": sg_name,
                f"{labels[0]} mean": round(float(mu[0]), 2),
                f"{labels[0]} SD": round(float(sigma[0]), 2),
                f"{labels[1]} mean": round(float(mu[1]), 2),
                f"{labels[1]} SD": round(float(sigma[1]), 2),
                f"{labels[2]} mean": round(float(mu[2]), 2),
                f"{labels[2]} SD": round(float(sigma[2]), 2),
                f"{labels[3]} mean": round(float(mu[3]), 2),
                f"{labels[3]} SD": round(float(sigma[3]), 2),
            })

        with st.expander("Show subgroup centroid components and standard deviations"):
            st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)

    st.subheader("Normalized uploaded data")
    display_df = df[
        [
            "Locality", "A", "B", "C", "D",
            "Subgroup", classification_distance_column, "Inside_Range_Field"
        ]
    ].rename(
        columns={
            "A": labels[0],
            "B": labels[1],
            "C": labels[2],
            "D": labels[3],
            classification_distance_column: classification_distance_title
        }
    )
    st.dataframe(display_df, use_container_width=False)

else:
    st.caption(
        "No sample points selected. The plot shows the Cantor grid and subgroup fields only."
    )
