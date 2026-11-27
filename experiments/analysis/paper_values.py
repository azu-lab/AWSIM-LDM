#!/usr/bin/env python3

import argparse
import csv
import pathlib
import re
import subprocess
import tempfile

WS_RAGE = pathlib.Path(__file__).resolve().parents[2]
PAPER_PDF = WS_RAGE / "SIM-LDM_Local Dynamic Map Generation Framework using Autonomous Driving Simulator.pdf"

RED = "rgb(100%,0%,0%)"
GRAY = "rgb(68.943787%,68.943787%,68.943787%)"
BLUE = "rgb(52.929688%,80.859375%,92.1875%)"
BLACK = "rgb(0%,0%,0%)"

FIGURES = {
    "fig5": {"page": 4, "x": (0, 300), "y": (30, 240), "ticks": [0, 1, 2, 3, 4, 5, 6],
             "vehicles": [10, 20, 40, 80, 160]},
    "fig6": {"page": 4, "x": (0, 300), "y": (240, 440), "ticks": [0, 20, 40, 60, 80, 100],
             "vehicles": [10, 20, 40, 80, 160]},
    "fig8": {"page": 5, "x": (0, 300), "y": (30, 245), "ticks": [5, 10, 15, 20, 25, 30],
             "vehicles": [10, 20, 40, 80, 160]},
    "fig9": {"page": 5, "x": (300, 700), "y": (30, 245), "ticks": [0, 20, 40, 60, 80, 100, 120],
             "vehicles": [20, 40, 60, 80, 100, 120, 140, 160]},
}
PATH_RE = re.compile(r'<path style="([^"]*)" d="([^"]*)"(?: transform="matrix\(([^)]*)\)")?')


def svg_paths(pdf: pathlib.Path, page: int) -> list[tuple[str, str, list[tuple[float, float]]]]:
    with tempfile.TemporaryDirectory() as tmp:
        svg = pathlib.Path(tmp) / "page.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf), str(svg)], check=True)
        text = svg.read_text()
    paths = []
    for style, d, matrix in PATH_RE.findall(text):
        props = dict(kv.split(":", 1) for kv in style.split(";") if ":" in kv)
        a, b, c, dd, e, f = map(float, matrix.split(",")) if matrix else (1, 0, 0, 1, 0, 0)
        nums = list(map(float, re.findall(r"-?\d+\.?\d*", d)))
        points = [(a * nums[i] + c * nums[i + 1] + e, b * nums[i] + dd * nums[i + 1] + f)
                  for i in range(0, len(nums) - 1, 2)]
        paths.append((props.get("stroke", ""), props.get("fill", ""), points))
    return paths


def read_figure(paths, spec: dict) -> tuple[list[dict], float]:
    (x0, x1), (y0, y1) = spec["x"], spec["y"]
    inside = [(s, f, p) for s, f, p in paths if p and all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in p)]
    horizontal = lambda p: len(p) == 2 and abs(p[0][1] - p[1][1]) < 1e-3
    grid_y = sorted({round(p[0][1], 4) for s, f, p in inside if s == GRAY and abs(p[0][1] - p[-1][1]) < 1e-3})
    ticks = sorted(spec["ticks"], reverse=True)
    if len(grid_y) != len(ticks):
        raise ValueError(f"grid lines {grid_y} do not match ticks {ticks}")
    n = len(ticks)
    my, mv = sum(grid_y) / n, sum(ticks) / n
    slope = sum((y - my) * (v - mv) for y, v in zip(grid_y, ticks)) / sum((y - my) ** 2 for y in grid_y)
    intercept = mv - slope * my
    value = lambda y: slope * y + intercept
    residual = max(abs(value(y) - v) for y, v in zip(grid_y, ticks))

    medians = sorted(((p[0][0] + p[1][0]) / 2, value(p[0][1])) for s, f, p in inside if s == RED and horizontal(p))
    boxes = sorted(((min(x for x, _ in p) + max(x for x, _ in p)) / 2, max(x for x, _ in p) - min(x for x, _ in p),
                    sorted(value(y) for _, y in p)) for s, f, p in inside if f == BLUE)
    caps = [((p[0][0] + p[1][0]) / 2, abs(p[1][0] - p[0][0]), value(p[0][1]))
            for s, f, p in inside if s == BLACK and horizontal(p)]
    if not (len(medians) == len(boxes) == len(spec["vehicles"])):
        raise ValueError(f"found {len(medians)} medians and {len(boxes)} boxes for {spec['vehicles']}")
    rows = []
    for vehicles, (xm, median), (_, box_width, box_y) in zip(spec["vehicles"], medians, boxes):
        ends = [v for x, w, v in caps if abs(x - xm) < 1.0 and w < box_width]
        whisker_low = max((v for v in ends if v < box_y[0] - 1e-3), default=None)
        whisker_high = min((v for v in ends if v > box_y[-1] + 1e-3), default=None)
        rows.append({"vehicles": vehicles, "median_ms": round(median, 3), "q1_ms": round(box_y[0], 3),
                     "q3_ms": round(box_y[-1], 3),
                     "whisker_low_ms": round(whisker_low, 3) if whisker_low is not None else "",
                     "whisker_high_ms": round(whisker_high, 3) if whisker_high is not None else ""})
    return rows, residual


def read_paper_values(pdf: pathlib.Path = PAPER_PDF) -> dict[str, dict]:
    pages = {}
    out = {}
    for name, spec in FIGURES.items():
        paths = pages.setdefault(spec["page"], svg_paths(pdf, spec["page"]))
        rows, residual = read_figure(paths, spec)
        out[name] = {"rows": rows, "grid_residual_ms": residual}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=pathlib.Path, default=PAPER_PDF)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    values = read_paper_values(args.pdf)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["figure", "vehicles", "median_ms", "q1_ms", "q3_ms", "whisker_low_ms", "whisker_high_ms",
                         "grid_residual_ms"])
        for name, figure in values.items():
            for row in figure["rows"]:
                writer.writerow([name, *row.values(), f"{figure['grid_residual_ms']:.2e}"])
    for name, figure in values.items():
        print(name, f"grid residual {figure['grid_residual_ms']:.1e} ms")
        for row in figure["rows"]:
            print("  ", row)


if __name__ == "__main__":
    main()
