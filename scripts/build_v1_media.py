#!/usr/bin/env python3
"""Build the v1.0.0 Moderate/Strict film and four task GIFs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import mean

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clear_lewm.fast_profiles import get_fast_profile  # noqa: E402
from clear_lewm.tasks import (  # noqa: E402
    cube_symmetry_angle_deg,
    quaternion_angle_deg,
    wrapped_angle_error,
)
from clear_lewm.topology import TwoRoomGeometry  # noqa: E402

ASSETS = ROOT / "assets" / "v1.0.0"
TWOROOM_RESULT = (
    ROOT / "results" / "v1.0.0" / "runs" / "official-tworoom-strict-42.json"
)
SUMMARY = ROOT / "results" / "v1.0.0" / "summary.json"
TASKS = ("pusht", "cube", "reacher", "tworoom")
LABELS = {
    "pusht": "PushT",
    "cube": "Cube",
    "reacher": "Reacher",
    "tworoom": "TwoRoom",
}
DOMAINS = {
    "pusht": "FULL GOAL  /  T-ONLY POSE",
    "cube": "POSITION  /  SYMMETRIC POSE",
    "reacher": "JOINT STATE  /  ENDPOINT",
    "tworoom": "FIXED PHYSICS  /  LEGAL ROUTE",
}
COLORS = {
    "pusht": "#25B6A2",
    "cube": "#F26B5E",
    "reacher": "#E5B94F",
    "tworoom": "#65AE6E",
}
ISSUES = {
    "pusht": "Moderate preserves LeWM; Strict isolates T-block completion.",
    "cube": "Moderate follows OGBench; Strict measures precise cube pose.",
    "reacher": "Moderate repairs topology; Strict scores the fingertip.",
    "tworoom": "Moderate repairs physics; Strict verifies the complete route.",
}
FIXES = {
    "pusht": "Strict: T position < 10 px and angle < 10 deg for 3 steps.",
    "cube": "Strict: cube <= 3 cm and <= 15 deg over 24 symmetries for 3 steps.",
    "reacher": "Strict: physical fingertip endpoint <= 1 cm for 2 steps.",
    "tworoom": "Strict: swept-disk route, legal crossing, goal side, and < 8 px.",
}

# Planning results reported in Fig. 6 of the LeWM paper. The three labels match
# the audited chart so the film can compare protocols without changing models.
PAPER_BENCHMARK = {
    "PushT": {
        "Official LeWM": 96.0,
        "DINOv2 No-Proprio": 74.0,
        "GCBC Joint": 75.0,
    },
    "Cube": {
        "Official LeWM": 74.0,
        "DINOv2 No-Proprio": 86.0,
        "GCBC Joint": 84.0,
    },
    "TwoRoom": {
        "Official LeWM": 87.0,
        "DINOv2 No-Proprio": 100.0,
        "GCBC Joint": 100.0,
    },
}
PAPER_MODEL_COLORS = {
    "Official LeWM": "#E85F52",
    "DINOv2 No-Proprio": "#416FBD",
    "GCBC Joint": "#8DB5DF",
}


def matched_benchmark() -> dict:
    model_labels = {
        "official": "Official LeWM",
        "dinov2-no-proprio-lewm": "DINOv2 No-Proprio",
        "gcbc-joint-lewm": "GCBC Joint",
    }
    benchmark = {
        mode: {LABELS[task]: {} for task in ("pusht", "cube", "tworoom")}
        for mode in ("moderate", "strict")
    }
    for row in json.loads(SUMMARY.read_text()):
        if row["task"] == "reacher" or row["model"] not in model_labels:
            continue
        benchmark[row["mode"]][LABELS[row["task"]]][model_labels[row["model"]]] = float(
            row["success_mean_percent"]
        )
    return benchmark


VIDEO_WIDTH, VIDEO_HEIGHT = 1920, 1080
INK = "#101828"
MUTED = "#667085"
RED = "#D94747"
RED_BG = "#FBE9E7"
GREEN = "#12866F"
GREEN_BG = "#E4F5F0"
BLUE = "#257DB2"
BLUE_BG = "#E8F2FA"
PURPLE = "#B45CFF"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size=size)


F = {
    "task": font(42, True),
    "title": font(31, True),
    "h2": font(26, True),
    "body": font(21),
    "body_bold": font(21, True),
    "small": font(16),
    "small_bold": font(16, True),
    "metric": font(31, True),
}


def rounded(draw, box, fill, outline=None, width=1, radius=10) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def centered(draw, center, text, text_font, fill=INK) -> None:
    bounds = draw.textbbox((0, 0), text, font=text_font)
    draw.text(
        (
            center[0] - (bounds[2] - bounds[0]) / 2,
            center[1] - (bounds[3] - bounds[1]) / 2,
        ),
        text,
        font=text_font,
        fill=fill,
    )


def fit_text(
    draw,
    position,
    text,
    max_width,
    fill,
    base_size=18,
    bold=False,
    minimum=12,
) -> None:
    size = base_size
    text_font = font(size, bold)
    while size > minimum and draw.textlength(text, font=text_font) > max_width:
        size -= 1
        text_font = font(size, bold)
    draw.text(position, text, font=text_font, fill=fill)


def wrap_lines(draw, text: str, text_font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if not current or draw.textlength(candidate, font=text_font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_wrapped(
    draw,
    position,
    text,
    max_width,
    text_font,
    fill,
    line_gap=6,
    max_lines=3,
) -> None:
    lines = wrap_lines(draw, text, text_font, max_width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while draw.textlength(lines[-1] + "...", font=text_font) > max_width:
            lines[-1] = lines[-1].rsplit(" ", 1)[0]
        lines[-1] += "..."
    line_height = draw.textbbox((0, 0), "Ag", font=text_font)[3]
    for index, line in enumerate(lines):
        draw.text(
            (position[0], position[1] + index * (line_height + line_gap)),
            line,
            font=text_font,
            fill=fill,
        )


def load_episode_data(
    path: Path,
    episode_index: int,
    count: int,
    keys: tuple[str, ...],
) -> dict[str, np.ndarray | list[Image.Image]]:
    with h5py.File(path, "r") as dataset:
        if "ep_offset" in dataset and "ep_len" in dataset:
            index = min(episode_index, len(dataset["ep_offset"]) - 1)
            start = int(dataset["ep_offset"][index])
            end = start + int(dataset["ep_len"][index])
        else:
            steps = np.asarray(dataset["step_idx"])
            starts = np.flatnonzero(steps == 0)
            index = min(episode_index, len(starts) - 1)
            start = int(starts[index])
            end = int(starts[index + 1]) if index + 1 < len(starts) else len(steps)
        offsets = np.linspace(0, max(end - start - 1, 0), count).astype(int)
        payload = {key: np.asarray(dataset[key][start:end])[offsets] for key in keys}
        pixels = np.asarray(dataset["pixels"][start:end])[offsets]
    payload["frames"] = [Image.fromarray(frame).convert("RGB") for frame in pixels]
    return payload


def synchronized_metric_trace(
    task: str, payload: dict[str, np.ndarray | list[Image.Image]]
) -> dict:
    if task == "pusht":
        states = np.asarray(payload["state"], dtype=np.float64)
        goal = states[-1]
        agent = np.linalg.norm(states[:, :2] - goal[None, :2], axis=1)
        combined = np.linalg.norm(states[:, :4] - goal[None, :4], axis=1)
        block = np.linalg.norm(states[:, 2:4] - goal[None, 2:4], axis=1)
        angle = np.degrees(
            np.abs(
                np.arctan2(
                    np.sin(states[:, 4] - goal[4]),
                    np.cos(states[:, 4] - goal[4]),
                )
            )
        )
        steps = [
            {
                "combined_position_error": float(combined[index]),
                "agent_position_error": float(agent[index]),
                "block_position_error": float(block[index]),
                "block_angle_error_deg": float(angle[index]),
            }
            for index in range(len(states))
        ]
        strict = np.maximum(block / 10.0, angle / 10.0)
        moderate = np.maximum(combined / 20.0, angle / 20.0)
        contrast = np.flatnonzero((moderate < 1.0) & (strict >= 1.0))
    elif task == "cube":
        position = np.asarray(payload["privileged_block_0_pos"], dtype=np.float64)
        target_position = np.asarray(
            payload["privileged_target_block_pos"], dtype=np.float64
        )
        quaternion = np.asarray(payload["privileged_block_0_quat"], dtype=np.float64)
        yaw = np.asarray(
            payload["privileged_target_block_yaw"], dtype=np.float64
        ).reshape(-1)
        zeros = np.zeros_like(yaw)
        target_quaternion = np.stack(
            (np.cos(yaw / 2), zeros, zeros, np.sin(yaw / 2)), axis=-1
        )
        position_error = np.linalg.norm(position - target_position, axis=1)
        raw_error = quaternion_angle_deg(quaternion, target_quaternion)
        symmetry_error = cube_symmetry_angle_deg(quaternion, target_quaternion)
        steps = [
            {
                "position_error_m": float(position_error[index]),
                "raw_orientation_error_deg": float(raw_error[index]),
                "symmetry_orientation_error_deg": float(symmetry_error[index]),
            }
            for index in range(len(position))
        ]
        contrast = np.flatnonzero(
            (position_error <= 0.04)
            & ((position_error > 0.03) | (symmetry_error > 15.0))
        )
    elif task == "reacher":
        qpos = np.asarray(payload["qpos"], dtype=np.float64)
        finger_pos = np.asarray(payload["finger_pos"], dtype=np.float64)[..., :2]
        goal = qpos[-1]
        goal_finger = finger_pos[-1]
        raw_per_joint = np.abs(qpos - goal[None])
        periodic_per_joint = wrapped_angle_error(qpos, goal[None])
        raw_error = np.max(raw_per_joint, axis=1)
        moderate_per_joint = raw_per_joint.copy()
        moderate_per_joint[:, 0] = periodic_per_joint[:, 0]
        moderate_error = np.max(moderate_per_joint, axis=1)
        endpoint_error = np.linalg.norm(finger_pos - goal_finger[None], axis=1)
        steps = [
            {
                "max_raw_joint_error_rad": float(raw_error[index]),
                "max_moderate_joint_error_rad": float(moderate_error[index]),
                "endpoint_error_m": float(endpoint_error[index]),
                "joint_1_raw_error_rad": float(raw_per_joint[index, 0]),
                "joint_1_wrapped_error_rad": float(periodic_per_joint[index, 0]),
                "joint_1_current_angle_deg": float(np.degrees(qpos[index, 0])),
                "joint_1_target_angle_deg": float(np.degrees(goal[0])),
            }
            for index in range(len(qpos))
        ]
        contrast = np.asarray([], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported synchronized task: {task}")
    trace = {"steps": steps}
    if len(contrast):
        trace["comparison_end_index"] = int(contrast[-1])
    return trace


def _geometry(record: dict) -> TwoRoomGeometry:
    values = dict(record["geometry"])
    values["doors"] = tuple(tuple(item) for item in values["doors"])
    return TwoRoomGeometry(**values)


def _map_point(point, box, image_size: float) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    return (
        x0 + float(point[0]) / image_size * (x1 - x0),
        y0 + float(point[1]) / image_size * (y1 - y0),
    )


def _path_prefix(record: dict, progress: float) -> np.ndarray:
    positions = np.asarray(record["positions"], dtype=np.float64)
    if len(positions) < 2:
        return positions.copy()
    location = np.clip(progress, 0.0, 1.0) * (len(positions) - 1)
    index = min(int(location), len(positions) - 2)
    fraction = location - index
    point = positions[index] * (1 - fraction) + positions[index + 1] * fraction
    return np.concatenate((positions[: index + 1], point[None]), axis=0)


def draw_tworoom_world(
    draw,
    box,
    record: dict,
    progress: float,
    path_color: str,
    invalid_color: str | None = None,
) -> None:
    geom = _geometry(record)
    x0, y0, x1, y1 = box
    rounded(draw, (x0 - 2, y0 - 2, x1 + 2, y1 + 2), "#FFFFFF", "#D4DAE3", 2, 8)
    for rectangle in geom.solid_wall_rectangles():
        low = _map_point((rectangle.xmin, rectangle.ymin), box, geom.image_size)
        high = _map_point((rectangle.xmax, rectangle.ymax), box, geom.image_size)
        draw.rectangle((*low, *high), fill="#242A30")
    low, high = geom.center_bounds
    a = _map_point((low, low), box, geom.image_size)
    b = _map_point((high, high), box, geom.image_size)
    draw.rectangle((*a, *b), outline="#8A949E", width=2)
    wall_low, wall_high = geom.wall_bounds
    for door_low, door_high in geom.clear_door_intervals():
        if geom.normal_axis == 0:
            a = _map_point((wall_low, door_low), box, geom.image_size)
            b = _map_point((wall_high, door_high), box, geom.image_size)
        else:
            a = _map_point((door_low, wall_low), box, geom.image_size)
            b = _map_point((door_high, wall_high), box, geom.image_size)
        draw.rectangle((*a, *b), fill="#CDEFE6", outline=GREEN, width=2)
    goal_x, goal_y = _map_point(record["goal_position"], box, geom.image_size)
    draw.ellipse(
        (goal_x - 11, goal_y - 11, goal_x + 11, goal_y + 11),
        fill="#FFFFFF",
        outline=GREEN,
        width=4,
    )
    draw.line((goal_x - 6, goal_y, goal_x + 6, goal_y), fill=GREEN, width=3)
    draw.line((goal_x, goal_y - 6, goal_x, goal_y + 6), fill=GREEN, width=3)
    points = _path_prefix(record, progress)
    mapped = [_map_point(point, box, geom.image_size) for point in points]
    if len(mapped) > 1:
        draw.line(mapped, fill=path_color, width=5, joint="curve")
    if mapped:
        x, y = mapped[-1]
        scale = (x1 - x0) / geom.image_size
        radius = geom.agent_radius * scale
        outline = invalid_color or path_color
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill="#FFFFFF",
            outline=outline,
            width=4,
        )
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=outline)


def update_task_gif(task: str, results: dict) -> None:
    """Replace changed score glyphs in the archived animation and palette."""
    original = ROOT / "assets" / "task_gifs" / f"{task}_v08.gif"
    output = ASSETS / f"{task}.gif"
    baseline = json.loads((ROOT / "results" / "v0.8" / "summary.json").read_text())
    patches = []
    for row in baseline["rows"]:
        if row["model"] != "official-lewm" or row["task"] != task:
            continue
        mode = row["protocol"]
        old = (row["success_rate_mean_percent"], row["random_rate_mean_percent"])
        layers = []
        for model, random in (old, results[mode]):
            layer = Image.new("RGB", (298, 34), "white")
            fit_text(
                ImageDraw.Draw(layer),
                (0, 0),
                f"{model:.1f}% / {random:.1f}%",
                298,
                COLORS[task],
                22,
                True,
            )
            layers.append(layer)
        mask = (
            ImageChops.difference(*layers).convert("L").point(lambda v: 255 if v else 0)
        )
        if mask.getbbox():
            patches.append(((46 if mode == "moderate" else 394, 610), layers[1], mask))

    if not patches:
        shutil.copyfile(original, output)
        return
    with Image.open(original) as source:
        palette = source.getpalette()
        # All v0.8 frames use the same RGB palette. Restore its exact indices when
        # Pillow expands subsequent frames to RGB, avoiding a second quantization.
        palette_image = Image.new("P", (1, 1))
        palette_image.putpalette(palette)
        colors = np.asarray(palette, dtype=np.int32).reshape(-1, 3)
        rgb_weights = np.array([65536, 256, 1], dtype=np.int32)
        lookup = np.zeros(1 << 24, dtype=np.uint8)
        lookup[colors @ rgb_weights] = np.arange(len(colors), dtype=np.uint8)
        indexed = [
            (xy, layer.quantize(palette=palette_image, dither=Image.Dither.NONE), mask)
            for xy, layer, mask in patches
        ]
        frames, durations = [], []
        for index in range(source.n_frames):
            source.seek(index)
            rgb = np.asarray(source.convert("RGB"), dtype=np.int32)
            frame = Image.fromarray(lookup[rgb @ rgb_weights])
            frame.putpalette(palette)
            for xy, layer, mask in indexed:
                frame.paste(layer, xy, mask)
            frames.append(frame)
            durations.append(source.info["duration"])
        frames[0].save(
            output,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=source.info.get("loop", 0),
            disposal=2,
        )


def save_video_preview(video: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        "[0:v]fps=10,scale=1280:720:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=192:stats_mode=full[p];"
        "[s1][p]paletteuse=dither=sierra2_4a"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-filter_complex",
            filter_graph,
            "-loop",
            "0",
            str(output),
        ],
        check=True,
    )


def intro_frame() -> Image.Image:
    image = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), "#0B1220")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 18, VIDEO_HEIGHT), fill=PURPLE)
    draw.text((92, 92), "CLEAR-LeWM v1.0.0", font=font(72, True), fill="#FFFFFF")
    draw.text(
        (96, 206), "WHEN SUCCESS MEANS COMPLETION", font=font(39, True), fill=PURPLE
    )
    draw.text(
        (96, 282),
        "Moderate minimally repairs LeWM's original success rules.",
        font=font(39, True),
        fill="#D0D5DD",
    )
    draw.text(
        (96, 350),
        "Strict measures precise task completion.",
        font=font(39, True),
        fill="#D0D5DD",
    )
    labels = (
        ("T-ONLY POSE", "PushT", COLORS["pusht"]),
        ("CUBE POSE", "Cube", COLORS["cube"]),
        ("ENDPOINT", "Reacher", COLORS["reacher"]),
        ("LEGAL ROUTE", "TwoRoom", COLORS["tworoom"]),
    )
    for index, (domain, task, color) in enumerate(labels):
        x = 96 + index * 448
        draw.rectangle((x, 520, x + 392, 532), fill=color)
        draw.text((x, 566), domain, font=font(26, True), fill=color)
        draw.text((x, 628), task, font=font(43, True), fill="#FFFFFF")
    draw.text(
        (96, 902),
        "Two claims. Explicit rules. Reproducible judgement.",
        font=font(29, True),
        fill="#FFFFFF",
    )
    draw.text(
        (96, 960),
        "Fixed pairs  |  paired random floor  |  runtime fingerprint  |  "
        "solver batch 1",
        font=font(22),
        fill="#98A2B3",
    )
    return image


def _ease_out(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return 1.0 - (1.0 - value) ** 3


def _protocol_selector(draw: ImageDraw.ImageDraw, active: str) -> None:
    items = (
        ("released", "RELEASED", "#475467", "#E4E7EC"),
        ("moderate", "MODERATE", BLUE, BLUE_BG),
        ("strict", "STRICT", GREEN, GREEN_BG),
    )
    widths = (150, 162, 128)
    x = 1380
    for (key, label, color, tint), width in zip(items, widths, strict=True):
        selected = key == active
        rounded(
            draw,
            (x, 48, x + width, 100),
            tint if selected else "#182230",
            color if selected else "#344054",
            2 if selected else 1,
            26,
        )
        centered(
            draw,
            (x + width / 2, 74),
            label,
            font(15, True),
            color if selected else "#98A2B3",
        )
        x += width + 10


def _benchmark_frame(
    values_by_task: dict[str, dict[str, float]],
    rise: float,
    eyebrow: str,
    title: str,
    active_protocol: str,
    source: str,
    footer: str,
    accent: str,
) -> Image.Image:
    image = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), "#F2F5F3")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, VIDEO_WIDTH, 146), fill="#0B1220")
    draw.text(
        (62, 22),
        eyebrow,
        font=font(19, True),
        fill=accent,
    )
    draw.text(
        (62, 57),
        title,
        font=font(40, True),
        fill="#FFFFFF",
    )
    _protocol_selector(draw, active_protocol)

    panel = (62, 184, 1858, 900)
    rounded(draw, panel, "#FFFFFF", "#CBD5D1", 2, 8)
    draw.text(
        (96, 216),
        "SUCCESS RATE (%)",
        font=font(22, True),
        fill=INK,
    )
    legend = tuple(PAPER_MODEL_COLORS.items())
    for index, (model, color) in enumerate(legend):
        x = 940 + index * 290
        draw.rectangle((x, 220, x + 22, 242), fill=color)
        draw.text((x + 34, 216), model, font=font(17, True), fill="#344054")

    plot_left, plot_right = 150, 1770
    plot_top, plot_bottom = 302, 786
    plot_height = plot_bottom - plot_top
    for tick in (0, 25, 50, 75, 100):
        y = plot_bottom - tick / 100 * plot_height
        draw.line((plot_left, y, plot_right, y), fill="#D6DEDA", width=2)
        draw.text((104, y - 11), str(tick), font=font(16), fill="#718078")

    group_centers = (430, 960, 1490)
    bar_width = 112
    bar_gap = 18
    eased = _ease_out(rise)
    for group_x, (task, values) in zip(
        group_centers, values_by_task.items(), strict=True
    ):
        total_width = 3 * bar_width + 2 * bar_gap
        start_x = group_x - total_width / 2
        for model_index, model in enumerate(PAPER_MODEL_COLORS):
            value = values[model]
            x0 = start_x + model_index * (bar_width + bar_gap)
            bar_height = plot_height * value / 100 * eased
            y0 = plot_bottom - bar_height
            draw.rounded_rectangle(
                (x0, y0, x0 + bar_width, plot_bottom),
                radius=6,
                fill=PAPER_MODEL_COLORS[model],
            )
            if eased > 0.08:
                near_ceiling = y0 < plot_top + 48
                centered(
                    draw,
                    (
                        x0 + bar_width / 2,
                        y0 + 25 if near_ceiling else y0 - 24,
                    ),
                    f"{value:.0f}",
                    font(22, True),
                    "#FFFFFF" if near_ceiling else PAPER_MODEL_COLORS[model],
                )
        centered(draw, (group_x, 834), task, font(27, True), INK)

    draw.text(
        (62, 950),
        source,
        font=font(20),
        fill=MUTED,
    )
    draw.text(
        (62, 995),
        footer,
        font=font(23, True),
        fill="#1D3B36",
    )
    return image


def released_evaluation_frame(progress: float) -> Image.Image:
    return _benchmark_frame(
        PAPER_BENCHMARK,
        progress,
        "RELEASED LeWM BENCHMARK",
        "Three models. Three tasks. Original success predicates.",
        "released",
        "Source: LeWorldModel, Fig. 6. Paper names: LeWM, DINO-WM without "
        "proprioception, and GCBC.",
        "Next: keep the models and axes fixed, then recalibrate the predicate.",
        "#8EDFD5",
    )


def audit_findings_frame(progress: float) -> Image.Image:
    image = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), "#EEF2F6")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, VIDEO_WIDTH, 164), fill="#0B1220")
    draw.text(
        (66, 24),
        "WHY THE RANKING CHANGES",
        font=font(20, True),
        fill="#F3A9A0",
    )
    draw.text(
        (66, 62),
        "The evaluator can award success before the task is complete.",
        font=font(42, True),
        fill="#FFFFFF",
    )

    findings = (
        (
            "01",
            "TRIVIAL START / GOAL PAIRS",
            "A policy can begin inside the success set, inflating SR before planning.",
        ),
        (
            "02",
            "REACHER ANGLE TOPOLOGY",
            "Linear subtraction mis-scores a periodic shoulder configuration.",
        ),
        (
            "03",
            "TWOROOM COLLISION / DATA",
            "Endpoint checks miss wall crossings; released data contain "
            "invalid transitions.",
        ),
        (
            "04",
            "PERMISSIVE TASK PROXIES",
            "A success flag need not prove object, endpoint, or legal-route "
            "completion.",
        ),
    )
    boxes = (
        (66, 220, 918, 524),
        (1002, 220, 1854, 524),
        (66, 580, 918, 884),
        (1002, 580, 1854, 884),
    )
    active_index = min(int(progress * len(findings)), len(findings) - 1)
    for index, (box, (number, title, detail)) in enumerate(zip(boxes, findings)):
        x0, y0, x1, y1 = box
        active = index == active_index
        rounded(
            draw,
            box,
            "#FFFFFF",
            RED if active else "#CDD6E0",
            4 if active else 2,
            8,
        )
        draw.rectangle((x0, y0, x0 + 15, y1), fill=RED)
        draw.text((x0 + 42, y0 + 37), number, font=font(55, True), fill="#E88980")
        draw.text((x0 + 154, y0 + 46), title, font=font(29, True), fill=INK)
        draw_wrapped(
            draw,
            (x0 + 154, y0 + 128),
            detail,
            x1 - x0 - 200,
            font(27),
            "#344054",
            line_gap=10,
            max_lines=3,
        )
    draw.text(
        (66, 950),
        "The benchmark therefore needs two explicit answers, not one ambiguous SR.",
        font=font(29, True),
        fill=INK,
    )
    return image


def _large_mode_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    name: str,
    eyebrow: str,
    statement: str,
    color: str,
    tint: str,
    bullets: tuple[str, ...],
    active: bool,
) -> None:
    x0, y0, x1, y1 = box
    rounded(
        draw,
        box,
        "#FFFFFF",
        color if active else "#CBD5DF",
        5 if active else 2,
        8,
    )
    draw.rectangle((x0, y0, x1, y0 + 14), fill=color)
    rounded(draw, (x0 + 38, y0 + 40, x0 + 292, y0 + 88), tint, radius=24)
    centered(draw, (x0 + 165, y0 + 64), eyebrow, font(17, True), color)
    draw.text((x0 + 38, y0 + 126), name, font=font(52, True), fill=color)
    draw_wrapped(
        draw,
        (x0 + 38, y0 + 208),
        statement,
        x1 - x0 - 76,
        font(31, True),
        INK,
        line_gap=8,
        max_lines=2,
    )
    for index, bullet in enumerate(bullets):
        y = y0 + 348 + index * 91
        draw.ellipse((x0 + 42, y + 7, x0 + 59, y + 24), fill=color)
        draw.text((x0 + 82, y), bullet, font=font(27), fill="#344054")


def protocol_modes_frame(progress: float) -> Image.Image:
    image = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), "#EEF2F6")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, VIDEO_WIDTH, 164), fill="#0B1220")
    draw.text(
        (66, 24),
        "CLEAR-LeWM v1.0.0",
        font=font(20, True),
        fill="#80E1D3",
    )
    draw.text(
        (66, 62),
        "Two calibrated modes. Two precise scientific questions.",
        font=font(42, True),
        fill="#FFFFFF",
    )
    _large_mode_panel(
        draw,
        (66, 220, 918, 918),
        "MODERATE",
        "MINIMAL REPAIR",
        "Preserve LeWM's original task intent.",
        BLUE,
        BLUE_BG,
        (
            "Fix Reacher periodic topology",
            "Fix TwoRoom swept-disk collision",
            "Remove trivial initial pairs",
            "Retain released task semantics",
        ),
        active=progress < 0.52,
    )
    _large_mode_panel(
        draw,
        (1002, 220, 1854, 918),
        "STRICT",
        "SEMANTIC COMPLETION",
        "Measure precise, task-relevant completion.",
        GREEN,
        GREEN_BG,
        (
            "Score T / cube / fingertip / route",
            "Use tighter physical tolerances",
            "Require short persistence",
            "Verify topology and legal motion",
        ),
        active=progress >= 0.52,
    )
    centered(draw, (960, 560), "→", font(48, True), GREEN)
    draw.text(
        (66, 972),
        "Moderate restores comparability. Strict raises the completion contract.",
        font=font(29, True),
        fill=INK,
    )
    return image


def matched_v1_frame(progress: float) -> Image.Image:
    benchmark = matched_benchmark()
    source = "CLEAR-LeWM v1.0.0  |  seeds 0, 1, 42  |  mean SR  |  pure CEM 300 x 30"
    if progress < 0.12:
        return _benchmark_frame(
            PAPER_BENCHMARK,
            1.0 - progress / 0.12,
            "RECALIBRATING THE SUCCESS PREDICATE",
            "Same models. Same tasks. Keep the axes fixed.",
            "released",
            source,
            "Released scores return to baseline before Moderate is measured.",
            "#F3A9A0",
        )
    if progress < 0.40:
        rise = (progress - 0.12) / 0.28
        return _benchmark_frame(
            benchmark["moderate"],
            rise,
            "CLEAR-LeWM v1.0.0  /  MODERATE",
            "Minimal repair. One canonical evaluation.",
            "moderate",
            source,
            "Moderate preserves the released task intent after implementation repair.",
            "#8DC6ED",
        )
    if progress < 0.52:
        return _benchmark_frame(
            benchmark["moderate"],
            1.0,
            "CLEAR-LeWM v1.0.0  /  MODERATE",
            "Minimal repair. One canonical evaluation.",
            "moderate",
            source,
            "Moderate preserves the released task intent after implementation repair.",
            "#8DC6ED",
        )
    if progress < 0.62:
        rise = 1.0 - (progress - 0.52) / 0.10
        return _benchmark_frame(
            benchmark["moderate"],
            rise,
            "NEXT: STRICT TASK COMPLETION",
            "Keep the models, tasks, axes, and solver fixed.",
            "moderate",
            source,
            "Only the success contract changes.",
            "#A8CDE5",
        )
    rise = min((progress - 0.62) / 0.26, 1.0)
    return _benchmark_frame(
        benchmark["strict"],
        rise,
        "CLEAR-LeWM v1.0.0  /  STRICT",
        "Semantic completion. The same canonical evaluation.",
        "strict",
        source,
        "Strict exposes precise task completion under the identical comparison.",
        "#81E2D4",
    )


def _comparison_panel(
    draw,
    box,
    eyebrow: str,
    title: str,
    color: str,
    badge: str,
    badge_fill: str,
) -> None:
    rounded(draw, box, "#FFFFFF", "#D4DAE3", 2, 10)
    x0, y0, x1, _ = box
    draw.rectangle((x0, y0, x1, y0 + 10), fill=color)
    draw.text((x0 + 30, y0 + 28), eyebrow, font=font(18, True), fill=color)
    fit_text(draw, (x0 + 30, y0 + 67), title, x1 - x0 - 60, INK, 29, True)
    rounded(draw, (x1 - 170, y0 + 26, x1 - 30, y0 + 65), badge_fill, radius=19)
    centered(
        draw,
        (x1 - 100, y0 + 45),
        badge,
        font(14, True),
        color,
    )


def _status(draw, box, label: str, detail: str, passed: bool) -> None:
    fill = GREEN_BG if passed else RED_BG
    color = GREEN if passed else RED
    rounded(draw, box, fill, radius=8)
    x0, y0, x1, _ = box
    fit_text(
        draw,
        (x0 + 18, y0 + 11),
        label,
        x1 - x0 - 36,
        color,
        25,
        True,
        minimum=16,
    )
    fit_text(draw, (x0 + 18, y0 + 50), detail, x1 - x0 - 36, MUTED, 21, False)


def _metric_block(
    draw,
    origin,
    name: str,
    value: str,
    rule: str,
    color: str,
    max_width: int = 330,
) -> None:
    x, y = origin
    fit_text(draw, (x, y), name, max_width, MUTED, 20, True, minimum=14)
    fit_text(draw, (x, y + 44), value, max_width, color, 48, True)
    draw_wrapped(
        draw,
        (x, y + 116),
        rule,
        max_width,
        font(22),
        "#344054",
        line_gap=7,
        max_lines=3,
    )


def comparison_frame(
    task: str,
    rgb: Image.Image | None,
    source: dict,
    comparison: dict,
    progress: float,
) -> Image.Image:
    image = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), "#EEF2F6")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, VIDEO_WIDTH, 112), fill="#0B1220")
    draw.rectangle((0, 0, 16, 112), fill=COLORS[task])
    draw.text((58, 22), LABELS[task], font=font(46, True), fill="#FFFFFF")
    draw.text((330, 42), DOMAINS[task], font=font(20, True), fill=COLORS[task])
    draw.text((1170, 42), "v1.0.0 PROTOCOL", font=font(18, True), fill="#98A2B3")
    draw.text((1375, 36), "MODERATE", font=font(24, True), fill="#8DC6ED")
    draw.text((1560, 36), "→", font=font(30, True), fill="#FFFFFF")
    draw.text((1620, 36), "STRICT", font=font(24, True), fill="#81E2D4")

    left = (54, 148, 930, 1014)
    right = (990, 148, 1866, 1014)
    left_titles = {
        "pusht": "Full goal-state match",
        "cube": "Official 4 cm position",
        "reacher": "Corrected joint topology",
        "tworoom": "Fixed physics + 16 px",
    }
    right_titles = {
        "pusht": "T-only 10 px / 10 deg",
        "cube": "3 cm + 24-fold pose",
        "reacher": "Fingertip endpoint <= 1 cm",
        "tworoom": "Legal crossing + 8 px",
    }
    _comparison_panel(
        draw, left, "v1.0.0 MODERATE", left_titles[task], BLUE, "MINIMAL FIX", BLUE_BG
    )
    _comparison_panel(
        draw, right, "v1.0.0 STRICT", right_titles[task], GREEN, "SEMANTIC", GREEN_BG
    )

    if task in ("pusht", "cube"):
        assert rgb is not None
        visual = ImageOps.fit(rgb, (390, 390), method=Image.Resampling.LANCZOS)
        image.paste(visual, (88, 282))
        image.paste(visual, (1024, 282))
        steps = source[task]["steps"]
        comparison_end = source[task].get("comparison_end_index")
        display_end = len(steps) - 1 if comparison_end is None else comparison_end
        step_index = int(round(progress * display_end))
        if task == "pusht":
            current_step = steps[step_index]
            angle = current_step["block_angle_error_deg"]
            moderate_value = max(
                current_step["combined_position_error"] / 20,
                angle / 20,
            )
            strict_value = max(
                current_step["block_position_error"] / 10,
                angle / 10,
            )
            pusher_term = current_step["agent_position_error"] / 20
            moderate_pass, strict_pass = moderate_value < 1, strict_value < 1
            _metric_block(
                draw,
                (520, 314),
                f"MODERATE ERROR  ·  STEP {step_index:03d}",
                f"{moderate_value:.2f}",
                f"Pusher term {pusher_term:.2f}; complete goal state is scored.",
                BLUE,
            )
            _metric_block(
                draw,
                (1456, 314),
                f"STRICT ERROR  ·  STEP {step_index:03d}",
                f"{strict_value:.2f}",
                "T position / 10 px and angle / 10 deg; pusher unscored.",
                GREEN,
            )
            moderate_detail = "LeWM-compatible full goal-state predicate."
            strict_detail = (
                "Task-semantic T-only predicate; three-step hold in evaluation."
            )
        else:
            current_step = steps[step_index]
            position = current_step["position_error_m"]
            symmetry = current_step["symmetry_orientation_error_deg"]
            moderate_value = position * 100
            strict_value = max(position / 0.03, symmetry / 15)
            moderate_pass = moderate_value <= 4
            strict_pass = strict_value <= 1
            _metric_block(
                draw,
                (520, 314),
                f"POSITION ERROR  ·  STEP {step_index:03d}",
                f"{moderate_value:.1f} cm",
                "Official OGBench cube-position rule.",
                BLUE,
            )
            _metric_block(
                draw,
                (1456, 314),
                f"NORMALIZED POSE  ·  STEP {step_index:03d}",
                f"{strict_value:.2f}",
                "3 cm position plus 15 deg over 24 equivalent rotations.",
                GREEN,
            )
            moderate_detail = "Minimal repair preserves the official position task."
            strict_detail = "Precise cube pose; robot and gripper remain unscored."
        _status(
            draw,
            (88, 746, 894, 846),
            f"MODERATE: {'SUCCESS' if moderate_pass else 'NOT COMPLETE'}",
            moderate_detail,
            moderate_pass,
        )
        _status(
            draw,
            (1024, 746, 1830, 846),
            f"STRICT: {'SUCCESS' if strict_pass else 'NOT COMPLETE'}",
            strict_detail,
            strict_pass,
        )
    elif task == "reacher":
        assert rgb is not None
        visual = ImageOps.fit(rgb, (390, 390), method=Image.Resampling.LANCZOS)
        image.paste(visual, (88, 282))
        image.paste(visual, (1024, 282))
        steps = source[task]["steps"]
        step_index = int(round(progress * (len(steps) - 1)))
        current_step = steps[step_index]
        moderate_error = current_step["max_moderate_joint_error_rad"]
        endpoint_error_cm = current_step["endpoint_error_m"] * 100
        moderate_pass = moderate_error < 0.05
        strict_pass = endpoint_error_cm <= 1.0
        _metric_block(
            draw,
            (520, 330),
            f"CORRECTED JOINT ERROR  ·  STEP {step_index:03d}",
            f"{moderate_error:.3f} rad",
            "Periodic shoulder + bounded wrist; Moderate threshold 0.05 rad.",
            BLUE,
            max_width=330,
        )
        _metric_block(
            draw,
            (1456, 330),
            f"FINGERTIP ENDPOINT  ·  STEP {step_index:03d}",
            f"{endpoint_error_cm:.2f} cm",
            "Physical endpoint distance; Strict threshold 1 cm for two steps.",
            GREEN,
            max_width=330,
        )
        _status(
            draw,
            (88, 746, 894, 846),
            f"MODERATE: {'SUCCESS' if moderate_pass else 'NOT COMPLETE'}",
            "Minimal repair preserves the released joint-configuration target.",
            moderate_pass,
        )
        _status(
            draw,
            (1024, 746, 1830, 846),
            f"STRICT: {'SUCCESS' if strict_pass else 'NOT COMPLETE'}",
            "Task semantics depend on the fingertip endpoint, not redundant joints.",
            strict_pass,
        )
    else:
        record = source["tworoom"]
        draw_tworoom_world(draw, (98, 276, 574, 752), record, progress, BLUE)
        draw_tworoom_world(draw, (1034, 276, 1510, 752), record, progress, GREEN)
        point = _path_prefix(record, progress)[-1]
        distance = np.linalg.norm(
            point - np.asarray(record["goal_position"], dtype=np.float64)
        )
        moderate_pass = distance < 16.0
        strict_pass = bool(
            distance < 8.0
            and record["route_valid"]
            and record["valid_room_crossings"] >= 1
            and record["goal_side_reached"]
        )
        _metric_block(
            draw,
            (610, 330),
            "GOAL DISTANCE",
            f"{distance:.1f} px",
            "Corrected swept-disk physics; Moderate threshold 16 px.",
            BLUE,
            max_width=250,
        )
        _metric_block(
            draw,
            (1546, 330),
            "GOAL DISTANCE",
            f"{distance:.1f} px",
            "8 px plus route, legal crossing, and goal-side gates.",
            GREEN,
            max_width=250,
        )
        _status(
            draw,
            (88, 790, 894, 890),
            ("MODERATE: SUCCESS" if moderate_pass else "MODERATE: NOT COMPLETE"),
            "Minimal repair preserves the released endpoint predicate.",
            moderate_pass,
        )
        _status(
            draw,
            (1024, 790, 1830, 890),
            ("STRICT: SUCCESS" if strict_pass else "STRICT: NOT COMPLETE"),
            "Precise navigation also proves a legal cross-room traversal.",
            strict_pass,
        )

    draw_wrapped(draw, (90, 904), ISSUES[task], 790, font(24, True), BLUE, max_lines=2)
    draw_wrapped(
        draw,
        (1026, 904),
        FIXES[task],
        790,
        font(24, True),
        "#126E60",
        max_lines=2,
    )
    return image


def summary_frame(results: dict) -> Image.Image:
    image = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), "#F4F6F9")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, VIDEO_WIDTH, 132), fill="#0B1220")
    draw.text(
        (70, 30),
        "One benchmark. Four task-semantic contracts.",
        font=font(44, True),
        fill="#FFFFFF",
    )
    draw.text(
        (70, 180),
        "STRICT SR  |  LeWM MODEL / RANDOM POLICY",
        font=font(24, True),
        fill=MUTED,
    )
    for index, task in enumerate(TASKS):
        x = 70 + index * 458
        rounded(draw, (x, 238, x + 410, 700), "#FFFFFF", "#D4DAE3", 2, 8)
        draw.rectangle((x, 238, x + 410, 248), fill=COLORS[task])
        draw.text((x + 28, 286), LABELS[task], font=font(31, True), fill=INK)
        values = results[task]["strict"]
        draw.text(
            (x + 28, 380),
            f"{values[0]:.1f}%",
            font=font(60, True),
            fill=COLORS[task],
        )
        draw.text((x + 28, 452), "LeWM model", font=font(19, True), fill=MUTED)
        draw.text(
            (x + 28, 500),
            f"{values[1]:.1f}% random policy",
            font=font(27, True),
            fill="#344054",
        )
        draw_wrapped(
            draw,
            (x + 28, 585),
            FIXES[task],
            350,
            font(18, True),
            MUTED,
            max_lines=3,
        )
    draw.text(
        (70, 814),
        "PAIR-LOCKED  /  RANDOM-CONTROLLED  /  RUNTIME-HASHED",
        font=font(27, True),
        fill=INK,
    )
    draw.text(
        (70, 882),
        "100 fixed pairs per cell  |  seeds 0, 1, 42  |  300 x 30 CEM  |  batch 1",
        font=font(23),
        fill=MUTED,
    )
    draw.text(
        (70, 948),
        "Open the task guides for the exact Moderate and Strict definitions.",
        font=font(23, True),
        fill=GREEN,
    )
    return image


def build_overview(
    results: dict,
    rgb_sequences: dict[str, list[Image.Image]],
    source: dict,
    comparison: dict,
    output: Path,
    preview: Path,
    poster: Path,
) -> None:
    fps = 30
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-threads",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None

    def emit(frame: Image.Image) -> None:
        process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())

    for _ in range(2 * fps):
        emit(intro_frame())
    for index in range(int(3.5 * fps)):
        emit(released_evaluation_frame(index / (int(3.5 * fps) - 1)))
    for index in range(6 * fps):
        emit(matched_v1_frame(index / (6 * fps - 1)))
    for index in range(int(3.5 * fps)):
        emit(audit_findings_frame(index / (int(3.5 * fps) - 1)))
    for index in range(4 * fps):
        emit(protocol_modes_frame(index / (4 * fps - 1)))
    for task in TASKS:
        for index in range(int(5.5 * fps)):
            scene_progress = index / (int(5.5 * fps) - 1)
            progress = min(scene_progress / 0.8, 1.0)
            rgb = None
            if task != "tworoom":
                frames = rgb_sequences[task]
                end_index = source[task].get("comparison_end_index", len(frames) - 1)
                frame_index = min(int(round(progress * end_index)), len(frames) - 1)
                rgb = frames[frame_index]
            emit(comparison_frame(task, rgb, source, comparison, progress))
    final = summary_frame(results)
    for _ in range(3 * fps):
        emit(final)
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed while building overview")
    intro_frame().save(poster, optimize=True)
    save_video_preview(output, preview)


def _select_tworoom_trace(payload: dict) -> dict:
    successes = payload["episode_successes"]
    records = payload["topology"]["episodes"]
    candidates = [
        record
        for success, record in zip(successes, records, strict=True)
        if success and record["route_valid"] and record["valid_room_crossings"] == 1
    ]
    if not candidates:
        raise RuntimeError("No legal successful TwoRoom trace found")
    return min(candidates, key=lambda record: record["blocked_steps"])


def _result_pair(task: str, protocol: str) -> tuple[float, float]:
    directory = ROOT / "results" / "v1.0.0" / "runs"
    values = {"official": [], "random": []}
    for seed in (0, 1, 42):
        for policy in values:
            result = json.loads(
                (directory / f"{policy}-{task}-{protocol}-{seed}.json").read_text()
            )
            values[policy].append(float(result["metrics"]["success_rate_percent"]))
    return mean(values["official"]), mean(values["random"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--overview-only",
        action="store_true",
        help="Rebuild the overview video, preview, and poster without task GIFs.",
    )
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    tworoom_payload = json.loads(TWOROOM_RESULT.read_text())
    tworoom_trace = _select_tworoom_trace(tworoom_payload)
    results = {
        task: {
            "moderate": _result_pair(task, "moderate"),
            "strict": _result_pair(task, "strict"),
        }
        for task in TASKS
    }
    episode_indices = {"pusht": 4, "cube": 105, "reacher": 4324}
    data_keys = {
        "pusht": ("state",),
        "cube": (
            "privileged_block_0_pos",
            "privileged_target_block_pos",
            "privileged_block_0_quat",
            "privileged_target_block_yaw",
        ),
        "reacher": ("qpos", "finger_pos"),
    }
    episode_payloads = {
        task: load_episode_data(
            args.cache_dir / "datasets" / get_fast_profile(task).source,
            episode_indices[task],
            135,
            data_keys[task],
        )
        for task in ("pusht", "cube", "reacher")
    }
    rgb_sequences = {
        task: episode_payloads[task]["frames"] for task in ("pusht", "cube", "reacher")
    }
    task_sources = {
        task: synchronized_metric_trace(task, episode_payloads[task])
        for task in ("pusht", "cube", "reacher")
    } | {
        "tworoom": tworoom_trace,
    }
    if not args.overview_only:
        for task in TASKS:
            update_task_gif(task, results[task])
    showcase = ASSETS
    showcase.mkdir(parents=True, exist_ok=True)
    build_overview(
        results,
        rgb_sequences,
        task_sources,
        {},
        showcase / "overview-1080p.mp4",
        showcase / "overview-preview.gif",
        showcase / "overview-poster.png",
    )
    Image.open(showcase / "overview-poster.png").save(
        ASSETS / "overview-poster.webp", "WEBP", quality=92
    )
    if not args.overview_only:
        for path in sorted(ASSETS.glob("*.gif")):
            print(path)
    print(showcase / "overview-1080p.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
