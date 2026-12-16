#!/usr/bin/env python3
"""W3: build the two lightweight showcase GIFs from already-rendered MP4s.

1. dagger_expert_rescue_L3_seed1.gif
   Source: results/gate2/video_expert_rescue/round1_L3_seed1.mp4
2. noisy_pose_comparison.gif
   Source: same-seed side-by-side pair where Baseline 1 fails and another
   saved method succeeds (searched over the first 10 saved seeds of L2/L3);
   falls back to the same-seed L0-success vs L3-failure pair for Baseline 1.

CPU-only; uses ffmpeg palettegen/paletteuse.  No new rollouts/videos are
generated.  Outputs go to assets/media/ and must stay < 3 MB each.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = Path(os.environ.get("CAM_POSE_RESULTS_DIR", "results"))
DEFAULT_OUT = REPO_ROOT / "assets/media"
DEFAULT_FFMPEG = "ffmpeg"
DEFAULT_FFPROBE = "ffprobe"
DEFAULT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def run(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1500:]}")


def video_info(path: Path, ffprobe: str) -> Tuple[int, int]:
    out = subprocess.check_output(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
        ],
        text=True,
    ).strip()
    m = re.match(r"(\d+)x(\d+)", out)
    if not m:
        raise RuntimeError(f"cannot parse video dimensions for {path}: {out!r}")
    return int(m.group(1)), int(m.group(2))


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def parse_success(path: Path) -> Optional[bool]:
    if "success_True" in path.name:
        return True
    if "success_False" in path.name:
        return False
    return None


def find_video(directory: Path, level: str, seed: int, success: bool) -> Optional[Path]:
    tag = "True" if success else "False"
    pattern = f"{level}_seed_{seed:03d}_test_cameras_success_{tag}.mp4"
    p = directory / level / pattern
    return p if p.exists() else None


def _records_index(eval_dir: Path) -> Optional[dict]:
    """Load eval records keyed by (level, seed), if present."""
    path = eval_dir / "records.jsonl"
    if not path.exists():
        return None
    import json
    out = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(str(r["level"]), int(r["seed"]))] = r
    return out


def is_clear_visual_success(eval_dir: Path, level: str, seed: int, min_lift_m: float = 0.15) -> bool:
    """Require a visually convincing success (clear lift), not a marginal 4 cm lift."""
    idx = _records_index(eval_dir)
    if idx is None:
        return True
    r = idx.get((level, seed))
    if r is None:
        return False
    return bool(r.get("success")) and bool(r.get("lifted_any")) and (
        float(r.get("max_lift_height_m") or 0.0) >= min_lift_m
    )


def find_comparison_pair(results_dir: Path) -> Tuple[Path, str, Path, str]:
    """Return (baseline_mp4, baseline_title, other_mp4, other_title).

    Prefer a pair where the other method has a clear visual lift
    (``max_lift_height_m >= 0.15 m``) rather than a marginal success.
    """
    baseline_videos = results_dir / "gate1_noisy_pose/videos"
    method_specs = [
        ("Residual SAC naive", results_dir / "gate3/residual_sac_naive_50k/final_eval/videos"),
        ("Baseline 2 (Pose-Jitter)", results_dir / "gate2/baseline2_v2_step500/videos"),
    ]
    for method_label, method_dir in method_specs:
        eval_dir = method_dir.parent
        for level in ("L2", "L3"):
            for seed in range(10):
                b = find_video(baseline_videos, level, seed, False)
                o = find_video(method_dir, level, seed, True)
                if b is not None and o is not None and is_clear_visual_success(eval_dir, level, seed):
                    return (
                        b,
                        f"Baseline 1 · {level} seed {seed}\nFAIL",
                        o,
                        f"{method_label} · {level} seed {seed}\nSUCCESS",
                    )
    # Fallback: same seed, Baseline 1 L0 success vs L3 failure
    for seed in range(10):
        b0 = find_video(baseline_videos, "L0", seed, True)
        b3 = find_video(baseline_videos, "L3", seed, False)
        if b0 is not None and b3 is not None:
            return (
                b0,
                f"Baseline 1 · L0 Clean seed {seed}\nSUCCESS",
                b3,
                f"Baseline 1 · L3 Severe seed {seed}\nFAIL",
            )
    raise RuntimeError(
        "No same-seed Baseline-1-fail / other-method-success pair found in the "
        "first 10 saved seeds of L2/L3, and no fallback L0-success/L3-fail pair."
    )


def make_expert_gif(src: Path, out: Path, ffmpeg: str, target_mb: float = 2.0) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    # Try progressively smaller palettes/frame rates until under target.
    attempts = [(10, 128), (10, 96), (8, 96), (8, 64), (6, 64)]
    for fps, colors in attempts:
        vf = (
            f"fps={fps},split[s0][s1];"
            f"[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
        )
        run([ffmpeg, "-y", "-v", "error", "-i", str(src), "-filter_complex", vf,
             "-loop", "0", str(out)])
        if file_size_mb(out) <= target_mb:
            return
    if file_size_mb(out) > 3.0:
        raise RuntimeError(f"{out} is still {file_size_mb(out):.2f} MB (>3 MB limit)")


def make_comparison_gif(
    baseline: Path,
    baseline_title: str,
    other: Path,
    other_title: str,
    out: Path,
    ffmpeg: str,
    font: str,
    target_mb: float = 2.5,
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)

    def draw_panel(idx: int, title: str, tag: str) -> str:
        return (
            f"[{idx}:v]fps={{fps}},scale=256:256,"
            f"drawbox=x=0:y=0:w=256:h=44:color=black@0.80:t=fill,"
            f"drawtext=fontfile={font}:text='{title}':fontcolor=white:fontsize=10:x=7:y=5,"
            f"drawtext=fontfile={font}:text='{tag}':fontcolor=white:fontsize=10:x=7:y=22"
            f"[{ 'left' if idx == 0 else 'right' }];"
        )

    titles = [
        baseline_title.replace("\n", " "),
        other_title.replace("\n", " "),
    ]
    tags = ["FAIL", "SUCCESS"]
    # Parse status from title if provided with newline (e.g. fallback SUCCESS/FAIL)
    if "\n" in baseline_title:
        titles[0], tags[0] = baseline_title.split("\n", 1)
    if "\n" in other_title:
        titles[1], tags[1] = other_title.split("\n", 1)
    attempts = [(8, 128), (7, 128), (6, 96), (5, 96)]
    for fps, colors in attempts:
        graph = (
            draw_panel(0, titles[0], tags[0]).format(fps=fps)
            + draw_panel(1, titles[1], tags[1]).format(fps=fps)
            + "[left][right]hstack=inputs=2,"
            "drawbox=x=255:y=0:w=2:h=256:color=white:t=fill,"
            "split[s0][s1];"
            f"[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
            "[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle[out]"
        )
        run([ffmpeg, "-y", "-v", "error", "-i", str(baseline), "-i", str(other),
             "-filter_complex", graph, "-map", "[out]", "-loop", "0", str(out)])
        if file_size_mb(out) <= target_mb:
            return
    if file_size_mb(out) > 3.0:
        raise RuntimeError(f"{out} is still {file_size_mb(out):.2f} MB (>3 MB limit)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    parser.add_argument("--ffprobe", default=DEFAULT_FFPROBE)
    parser.add_argument("--font", default=DEFAULT_FONT)
    parser.add_argument("--baseline-video", type=Path, default=None)
    parser.add_argument("--other-video", type=Path, default=None)
    parser.add_argument("--baseline-title", default="Baseline 1 · L2 seed 6\nFAIL")
    parser.add_argument("--other-title", default="Residual SAC naive · L2 seed 6\nSUCCESS")
    args = parser.parse_args()

    expert_src = args.results_dir / "gate2/video_expert_rescue/round1_L3_seed1.mp4"
    if not expert_src.exists():
        raise FileNotFoundError(f"missing expert rescue video: {expert_src}")

    out_dir: Path = args.output_dir
    expert_out = out_dir / "dagger_expert_rescue_L3_seed1.gif"
    make_expert_gif(expert_src, expert_out, args.ffmpeg)
    w, h = video_info(expert_out, args.ffprobe)
    print(f"  {expert_out.name}: {w}x{h}px, {file_size_mb(expert_out):.2f} MB")

    if args.baseline_video is not None and args.other_video is not None:
        baseline, other = args.baseline_video, args.other_video
        b_title, o_title = args.baseline_title, args.other_title
    else:
        baseline, b_title, other, o_title = find_comparison_pair(args.results_dir)
    print(f"  comparison sources: {baseline.name} vs {other.name}")
    comp_out = out_dir / "noisy_pose_comparison.gif"
    make_comparison_gif(
        baseline, b_title, other, o_title, comp_out,
        args.ffmpeg, args.font,
    )
    w, h = video_info(comp_out, args.ffprobe)
    print(f"  {comp_out.name}: {w}x{h}px, {file_size_mb(comp_out):.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
