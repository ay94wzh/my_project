#!/usr/bin/env python3
"""W6: static acceptance checks for the wrap-up deliverables.

Checks:
  - README.md relative image/GIF links and <img src=...> targets exist;
  - assets/ files are < 3 MB (figures additionally < 1 MB);
  - README.md contains no server absolute paths / personal wandb identifiers;
  - README.md main table numbers match results/final_report_data.json;
  - git status contains no .pth / .hdf5 / .mp4 / large-log files;
  - README_UPSTREAM.md and required outputs exist.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
DATA = REPO_ROOT / "results/final_report_data.json"
ASSETS = REPO_ROOT / "assets"

README_METHOD_MAP = [
    ("baseline1", ["Baseline 1"]),
    ("baseline2", ["Baseline 2"]),
    ("random_v2", ["Random-Trigger DAgger"]),
    ("dagger_uncertainty_v3", ["Uncertainty-Triggered DAgger"]),
    ("residual_sac_potential", ["Residual SAC — potential"]),
    ("residual_sac_naive", ["Residual SAC — naive"]),
]


def main() -> int:
    errors: List[str] = []
    warnings: List[str] = []

    if not README.exists():
        print("FAIL: README.md missing")
        return 1
    if not (REPO_ROOT / "README_UPSTREAM.md").exists():
        errors.append("README_UPSTREAM.md missing")
    if not DATA.exists():
        errors.append("results/final_report_data.json missing")
        print("\n".join("FAIL: " + e for e in errors))
        return 1

    readme = README.read_text(encoding="utf-8")
    data = json.loads(DATA.read_text(encoding="utf-8"))

    # 1. Asset links exist
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme)
    links += re.findall(r'<img[^>]+src="([^"]+)"', readme)
    links = [l.strip().strip('"').strip("'") for l in links]
    if not links:
        errors.append("no image/GIF links found in README.md")
    for link in links:
        if link.startswith("http://") or link.startswith("https://"):
            continue
        target = (REPO_ROOT / link).resolve()
        if not target.exists():
            errors.append(f"README link target missing: {link}")
    print(f"README asset links checked: {len(links)}")

    # 2. Asset file sizes
    asset_files = sorted(p for p in ASSETS.rglob("*") if p.is_file()) if ASSETS.exists() else []
    if not asset_files:
        errors.append("assets/ has no files")
    for p in asset_files:
        size_mb = p.stat().st_size / (1024 * 1024)
        rel = p.relative_to(REPO_ROOT)
        print(f"  {rel}: {size_mb:.2f} MB")
        if size_mb >= 3.0:
            errors.append(f"{rel} is {size_mb:.2f} MB (>= 3 MB)")
        if p.suffix.lower() == ".png" and size_mb >= 1.0:
            errors.append(f"{rel} is {size_mb:.2f} MB (>= 1 MB PNG target)")
    required_assets = [
        "assets/figures/fig1_robustness_main.png",
        "assets/figures/fig2_dagger_diagnosis.png",
        "assets/figures/fig3_residual_sac_curve.png",
        "assets/figures/fig4_reward_hacking_boundary.png",
        "assets/media/dagger_expert_rescue_L3_seed1.gif",
        "assets/media/noisy_pose_comparison.gif",
    ]
    for rel in required_assets:
        if not (REPO_ROOT / rel).exists():
            errors.append(f"required asset missing: {rel}")

    # 3. Privacy / path hygiene
    forbidden = [
        (r"/data/", "server /data path"),
        (r"/home/", "server /home path"),
        (r"zihan", "personal username"),
        (r"wandb\.ai", "personal wandb URL"),
        (r"\bwandb\b", "wandb reference"),
    ]
    for pat, desc in forbidden:
        if re.search(pat, readme, flags=re.IGNORECASE):
            errors.append(f"README contains forbidden {desc}: pattern {pat!r}")

    # 4. Main table numeric consistency
    main_expected: Dict[str, List[str]] = {}
    for row in data["main_table"]:
        rates = [f"{100.0 * row['levels'][lv]['success_rate']:.1f}%" for lv in ("L0", "L1", "L2", "L3")]
        main_expected[row["method"]] = rates
    found: Dict[str, List[str]] = {}
    for line in readme.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5:
            continue
        pcts = [c for c in cells[1:] if re.fullmatch(r"[0-9]+\.[0-9]%", c)]
        if len(pcts) != 4:
            continue
        for method, needles in README_METHOD_MAP:
            if any(n in cells[0] for n in needles):
                found[method] = pcts[:4]
                break
    for method, expected in main_expected.items():
        if method not in found:
            errors.append(f"README main table missing method row: {method}")
        elif found[method] != expected:
            errors.append(f"README main table mismatch for {method}: {found[method]} vs {expected}")
    print(f"README main table rows matched to final_report_data: {len(found)}/{len(main_expected)}")

    # 5. Check key statistics strings appear in README (light guard against drift)
    key_strings = [
        "p-Holm ≈ 1.0",
        "11.2–22.4 pp",
        "0.526",
        "0.652",
        "0.430, 0.859",
        "32.7%",
        "87 passed",
        "200/200",
    ]
    for s in key_strings:
        if s not in readme:
            warnings.append(f"README key string not found (check if wording changed): {s!r}")

    # 6. git status hygiene
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "-uall"], cwd=REPO_ROOT, text=True
        )
    except Exception as exc:
        status = ""
        warnings.append(f"git status unavailable: {exc}")
    bad_ext = (".pth", ".hdf5", ".mp4", ".log")
    status_lines = [l for l in status.splitlines() if l.strip()]
    for line in status_lines:
        path = line[3:].strip().strip('"')
        if path.endswith(bad_ext):
            errors.append(f"git status includes forbidden artifact: {path}")
    print(f"git status entries: {len(status_lines)}")
    for line in status_lines:
        print("  " + line)

    # 7. final_report_data size sanity
    size_kb = DATA.stat().st_size / 1024
    print(f"final_report_data.json size: {size_kb:.1f} KB")
    if size_kb > 2000:
        errors.append(f"final_report_data.json is unexpectedly large: {size_kb:.1f} KB")

    for w in warnings:
        print("WARN:", w)
    if errors:
        print("W6 STATIC CHECK FAILED:")
        for e in errors:
            print(" -", e)
        return 1
    print("W6 STATIC CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
