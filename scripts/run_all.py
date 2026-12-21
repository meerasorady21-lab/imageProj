"""Reproduce everything: dataset -> tests -> verification -> experiments 0-5 -> report.

    python scripts/run_all.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STEPS = [
    "build_dataset.py",
    os.path.join("..", "tests", "test_core.py"),
    "verify_against_opencv.py",
    "exp0_analysis.py",
    "exp1_intensity.py",
    "exp2_spatial_filters.py",
    "exp3_frequency.py",
    "exp4_order.py",
    "exp5_test_evaluation.py",
    "make_report.py",
]

if __name__ == "__main__":
    for step in STEPS:
        t0 = time.time()
        print(f"\n===== {step} =====", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, step)], check=True, cwd=HERE)
        print(f"----- done in {time.time() - t0:.0f} s", flush=True)
