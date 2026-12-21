"""Shared paths and helpers for the experiment scripts."""
import csv
import datetime as _dt
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

DATASET = os.path.join(ROOT, "dataset")
RESULTS = os.path.join(ROOT, "results")
CONFIG = os.path.join(ROOT, "config")
SPLIT_FILE = os.path.join(DATASET, "split.json")
LOG_FILE = os.path.join(RESULTS, "experiment_log.csv")

import matplotlib  # noqa: E402

matplotlib.use("Agg")


def load_split():
    with open(SPLIT_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def clean_path(name):
    return os.path.join(DATASET, "clean", f"{name}.png")


def degraded_path(name, recipe):
    return os.path.join(DATASET, "degraded", f"{name}__{recipe}.png")


def real_path(name):
    return os.path.join(DATASET, "real", f"{name}.png")


def out_dir(*parts):
    p = os.path.join(RESULTS, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def log_experiment(experiment, description, params, summary):
    """Append one line to results/experiment_log.csv (the experiment log)."""
    os.makedirs(RESULTS, exist_ok=True)
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "experiment", "description", "parameters", "summary"])
        w.writerow([_dt.datetime.now().isoformat(timespec="seconds"), experiment,
                    description, json.dumps(params), summary])
