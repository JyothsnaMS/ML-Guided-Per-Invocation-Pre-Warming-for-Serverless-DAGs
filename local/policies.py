import csv
import json
import os
import statistics
import sys

import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, os.path.join(ROOT, "src"))

from local.results import latest
from workload import (CLASSIFY_INIT_S, EXTRACT_INIT_S, chunk_seed,
                      extract_seconds, rng_for, split_seconds)

INIT_EXTRACT_S = EXTRACT_INIT_S
INIT_CLASSIFY_S = CLASSIFY_INIT_S


class NoWarmup:
    name = "none"

    def plan(self, dag_input):
        return None


class ZeroDelay:
    name = "zero-delay"

    def plan(self, dag_input):
        return 0.0, 0.0


class OrionPolicy:
    name = "orion"

    def __init__(self, path):
        with open(path) as f:
            delays = json.load(f)
        self.delays = (delays["delay_split_to_extract_s"], delays["delay_extract_to_classify_s"])

    def plan(self, dag_input):
        return self.delays


class OraclePolicy:
    name = "oracle"

    def plan(self, dag_input):
        seed = dag_input.get("seed")
        if seed is None:
            raise ValueError("The oracle needs a per-video 'seed' (evaluate.py adds one).")
        video_s = float(dag_input["video_seconds"])
        n = int(dag_input["chunks"])
        split_s = split_seconds(video_s, rng_for(seed, "split"))
        extract_s = max(extract_seconds(video_s / n, rng_for(chunk_seed(seed, i), "extract"))
                        for i in range(n))
        return (max(0.0, split_s - INIT_EXTRACT_S),
                max(0.0, split_s + extract_s - INIT_CLASSIFY_S))


class MLPolicy:

    def __init__(self, name, model_file, offset_ms, extract_ms):
        self.name = name
        self.model = lgb.Booster(model_file=model_file)
        self.offset_ms = offset_ms
        self.extract_ms = extract_ms

    def plan(self, dag_input):
        features = [[float(dag_input["video_seconds"]), float(dag_input["chunks"])]]
        split_ms = float(self.model.predict(features)[0]) + self.offset_ms
        extract_delay = split_ms / 1000 - INIT_EXTRACT_S
        classify_delay = (split_ms + self.extract_ms) / 1000 - INIT_CLASSIFY_S
        return max(0.0, extract_delay), max(0.0, classify_delay)


def typical_extract_ms(path):
    with open(path) as f:
        return statistics.median(float(row["extract_max_ms"]) for row in csv.DictReader(f))


def input_paths(profiles_csv=None, orion_json=None):
    """The profiles.csv and orion_delays.json to use: given paths, else the newest saved ones."""
    return profiles_csv or latest("profiles.csv"), orion_json or latest("orion_delays.json")


def build_policies(taus=(0.1, 0.3, 0.5, 0.7, 0.9), profiles_csv=None, orion_json=None):
    profiles_csv, orion_json = input_paths(profiles_csv, orion_json)
    extract_ms = typical_extract_ms(profiles_csv)
    with open(os.path.join(MODELS, "split_offsets.json")) as f:
        offsets = json.load(f)
    policies = [NoWarmup(), ZeroDelay(), OrionPolicy(orion_json), OraclePolicy()]
    policies.append(MLPolicy("ml mean", os.path.join(MODELS, "split_mean.txt"), 0.0, extract_ms))
    for tau in taus:
        policies.append(MLPolicy(f"ml q{tau}", os.path.join(MODELS, f"split_q{tau}.txt"),
                                 offsets[str(tau)], extract_ms))
    return policies