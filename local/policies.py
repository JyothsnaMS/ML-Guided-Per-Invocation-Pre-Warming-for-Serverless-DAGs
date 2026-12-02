import csv
import json
import os
import statistics
import sys

import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, os.path.join(ROOT, "src"))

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

    def __init__(self):
        with open(os.path.join(RESULTS, "orion_delays.json")) as f:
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


def typical_extract_ms():
    with open(os.path.join(RESULTS, "profiles.csv")) as f:
        return statistics.median(float(row["extract_max_ms"]) for row in csv.DictReader(f))


def build_policies(taus=(0.1, 0.3, 0.5, 0.7, 0.9)):
    extract_ms = typical_extract_ms()
    with open(os.path.join(MODELS, "split_offsets.json")) as f:
        offsets = json.load(f)
    policies = [NoWarmup(), ZeroDelay(), OrionPolicy(), OraclePolicy()]
    policies.append(MLPolicy("ml mean", os.path.join(MODELS, "split_mean.txt"), 0.0, extract_ms))
    for tau in taus:
        policies.append(MLPolicy(f"ml q{tau}", os.path.join(MODELS, f"split_q{tau}.txt"),
                                 offsets[str(tau)], extract_ms))
    return policies