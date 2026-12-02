import random

EXTRACT_INIT_S = 0.35
CLASSIFY_INIT_S = 4.615

FRAMES_PER_CHUNK = 10


def rng_for(seed, stage):
    if seed is None:
        return random
    return random.Random(f"{seed}-{stage}")


def split_seconds(video_s, rng):
    work = 0.5 + 0.03 * video_s
    work *= rng.lognormvariate(0, 0.10)
    if rng.random() < 0.02:
        work *= rng.uniform(1.5, 2.0)
    return work


def extract_seconds(chunk_s, rng):
    return 0.1 + 0.02 * chunk_s + rng.uniform(0, 0.1)


def classify_seconds(frames, rng):
    return 0.2 + 0.01 * frames + rng.uniform(0, 0.1)


def chunk_seed(seed, chunk_id):
    return None if seed is None else seed * 100 + chunk_id + 1