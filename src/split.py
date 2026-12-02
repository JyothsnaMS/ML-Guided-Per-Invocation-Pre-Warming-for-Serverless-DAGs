import time

from common import begin, end, is_warmup, warmup_response
from workload import chunk_seed, rng_for, split_seconds


def handler(event, context):
    if is_warmup(event):
        return warmup_response("split", event)
    rec = begin("split")

    video_s = float(event["video_seconds"])
    n = int(event["chunks"])
    seed = event.get("seed")
    time.sleep(split_seconds(video_s, rng_for(seed, "split")))

    chunks = []
    for i in range(n):
        chunk = {"chunk_id": i, "chunk_seconds": video_s / n}
        if seed is not None:
            chunk["seed"] = chunk_seed(seed, i)
        chunks.append(chunk)
    return {"chunks": chunks, "timing": end(rec)}