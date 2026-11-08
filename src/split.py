"""Stage 1: split a video into chunks. Synthetic: work time grows with video length."""
import random
import time

from common import begin, end, is_warmup, warmup_response


def handler(event, context):
    if is_warmup(event):
        return warmup_response("split", event)
    rec = begin("split")

    video_s = float(event["video_seconds"])
    n = int(event["chunks"])
    # Synthetic work: 0.5 s base + 0.03 s per second of video, plus noise.
        # Synthetic work: 0.5 s base + 0.03 s per second of video.
    # Noise matches ORION's profiled Split times: about +-10% for the same input,
    # plus a rare 1.5-2x slow run.
    work = 0.5 + 0.03 * video_s
    work *= random.lognormvariate(0, 0.10)
    if random.random() < 0.02:
        work *= random.uniform(1.5, 2.0)
    time.sleep(work)

    chunks = [{"chunk_id": i, "chunk_seconds": video_s / n} for i in range(n)]
    return {"chunks": chunks, "timing": end(rec)}