import time

from workload import EXTRACT_INIT_S, FRAMES_PER_CHUNK, extract_seconds, rng_for

time.sleep(EXTRACT_INIT_S)

from common import begin, end, is_warmup, warmup_response


def handler(event, context):
    if is_warmup(event):
        return warmup_response("extract", event)
    rec = begin("extract")
    time.sleep(extract_seconds(float(event["chunk_seconds"]), rng_for(event.get("seed"), "extract")))
    return {"chunk_id": event["chunk_id"], "frames": FRAMES_PER_CHUNK, "timing": end(rec)}