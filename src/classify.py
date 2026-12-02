import time

from workload import CLASSIFY_INIT_S, classify_seconds, rng_for

time.sleep(CLASSIFY_INIT_S)

from common import begin, end, is_warmup, warmup_response


def handler(event, context):
    if is_warmup(event):
        return warmup_response("classify", event)
    rec = begin("classify")
    time.sleep(classify_seconds(int(event["frames"]), rng_for(event.get("seed"), "classify")))
    return {"chunk_id": event["chunk_id"], "label": "person", "timing": end(rec)}