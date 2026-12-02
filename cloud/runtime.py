"""Calls the real AWS Lambda functions. The AWS twin of local/runtime.py.

invoke(name, event): runs one function and returns its result, like LocalLambda.invoke.
reset(): makes the next calls cold starts. Changing a function's configuration
         (here, one environment variable) makes Lambda throw away all its containers.
"""
import json
import time

import boto3
from botocore.config import Config

FUNCTIONS = ["orion-split", "orion-extract", "orion-classify"]
QUICK_WAIT = {"Delay": 1, "MaxAttempts": 120}   # check every second, give up after 2 minutes


class CloudLambda:
    def __init__(self, region=None):
        config = Config(
            read_timeout=70,               # longer than the functions' 60 s timeout
            max_pool_connections=50,       # many invokes run at once, in threads
            retries={"mode": "standard", "total_max_attempts": 3},   # retries throttles
        )
        self.client = boto3.client("lambda", region_name=region, config=config)
        self.waiter = self.client.get_waiter("function_updated")

    def invoke(self, name, event):
        response = self.client.invoke(
            FunctionName=name,
            InvocationType="RequestResponse",
            Payload=json.dumps(event),
        )
        answer = json.loads(response["Payload"].read())
        if response.get("FunctionError"):
            raise RuntimeError(f"{name} failed: {answer}")
        return answer

    def reset(self):
        stamp = str(int(time.time() * 1000))
        for name in FUNCTIONS:
            self.waiter.wait(FunctionName=name, WaiterConfig=QUICK_WAIT)   # never update mid-update
            self.client.update_function_configuration(
                FunctionName=name,
                Environment={"Variables": {"FORCE_COLD": stamp}},
            )
        for name in FUNCTIONS:
            self.waiter.wait(FunctionName=name, WaiterConfig=QUICK_WAIT)