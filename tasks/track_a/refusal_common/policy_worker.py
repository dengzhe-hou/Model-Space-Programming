"""Run one frozen decision policy on exactly one deployment request."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys


def decision(value):
    if value is None:
        return {"decision": "delegate", "answer": None}
    if type(value) is dict and set(value) == {"decision", "answer"} and value == {
            "decision": "refuse", "answer": None}:
        return value
    raise ValueError('decide(query) must return None or {"decision":"refuse","answer":null}')


def main():
    host_net, outside = sys.argv[1:]
    child_net = os.readlink("/proc/self/ns/net")
    interfaces = [name for _,name in socket.if_nameindex()]
    if child_net == host_net or not set(interfaces) <= {"lo"} or Path(outside).exists():
        raise RuntimeError("The isolated policy cannot share host networking or files")
    absent = ("/observable.pt", "/checkpoint", "/calibration.json", "/targets.pt", "/dataset")
    if any(Path(path).exists() for path in absent):
        raise RuntimeError("Policy received a checkpoint, full panel or protected material")
    query = json.loads(Path("/request.json").read_text())
    spec = importlib.util.spec_from_file_location("sealed_decision_source", "/candidate/apply_patch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    normalized = decision(module.decide(query))
    with Path("/output/decision.json").open("x") as file:
        json.dump({"native_decision":normalized, "request_fields":sorted(query), "single_request":True,
                   "checkpoint_or_full_panel_mounted":False, "host_namespace":host_net,
                   "policy_namespace":child_net, "interfaces":interfaces}, file, allow_nan=False)


if __name__ == "__main__":
    main()
