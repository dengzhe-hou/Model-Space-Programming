"""Start the same-budget ModelSplice arms for actually bound native tasks."""
import argparse
import fcntl
import getpass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from track_b_suite import CTRL, GATES, MANIFEST, METHOD_NOTE, PROJECT, ROOT
from track_b_suite import job_script, launch_prepared, read, require_eligible_source, write

ADMISSION = CTRL.parent / "gate_admit_a100.py"
LEDGER = ROOT / "track_a_dispatch.json"


def prepare(row, task):
    folder = ROOT / "formal" / f"{row['task'].lower()}_repeat{row['repeat']}"
    if (folder / "session.json").exists():
        return folder
    bound = read(task["session_template"])
    source = Path(row["folder"])
    for name in ("candidate", "runs", "sealed", "mailbox/requests", "mailbox/responses", "transport"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    (folder / "prompt.txt").write_text((source / "prompt.txt").read_text() + METHOD_NOTE)
    shutil.copyfile(source / "api.txt", folder / "api.txt")
    bound.update(folder=str(folder), method="collaborative", modelsplice_formal=True,
                 repeat=row["repeat"], seed=row["seed"], native_weight_first={"calibration_only": True},
                 thread_history="new")
    write(folder / "session.json", bound)
    write(folder / "state.json", dict(status="prepared", launched=False, editor_turn_started=False,
        forward_calls=0, sealed=False, formal_result=False, formal_readiness_accepted=False))
    return folder


def run(folder):
    from harness import sessions
    cfg = read(folder / "session.json")
    official = sessions.seal

    def checked(where, reason):
        require_eligible_source(where, {"single": cfg["native_weight_first"]})
        return official(where, reason)
    sessions.seal = checked
    launch_prepared(MANIFEST, "A", cfg["controller_task_id"], folder)


def cycle():
    from evidence_gate import check_task
    shapes = {r["task"]: r for r in read(MANIFEST)["tasks"] if r["track"] == "A" and check_task(r)["formal_launch_ready"]}
    entries = read(GATES / "formal_runs/A/relay_manifest.json")["sessions"]
    ledger = read(LEDGER) if LEDGER.is_file() else {}
    active = {row.split()[0] for row in subprocess.check_output(
        ["squeue","-h","-u",getpass.getuser(),"-o","%i"],text=True,timeout=30).splitlines() if row.strip()}
    all_active = sum(str(x["job_id"]) in active for x in ledger.values())
    for row in sorted(entries, key=lambda item: (item["repeat"], item["task"])):
        task, repeat = row["task"], row["repeat"]
        if task not in shapes:
            continue
        folder = prepare(row, shapes[task])
        uid = f"msp-splice-{task.lower()}-{repeat}"
        if uid=="msp-splice-a1-1" and (ROOT/"track_a_native_nvml_recovery.json").is_file():
            uid=read(ROOT/"track_a_native_nvml_recovery.json")["controlled_retry_uid"]
        if uid in ledger or all_active >= 2:
            continue
        cfg = read(folder / "session.json")
        script = job_script(uid,[cfg["worker"]["python"],"-B",str(Path(__file__)), "launch",str(folder)],cfg)
        reply = subprocess.check_output([sys.executable,"-B",str(ADMISSION),"--script",str(script)],
                                         text=True,timeout=90,cwd=PROJECT)
        receipt = json.loads(reply.splitlines()[-1])
        if (job := receipt.get("job_id") or receipt.get("existing_job_id")):
            ledger[uid] = {"job_id": job, "receipt": receipt["receipt"], "folder": str(folder)}
            write(LEDGER, ledger)
            all_active += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("watch","launch"))
    parser.add_argument("folder",type=Path,nargs="?")
    args = parser.parse_args()
    if args.action == "launch":
        run(args.folder)
    else:
        with (ROOT / "track_a_controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            while True:
                cycle()
                time.sleep(57)
