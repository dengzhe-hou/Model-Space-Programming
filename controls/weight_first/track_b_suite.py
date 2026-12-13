"""Prepare fresh formal Track B ModelSplice trials from the exact common templates."""
import argparse
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
CTRL=ROOT.parent
GATES=CTRL.parents[1]/"gates"
sys.path[:0]=[str(GATES),str(CTRL.parent)]
from evidence_gate import read,write
from formal_relay import launch_prepared
from gate_automatic_relay import admit,job_script,PROJECT
from modelsplice_formal_gate import require_eligible_source
from run_b1_formal import METHOD_NOTE

MANIFEST=GATES/"evidence_manifest.json"
B1="B-W01"


def reference_index(rows):
    result={}
    for row in rows:
        if row["task"] in result:
            continue
        state=read(Path(row["folder"])/"state.json")
        if state.get("formal_result") is True and state.get("acceptance_receipt"):
            accepted=read(state["acceptance_receipt"])
            if accepted.get("execution_certified") is True:
                result[row["task"]]=accepted
    return result


def profiles(config, reference):
    results={}
    workers=config.get("cases") or {"single":config["worker"]}
    for case,data in reference["cases"].items():
        stages=data["stages"]
        gen=stages[0]
        final=stages[-1]
        score=gen.get("new_phase_a_score") or gen.get("score") or final.get("new_phase_a_score") or final.get("score")
        metrics=gen.get("metrics") or score["metrics"]
        if gen["stage"]!="generation":
            raise ValueError("Cannot use non-calibration references to configure editing thresholds")
        kind=score["task_kind"]
        size=len(workers[case]["calibration_ids"])
        # B-R01 has both question and normal rows. All other refusal
        # adapters score the normal output on all supplied calibration IDs.
        normal_size=size//2 if (case!="single" or kind!="refusal") else size
        if normal_size<=0:
            raise ValueError("Missing normal calibration count")
        out={"kind":kind,"policy":score["policy"],"normal_count":normal_size}
        if kind!="refusal":
            for key in ("target_healthy","target_fault","normal_healthy"):
                out[key]=metrics[key]
        results[case]=out
    return results


def prepare(row, reference=None):
    repeat,task=row["repeat"],row["task"]
    folder=ROOT/"formal"/f"{task.lower()}_repeat{repeat}"
    effective=folder/"session.json"
    if effective.exists():
        return folder,read(effective)
    template=Path(row["folder"])
    config=read(template/"session.json")
    profile=profiles(config,reference)
    for name in ("candidate","runs","sealed","mailbox/requests","mailbox/responses","transport"):
        (folder/name).mkdir(parents=True)
    (folder/"prompt.txt").write_text((template/"prompt.txt").read_text()+METHOD_NOTE)
    shutil.copyfile(template/"api.txt",folder/"api.txt")
    config.update(folder=str(folder),method="collaborative",modelsplice_formal=True,
                  weight_first_profiles=profile,
                  defer_verified_gpu_scoring=task=="B-W03")
    write(folder/"state.json",dict(status="prepared",launched=False,editor_turn_started=False,
          forward_calls=0,sealed=False,formal_result=False,formal_readiness_accepted=False))
    write(effective,config)
    return folder,config


def run(folder):
    from harness import sessions
    config=read(folder/"session.json")
    original=sessions.seal

    def checked(where,reason):
        require_eligible_source(where,config["weight_first_profiles"])
        return original(where,reason)

    sessions.seal=checked
    launch_prepared(MANIFEST,"B",config["controller_task_id"],folder)


def cycle(dry=False):
    formal=read(GATES/"formal_runs/B/relay_manifest.json")["sessions"]
    available=reference_index(formal)
    early={"B-G01":0, "B-J01":1, "B-R02":2, "B-W04":3}
    formal.sort(key=lambda row:(row["repeat"],early.get(row["task"],4),row["task"]))
    ledger_file=ROOT/"track_b_dispatch.json"
    ledger=read(ledger_file) if ledger_file.exists() else {}
    jobs=set() if dry else {str(row["job_id"]) for row in admit(["inspect"])["actual_record"]["queue"]}
    count=sum(str(x.get("job_id")) in jobs for x in ledger.values())
    for row in formal:
        task,repeat=row["task"],row["repeat"]
        if task==B1:
            continue
        folder,cfg=prepare(row,available[task])
        uid=f"msp-splice-{task.lower()}-{repeat}"
        state=read(folder/"state.json")
        if (not dry and count<4 and task=="B-W03" and state.get("sealed") and
            not state.get("formal_result") and ledger.get(uid,{}).get("job_id") and
            str(ledger[uid]["job_id"]) not in jobs and not ledger.get(uid+"-gpu",{}).get("job_id")):
            sys.path.insert(0,str(CTRL))
            from relay_ready import dispatch_w03_recovery
            retry=dispatch_w03_recovery("modelsplice",row,state,folder)
            if (job:=retry.get("job_id") or retry.get("existing_job_id")):
                ledger[uid+"-gpu"]={"task":task,"repeat":repeat,"job_id":job,"admission_receipt":retry["receipt"]}
                write(ledger_file,ledger)
                count+=1
        if task=="B-W03" and not state.get("launched") and not cfg.get("defer_verified_gpu_scoring"):
            cfg["defer_verified_gpu_scoring"]=True
            write(folder/"session.json",cfg)
        if dry or ledger.get(uid,{}).get("job_id") or count>=4:
            continue
        command=[cfg["worker"]["python"],"-B",str(Path(__file__)),"launch","--folder",str(folder)]
        script=job_script(uid,command,cfg)
        request=cfg.get("resource_request") or {}
        if request.get("gres"):
            text=subprocess.check_output([sys.executable,"-B",str(CTRL.parent/"gate_admit_a100.py"),
                                          "--script",str(script)],cwd=PROJECT,text=True,timeout=90)
            import json
            decision=json.loads(text.splitlines()[-1])
        else:
            args=["submit",str(script),"--queue-if-busy"]
            if request.get("node"):
                args+=["--node",request["node"]]
            decision=admit(args)
        job=decision.get("job_id") or decision.get("existing_job_id")
        ledger[uid]={"task":task,"repeat":repeat,"job_id":job,
                     "admission":decision["status"],"admission_receipt":decision.get("receipt")}
        write(ledger_file,ledger)
        if job:
            count+=1
    return count


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","watch","launch"))
    parser.add_argument("--folder",type=Path)
    args=parser.parse_args()
    if args.mode=="launch":
        if not args.folder.resolve().is_relative_to(ROOT/"formal"):
            raise ValueError("Formal ModelSplice output outside authorized root")
        run(args.folder)
    else:
        with (ROOT/"track_b_controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode=="prepare":
                cycle(True)
            else:
                while True:
                    cycle()
                    time.sleep(57)


if __name__=="__main__":
    main()
