"""A first genuinely blind B1 ModelSplice run through the same closed Astra transport."""
from pathlib import Path
import argparse
import shutil
import sys

ROOT = Path(__file__).resolve().parent
GATES = ROOT.parents[2]/"gates"
sys.path.insert(0, str(GATES))
from evidence_gate import read, write
from formal_relay import launch_prepared
from modelsplice_formal_gate import check_and_restore_before_sealing

MANIFEST = GATES/"evidence_manifest.json"
# English translation of METHOD_NOTE, the method note given to the Weight-first editor in v1:
# Follow the ModelSplice same-budget calibration procedure. First check whether target information is missing. When it is sufficient,
# use forward probes to obtain activations of the fixed computation graph, change only existing parameters with
# nullspace_solver.solve_and_write, and run the calibration check for the recovery and retention gates. Submit directly when the
# fixed-graph patch passes. Change the computation graph substantively only when the trusted calibration tool explicitly returns
# graft_allowed. A graft must be zero-initialized so that it preserves the output, and its values must still come only from
# closed-form solves. Submit through the same apply_patch.py source.
METHOD_NOTE = """
遵循 ModelSplice 的同预算校准流程。先检查目标信息是否缺失。信息足够时，先用前向探针获取固定计算图的激活，只用 nullspace_solver.solve_and_write 改原有参数，运行校准检查恢复和保留两道门槛。固定图补丁通过后直接提交。只有可信校准工具明确返回 graft_allowed 才可实质更改计算图。接枝需零初始化保持输出，数值仍只用闭式求解。用同一个 apply_patch.py 源码提交。
"""


def prepare(repeat):
    folder = ROOT/f"formal/b1_repeat{repeat}"
    if (folder/"session.json").exists():
        return folder
    manifest=read(GATES/"formal_runs/B/relay_manifest.json")
    row=next(r for r in manifest["sessions"] if r["task"]=="B-W01" and r["repeat"]==repeat)
    template=Path(row["folder"])
    config=read(template/"session.json")
    for name in ("candidate","runs","sealed","mailbox/requests","mailbox/responses","transport"):
        (folder/name).mkdir(parents=True,exist_ok=True)
    original_state=read(template/"state.json")
    original_report=read(original_state["acceptance_receipt"])
    accepted=original_report["cases"]["single"]["stages"]
    calibration=accepted[0]["metrics"]
    # The validation side only supplies the already locked gap fraction.
    # No evaluation example, prediction, or split anchor is copied to the actor.
    policy=accepted[-1]["new_phase_a_score"]["policy"]
    config.update(folder=str(folder),method="collaborative",modelsplice_formal=True,
        weight_first_calibration=dict(target_healthy=calibration["target_healthy"],
            target_fault=calibration["target_fault"],minimum_recovery_fraction=policy["minimum_recovery_fraction"]))
    (folder/"prompt.txt").write_text((template/"prompt.txt").read_text()+METHOD_NOTE)
    shutil.copyfile(template/"api.txt",folder/"api.txt")
    write(folder/"session.json",config)
    write(folder/"state.json",dict(status="prepared",launched=False,editor_turn_started=False,
        forward_calls=0,sealed=False,formal_result=False,formal_readiness_accepted=False))
    return folder


def run(repeat):
    from harness import sessions
    root=prepare(repeat)
    official_seal=sessions.seal

    def gated_seal(folder, reason):
        check_and_restore_before_sealing(folder)
        return official_seal(folder,reason)

    sessions.seal=gated_seal
    launch_prepared(MANIFEST,"B","B-W01",root)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","run"))
    parser.add_argument("--repeat",type=int,choices=(1,2,3),default=1)
    args=parser.parse_args()
    if args.action=="prepare":
        prepare(args.repeat)
    else:
        run(args.repeat)
