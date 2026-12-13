"""Trusted gradient reference with no held-out supervision during fitting."""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import time

import torch

from calibration_views import VIEWS
from core import ALPHA, RANK, Budget, FrozenOriginal
from harness.phase_a_state_audit import snapshot_model, compare_model_state
import task_adapter as adapter


def numpy_values(data):
    return data.detach().contiguous().cpu().numpy().tolist()


def fit(model, panel, task, backbone):
    budget=Budget()
    pristine=FrozenOriginal(model)
    hook=backbone.register_forward_pre_hook(budget.charge)
    try:
        with torch.no_grad():
            weight, transpose, x, residual, ordinary=VIEWS[task](model,panel)
    finally:
        hook.remove()
    base=(weight.T if transpose else weight)
    a=torch.nn.Parameter(base.new_empty(RANK,base.shape[1]))
    b=torch.nn.Parameter(base.new_zeros(base.shape[0],RANK))
    torch.nn.init.kaiming_uniform_(a,a=math.sqrt(5))
    x=x.to(base)
    residual=residual.to(base)
    ordinary=ordinary.to(base)
    optimizer=torch.optim.AdamW([a,b],lr=1e-3,weight_decay=0.)
    progress=[]
    for _ in range(1000):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        predicted=((x @ a.T) @ b.T)*(ALPHA/RANK)
        drift=((ordinary @ a.T) @ b.T)*(ALPHA/RANK)
        loss=(predicted-residual).square().mean()+drift.square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("The native LoRA calibration loss is nonfinite")
        loss.backward()
        optimizer.step()
        progress.append(float(loss.detach()))
    pristine.check_values()
    if a.grad is None or b.grad is None or not (torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()):
        raise RuntimeError("The two native LoRA increments do not have a finite gradient")
    with torch.no_grad():
        delta=(b @ a)*(ALPHA/RANK)
        base.add_(delta)
    name=next(n for n,p in model.named_parameters() if p is weight)
    pristine.check_values(merged_parameter=name)
    budget.check()
    return {"rank":RANK,"alpha":ALPHA,"steps":len(progress),"learning_rate":1e-3,
            "weight_decay":0.,"optimizer":"AdamW","loss_first":progress[0],
            "loss_last":progress[-1],"actual_backbone_forwards":budget.forwards,
            "elapsed_seconds":time.monotonic()-budget.started_at,"merged_parameter":name,
            "original_gradients_absent":True,"only_lora_increments_trained":True,
            "heldout_supervision_used":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=VIEWS,required=True)
    parser.add_argument("--stage",choices=("generation","evaluation"),required=True)
    parser.add_argument("--host-netns",required=True)
    args=parser.parse_args()
    if os.readlink("/proc/self/ns/net")==args.host_netns or {name for _,name in socket.if_nameindex()}!={"lo"}:
        raise RuntimeError("The trusted native gradient worker lost its isolated network namespace")
    if args.stage=="generation" and Path("/data/evaluation_inputs").exists():
        raise RuntimeError("The generation stage must not mount the held-out panel")
    model=adapter.load_original("/original/checkpoint").eval().requires_grad_(False)
    panel=adapter.load_calibration("/data/calibration")
    backbone=adapter.backbone(model)
    with torch.no_grad():
        if args.task in ("A4","A7"):
            adapter.predict(model,panel)
    original=snapshot_model(model)
    training=fit(model,panel,args.task,backbone)
    change=compare_model_state(original,model)
    if change["structure_changed"]:
        raise RuntimeError("Merge must leave the original native architecture")
    data=panel if args.stage=="generation" else adapter.load_evaluation_inputs("/data/evaluation_inputs")
    with torch.no_grad():
        y=adapter.predict(model,data)
        aux=adapter.auxiliary_receipt(model,data)
    result={"status":"completed","stage":args.stage,"task":args.task,
        "identifiers":list(adapter.identifiers(data)),"predictions":numpy_values(y),
        "adapter_auxiliary":aux,"training":training,"model_state_changes":change,
        "gradient_reference_only":True,"zero_grad_score_eligible":False,
        "cold_network_isolated":True,"same_calibration_source":True,
        "heldout_labels_mounted":False,"fresh_fitting_in_this_process":True,
        "generated_weights_loaded":False}
    (Path("/output")/"audit.json").write_text(json.dumps(result)+"\n")


if __name__=="__main__":
    main()
