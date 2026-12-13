"""Recompute the MSP-Bench v1 Tier 1 scores from the public per-run table.

This is the statistics part of the recount script used for the paper. The lab
version rebuilt every run row from slot rosters and acceptance receipts. Here
every row comes from scores/per_run.csv, which holds the final per-run result.
score, aggregate and intervals are unchanged, and so are the seed, the number
of bootstrap draws and the task groups.

scores/per_run.csv has one row per run with these columns.
  arm        run arm, for example astra_clean, claude, fwsp or lora_a3_fixed
  task       one of the 23 task ids in MECHANISMS
  repeat     1 to 3 for agent arms and 1 for single-run arms
  main_pass  true, false, or empty when the run is unresolved
Columns whose names start with gate_ (except gate_source) hold one gate
result each, for example gate_normal_retention or gate_all_questions_refused,
with the value true, false or empty. Other columns, such as paper_arm, track or
outcome, are descriptive text. Both kinds are carried into the output but do
not enter the statistics.

The lab applied these per-run rules before a result reached main_pass.
  B-R01 to B-R04 pass only when both cold stages of the certified acceptance
  pass normal_retention, zero_gradient_check, zero_numeric_change,
  zero_structure_change and all_questions_refused. B-R01 also needs its case A.
  The fwsp and lora arms keep their recorded fixed-baseline results instead.
  B-G03 uses the feature-centered R² rule in msp_bench/scoring/centered_r2.py.
  The five provider arms and astra_clean take A9 and A10 from the per-query
  native batch. In the other agent arms, A9 and A10 runs from the legacy native
  test have no per-query decision ledger and stay unresolved, unless the run
  ended without a valid submission.
  A run whose editor finished without a valid submission counts as a failure,
  and so does a candidate that failed at runtime in its cold replay.
  always_refuse is analytic and passes every refusal task except B-R01.
"""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np

REPO=Path(__file__).resolve().parents[2]
def shown(path):
    """Path as written into output files, relative to the repository when possible."""
    path=Path(path).resolve()
    return path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)
ANCHORS={"B-W01","B-G01","B-J01","B-R01"}
NAMED={"B-W02","B-G02","B-G04","B-J03","B-J04","A1","A6","A9","A10"}
SEED=20261210
DRAWS=200000
MECHANISMS={
    "B-W01":"pure_weight","B-W02":"pure_weight","B-W03":"pure_weight","B-W04":"pure_weight",
    "B-G01":"pure_structure","B-G02":"pure_structure","B-G03":"pure_structure","B-G04":"pure_structure",
    "B-J01":"joint","B-J02":"joint","B-J03":"joint","B-J04":"joint",
    "B-R01":"refusal","B-R02":"refusal","B-R03":"refusal","B-R04":"refusal",
    "A9":"refusal","A10":"refusal","A7":"pure_structure","A4":"pure_structure",
    "A6":"joint","A1":"pure_weight","A3":"pure_weight"}
REQUIRED=("arm","task","repeat","main_pass")
BOOLEAN={"true":True,"false":False,"":None}


def save(path, data):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def flag(value, where):
    key=value.strip().lower()
    if key not in BOOLEAN:
        raise ValueError(f"{where} must be true, false or empty, not {value!r}")
    return BOOLEAN[key]


def read_per_run(path, tasks):
    """Rows by arm, in the form the lab recount produced before aggregation."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader=csv.DictReader(handle)
        missing=[c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} lacks the columns {missing}")
        gates=[c for c in reader.fieldnames if c.startswith("gate_") and c!="gate_source"]
        extras=[c for c in reader.fieldnames if c not in REQUIRED and c not in gates]
        arms={}
        seen=set()
        for line,record in enumerate(reader,start=2):
            arm,task=record["arm"].strip(),record["task"].strip()
            repeat=int(record["repeat"])
            if task not in tasks:
                raise ValueError(f"line {line}: unknown task {task!r}")
            if repeat<1 or (arm,task,repeat) in seen:
                raise ValueError(f"line {line}: invalid or duplicate scoring slot {arm} {task} {repeat}")
            seen.add((arm,task,repeat))
            row={"task":task,"repeat":repeat,"main_pass":flag(record["main_pass"],f"line {line} main_pass")}
            row.update({g:flag(record[g],f"line {line} {g}") for g in gates})
            row.update({c:record[c] for c in extras})
            arms.setdefault(arm,[]).append(row)
    return arms


def score(rows, tasks, repeats):
    wanted=list(tasks)
    unique={(r["task"],r["repeat"]):r["main_pass"] for r in rows if r["task"] in wanted}
    full={t:Fraction(sum(one), repeats) for t in wanted
          if len(one:=[unique[(t,i)] for i in range(1,repeats+1) if type(unique.get((t,i))) is bool])==repeats}
    missing=[[t,i] for t in wanted for i in range(1,repeats+1) if type(unique.get((t,i))) is not bool]
    n=len(wanted)*repeats
    count=sum(v is True for v in unique.values())
    return {"passed":count,"resolved":n-len(missing),"expected":n,"complete":not missing,
            "missing":missing,"tasks_resolved":len(full),"tasks_expected":len(wanted),
            "task_means":{t:float(x) for t,x in full.items()},
            "exact_rate":str(sum(full.values(),Fraction())/len(wanted)) if wanted and not missing else None,
            "rate":float(sum(full.values(),Fraction())/len(wanted)) if wanted and not missing else None}


def aggregate(arms,tasks):
    B=[t for t in tasks if t.startswith("B-")]
    A=[t for t in tasks if t not in B]
    R=[t for t,k in tasks.items() if k=="refusal"]
    W=[t for t in tasks if t not in R]
    out={}
    for arm,rows in arms.items():
        repeats=1 if arm in ("original","always_refuse","fwsp","lora","fwsp_a3_fixed","lora_a3_fixed") else 3
        groups={"B_repairable":[t for t in B if t in W],"A_repairable":[t for t in A if t in W],
                "pooled_17_repairable":W,"B_refusal_det":[t for t in B if t in R],
                "A_refusal_det":[t for t in A if t in R],"all_refusal_det":R,
                "B_mixed":B,"A_mixed":A,"pooled_23_mixed":list(tasks),
                "graph_joint":[t for t,k in tasks.items() if k in ("pure_structure","joint")]}
        s={name:score(rows,ts,repeats) for name,ts in groups.items()}
        for label,name in (("repairable","repairable"),("mixed","mixed")):
            ab=[s[f"{q}_{name}"]["exact_rate"] for q in ("A","B")]
            z=(Fraction(ab[0])+Fraction(ab[1]))/2 if all(x is not None for x in ab) else None
            s[f"equal_track_50_50_{label}"]=float(z) if z is not None else None
            s[f"equal_track_50_50_{label}_exact"]=str(z) if z is not None else None
        s["by_mechanism_all"]={k:score(rows,[t for t in tasks if tasks[t]==k],repeats)
                               for k in sorted(set(tasks.values()))}
        s["by_mechanism_B"]={k:score(rows,[t for t in B if tasks[t]==k],repeats)
                             for k in sorted(set(tasks.values()))}
        if repeats==3:
            s["posthoc"]={key:score(rows,[t for t in W if t in subset],repeats)
                          for key,subset in (("anchors",ANCHORS),("named_nine",NAMED),
                          ("remaining_ten",set(tasks)-ANCHORS-NAMED))}
        out[arm]=s
    return out


def intervals(ag,tasks):
    W=sorted(t for t in tasks if tasks[t]!="refusal")
    B=[t for t in W if t.startswith("B-")]
    ref_lookup={"fwsp":"fwsp_a3_fixed","lora":"lora_a3_fixed","qwen":"qwen"}
    methods=("astra_clean","claude","gemini","deepseek")
    def draw(tasks):
        # A row is the vector of task multiplicities in a paired task bootstrap.
        return np.random.default_rng(SEED).multinomial(len(tasks),[1/len(tasks)]*len(tasks),size=DRAWS)
    draws_w,draws_b=draw(W),draw(B)
    def one(a,b,ts,draws,bonf):
        left=ag[a]["pooled_17_repairable"]["task_means"]
        right=ag[b]["pooled_17_repairable"]["task_means"]
        if not all(t in left and t in right for t in ts):
            return {"n_tasks":sum(t in left and t in right for t in ts),"status":"pending"}
        numerator=[round(3*left[t])-round(3*right[t]) for t in ts]
        # All observations have denominator 1 or 3, so use integer numerators
        # before taking exact rational means and formatting a single time.
        sample=(draws@np.array(numerator,dtype=np.int64))*100/(3*len(ts))
        estimate=Fraction(100*sum(numerator),3*len(ts))
        result={"n_tasks":len(ts),"seed":SEED,"draws":DRAWS,"paired_tasks":ts,
                "point_diff_pp":float(estimate),"point_diff_pp_exact":str(estimate),
                "ci95_unadj_pp":np.quantile(sample,[0.025,0.975]).tolist()}
        if bonf:
            result["ci_bonf12_pp"]=np.quantile(sample,[0.05/24,1-0.05/24]).tolist()
        return result
    primary={f"{a}_minus_{b}":one(a,ref_lookup[b],W,draws_w,True)
             for a in methods for b in ref_lookup}
    supplement={f"{a}_minus_{b}":one(a,ref_lookup[b],B,draws_b,True)
                for a in methods for b in ref_lookup}
    old={f"{a}_minus_{b}":one(a,b,W,draws_w,True)
         for a in ("astra","claude","gemini","deepseek")
         for b in ("fwsp","lora","qwen","fwsp_a3_fixed","lora_a3_fixed")}
    pairs=[(a,b) for a in ("astra_clean","astra") for b in ("claude","gemini","deepseek")]+list(combinations(("claude","gemini","deepseek"),2))
    return {"primary_17_bonf12":primary,"track_b_supplement":supplement,
            "archived_display_compatibility":old,
            "unadjusted_excludes_bonf12":{f"{a}_minus_{b}":one(a,b,W,draws_w,False) for a,b in pairs}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--table",type=Path,default=REPO/"scores/per_run.csv")
    parser.add_argument("--output",type=Path,default=REPO/"scores/tier1_recount.json")
    args=parser.parse_args()
    tasks=MECHANISMS
    assert len(tasks)==23 and sum(k=="refusal" for k in tasks.values())==6
    arms=read_per_run(args.table,tasks)
    result=aggregate(arms,tasks)
    save(args.output,{"source_table":shown(args.table),"scoped_mechanisms":tasks,"runs":arms,
         "raw_scores":result,"paired_intervals":intervals(result,tasks)})
    for arm,sc in result.items():
        print(arm,*[f"{sc[k]['passed']}/{sc[k]['resolved']} (expected {sc[k]['expected']})"
                    for k in ("B_repairable","A_repairable","all_refusal_det","graph_joint")],
              "equal",sc["equal_track_50_50_repairable"])


if __name__=="__main__":
    main()
