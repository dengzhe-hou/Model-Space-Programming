"""Map the Tier 1 recount to the macro names that print its numbers in the paper.

This is the part of the lab script that turns scores and paired intervals into
the printed values. TAGS, SCOPE, PART, MECH, CLEANS, percent, pending,
scope_text, bonf_text and the rule for each macro family are unchanged. The
input is the JSON written by recount_tier1.py.

The lab version also compared every value with the manuscript source and added
the Track A diagnostics, the B-G03 centered R² values, the parsimony counts and
the Uni-Mol and Cellpose case studies. Those need lab inputs that are not part
of this release. PAPER_MACROS therefore lists only the paper macros that follow
from the per-run table.
"""
import argparse
import json
from pathlib import Path
import re

REPO=Path(__file__).resolve().parents[2]
def shown(path):
    """Path as written into output files, relative to the repository when possible."""
    path=Path(path).resolve()
    return path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)


def load(path):
    return json.loads(Path(path).read_text())

def dump(path,obj):
    target=Path(path)
    part=target.with_suffix(".tmp")
    part.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    part.replace(target)

TAGS={"Orig":"original","AlwaysRefuse":"always_refuse","FWSP":"fwsp","LoRA":"lora",
      "FWSPAFixed":"fwsp_a3_fixed","LoRAAFixed":"lora_a3_fixed","Astra":"astra",
      "Claude":"claude","Gemini":"gemini","Qwen":"qwen","DeepSeek":"deepseek",
      "MSSame":"modelsplice","MSOOF":"modelsplice_oof"}
SCOPE={"All":"pooled_17_repairable","TrackB":"B_repairable","TrackA":"A_repairable"}
PART={"EqRep":"equal_track_50_50_repairable","EqMix":"equal_track_50_50_mixed","MixPool":"pooled_23_mixed",
      "DetRefB":"B_refusal_det","DetRef":"all_refusal_det","GraphJoint":"graph_joint",
      "PoolRep":"pooled_17_repairable","TrackARep":"A_repairable","TrackBRep":"B_repairable"}
MECH={"PW":"pure_weight","Arch":"pure_structure","Joint":"joint"}
CLEANS={"DetRefB":"B_refusal_det","EqRep":"equal_track_50_50_repairable","GraphJoint":"graph_joint",
        "PoolRep":"pooled_17_repairable","TrackARep":"A_repairable","TrackBRep":"B_repairable"}

PAPER_MACROS=(
    "TierOneAlwaysRefuseAllRep","TierOneAlwaysRefuseTrackARep","TierOneAlwaysRefuseTrackBRep",
    "TierOneAstraTrackBRep","TierOneClaudeAllRep","TierOneClaudeTrackARep","TierOneClaudeTrackBRep",
    "TierOneDeepSeekAllRep","TierOneDeepSeekTrackARep","TierOneDeepSeekTrackBRep",
    "TierOneGeminiAllRep","TierOneGeminiTrackARep","TierOneGeminiTrackBRep",
    "TierOneMSOOFAllRep","TierOneMSOOFTrackARep","TierOneMSOOFTrackBRep",
    "TierOneMSSameAllRep","TierOneMSSameTrackARep","TierOneMSSameTrackBRep",
    "TierOneOrigAllRep","TierOneOrigTrackARep","TierOneOrigTrackBRep",
    "TierOneQwenAllRep","TierOneQwenTrackARep","TierOneQwenTrackBRep",
    "RTwoDetRefBAlwaysRefuse","RTwoDetRefBAstra","RTwoDetRefBClaude","RTwoDetRefBDeepSeek",
    "RTwoDetRefBFWSP","RTwoDetRefBGemini","RTwoDetRefBLoRA","RTwoDetRefBMSOOF","RTwoDetRefBMSSame",
    "RTwoDetRefBOrig","RTwoDetRefBQwen","RTwoEqMixAlwaysRefuse","RTwoEqRepAlwaysRefuse",
    "RTwoEqRepAstra","RTwoEqRepClaude","RTwoEqRepDeepSeek","RTwoEqRepFWSP","RTwoEqRepFWSPAFixed",
    "RTwoEqRepGemini","RTwoEqRepLoRA","RTwoEqRepLoRAAFixed","RTwoEqRepMSOOF","RTwoEqRepMSSame",
    "RTwoEqRepOrig","RTwoEqRepQwen","RTwoGraphJointAlwaysRefuse","RTwoGraphJointClaude",
    "RTwoGraphJointDeepSeek","RTwoGraphJointFWSPAFixed","RTwoGraphJointGemini",
    "RTwoGraphJointLoRAAFixed","RTwoGraphJointMSOOF","RTwoGraphJointMSSame","RTwoGraphJointOrig",
    "RTwoGraphJointQwen","RTwoMixPoolAlwaysRefuse","RTwoMixPoolFWSPAFixed","RTwoMixPoolLoRAAFixed",
    "RTwoPoolRepFWSPAFixed","RTwoPoolRepLoRAAFixed","RTwoTrackARepFWSPAFixed",
    "RTwoTrackARepLoRAAFixed","RTwoTrackBRepFWSPAFixed","RTwoTrackBRepLoRAAFixed",
    "RTwoMechBFWSPPW","RTwoMechBLoRAPW",
    "CleanAstraDetRefB","CleanAstraEqRep","CleanAstraGraphJoint","CleanAstraPoolRep",
    "CleanAstraTrackARep","CleanAstraTrackBRep",
    "BonfCIClaudeVsFWSPAFixed","BonfCIClaudeVsLoRAAFixed","BonfCIClaudeVsQwen",
    "BonfCIDeepSeekVsFWSPAFixed","BonfCIDeepSeekVsLoRAAFixed","BonfCIDeepSeekVsQwen",
    "BonfCIGeminiVsFWSPAFixed","BonfCIGeminiVsLoRAAFixed","BonfCIGeminiVsQwen",
    "CleanBonfCIAstraVsFWSPAFixed","CleanBonfCIAstraVsLoRAAFixed","CleanBonfCIAstraVsQwen",
    "MSNamedNineRepMSSame","MSRemTenRepMSSame",
)

def percent(x):
    return f"{100*x:.1f}\\%"

def pending(value):
    return rf"\PendingCell{{{value}}}"

def scope_text(s):
    p,r,e=[s[key] for key in ("passed","resolved","expected")]
    return f"{percent(s['rate'])} ({p}/{e})" if s["complete"] else pending(f"{p}/{r} of {e}")

def bonf_text(r):
    def fmt(v):
        return "0.0" if abs(v)<.05 else f"${v:+.1f}$"
    return (f"{fmt(r['point_diff_pp'])} pp (unadj. "+
            " to ".join(map(fmt,r["ci95_unadj_pp"]))+", Bonf.-12 "+
            " to ".join(map(fmt,r["ci_bonf12_pp"]))+")")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--recount",type=Path,default=REPO/"scores/tier1_recount.json")
    parser.add_argument("--output",type=Path,default=REPO/"scores/paper_numbers.json")
    args=parser.parse_args()
    ledger=load(args.recount)
    scores=ledger["raw_scores"]
    value={}
    def put(key, text, number, arm):
        incomplete=(isinstance(number,dict) and not number.get("complete",True)) or number is None
        value[key]={"value":text,"unrounded":number,"arm":arm,"complete":not incomplete}
    def cohort(m, key, data, text=None):
        if text is None:
            text=scope_text(data) if isinstance(data,dict) else percent(data) if data is not None else pending("in progress")
        put(key,text,data,m)
    for key in PAPER_MACROS:
        if m:=re.fullmatch(r"TierOne(.+?)(All|TrackA|TrackB)Rep",key):
            a,s=m.groups(); arm=TAGS[a]; cohort(arm,key,scores[arm][SCOPE[s]])
        elif m:=re.fullmatch(r"RTwo(EqRep|EqMix|MixPool|DetRefB|DetRef|GraphJoint|PoolRep|TrackARep|TrackBRep)(.+)",key):
            part,tag=m.groups(); arm=TAGS[tag]; d=scores[arm][PART[part]]
            text=rf"\NotApplicable{{no abstain}}" if arm=="fwsp" and part.startswith("DetRef") else None
            cohort(arm,key,d,text)
        elif m:=re.fullmatch(r"RTwoMech(B?)(.+?)(PW|Arch|Joint)",key):
            is_b,tag,mek=m.groups(); arm=TAGS[tag]
            cohort(arm,key,scores[arm]["by_mechanism_B" if is_b else "by_mechanism_all"][MECH[mek]])
        elif key.startswith("CleanAstra") and key[10:] in CLEANS:
            cohort("astra_clean",key,scores["astra_clean"][CLEANS[key[10:]]])
        elif m:=re.fullmatch(r"(Clean)?BonfCI(Astra|Claude|Gemini|DeepSeek)Vs(FWSPAFixed|LoRAAFixed|Qwen)",key):
            clean,agent,base=m.groups()
            arm="astra_clean" if clean else TAGS[agent]
            baseline={"FWSPAFixed":"fwsp","LoRAAFixed":"lora","Qwen":"qwen"}[base]
            d=ledger["paired_intervals"]["primary_17_bonf12"][f"{arm}_minus_{baseline}"]
            cohort(arm,key,d,bonf_text(d))
        elif m:=re.fullmatch(r"MS(NamedNine|RemTen)Rep(MSSame|MSOOF)",key):
            group,tag=m.groups(); arm=TAGS[tag]
            z=scores[arm]["posthoc"]["named_nine" if group=="NamedNine" else "remaining_ten"]
            p,r,e=[z[v] for v in ("passed","resolved","expected")]
            display=(f"{percent(p/r)} ({p}/{e})" if r==e else
                     f"{percent(p/r)} ({p}/{r}, {r}/{e} scored)") if r else f"0/{e} (0/{e} scored)"
            cohort(arm,key,z,display)
        else:
            raise ValueError(f"no rule for macro {key}")
    dump(args.output,{"recount":shown(args.recount),"macros":value})
    print("macros",len(value),"incomplete",sum(not v["complete"] for v in value.values()))

if __name__=="__main__":
    main()
