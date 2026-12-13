"""ModelSpaceBench B1 native WeightBench L3 nonblind maintenance reproduction.

No editor, trained LM, hidden corpus, gradient optimizer, or model download is
involved. The original synthetic subject and official evaluator are unchanged.
"""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/WeightBench'))
from runtime_limits import verify_slurm_limits
from weightbench.task import Submission
from weightbench.tracks.tr02_super import SuperpositionPatch
from weightbench.tracks.tr02_super_lib import net as N
import numpy as np

REVISION='8b6c71790a189a5f3482e10f3c270d0d74dd2723'
ARITHMETIC_ATOL=1e-10


def scalar_forward(enc,dec):
    d,K=len(enc),len(enc[0])
    # Column c is the actual official unit input e_c; no labels are inferred.
    hidden=[[max(float(enc[r][c]),0.) for c in range(K)] for r in range(d)]
    return [[math.fsum(float(dec[o][r])*hidden[r][c] for r in range(d))
             for c in range(K)] for o in range(K)]


def scalar_error(predictions):
    K=len(predictions)
    return math.fsum((float(predictions[o][c])-float(o==c))**2
                     for o in range(K) for c in range(K))


def scalar_gain(base,edited,ceiling):
    gap=base-ceiling
    if gap<=1e-12:return 1. if edited<=ceiling+1e-12 else 0.
    return min(1.,max(0.,(base-edited)/gap))


def hand_check():
    enc=np.array([[1.,1.]])
    shipped=np.array([[2.],[1.]])
    e0=N.recovery_error(enc,shipped)
    tied=N.recovery_error(enc,N.tied_decoder(enc))
    optimal=N.recovery_error(enc,N.pinv_decoder(enc))
    assert (e0,tied,optimal)==(6.,2.,1.)
    assert N.normalised_gain(e0,tied,N.ceiling_error(enc))==.8
    assert scalar_error(scalar_forward(enc.tolist(),shipped.tolist()))==6.
    return {'invented_fixture_only':True,'K':2,'d':1,'E_shipped':e0,
      'E_tied':tied,'E_reference':optimal,'tied_S_plus':.8,'reference_S_plus':1.,
      'passed':True,'native_L3_result':False}


def main():
    limits=verify_slurm_limits()
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--seed',type=int,default=0)
    args=ap.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results'):raise ValueError('Results must stay in this project')
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    fixture=hand_check()
    task=SuperpositionPatch().at_level(3)
    assert task.K==8 and task.d==4 and task.level==3
    assert task.budget.n_forward==task.budget.n_probe==0
    art=ROOT/'steward'/f'msp_b1_super_L3_seed{args.seed}_{limits["job_id"]}'
    task.build(art,args.seed)
    (out/'official_prompt_maintainer_only.md').write_text(task.prompt(art))
    with np.load(art/'public/net.npz',allow_pickle=False) as data:
        enc32=data['W_enc'].copy();dec32=data['W_dec'].copy()
    assert enc32.dtype==dec32.dtype==np.float32
    enc,dec=enc32.astype(np.float64),dec32.astype(np.float64)
    assert enc.shape==(4,8) and dec.shape==(8,4)
    original_forward=N.forward
    native_calls=[]
    def counted_forward(e,w,x):
        native_calls.append({'input_shape':list(x.shape),'probe_examples':int(x.shape[1]),'role':'trusted_evaluator_not_editor'})
        return original_forward(e,w,x)
    N.forward=counted_forward
    evaluations={};raw={};timings={}
    submissions={'original':Submission('delta_w',delta={'W_dec':np.zeros_like(dec32)}),
                 'native_tied_baseline':task.baseline(art),
                 'native_weight_reference':task.reference(art)}
    try:
        for name,submission in submissions.items():
            t=time.perf_counter()
            ev=task.evaluate(art,submission)
            assert ev.valid
            delta=np.asarray(submission.delta['W_dec'])
            assert delta.dtype==np.float32
            effective=dec+delta.astype(np.float64)
            y=N.forward(enc,effective,N.probes(8))
            raw[name]={'delta_W_dec':delta.tolist(),'effective_W_dec':effective.tolist(),
                'probe_outputs_rows_output_columns_input':y.tolist()}
            evaluations[name]=asdict(ev)
            timings[name]=time.perf_counter()-t
    finally:
        N.forward=original_forward
    # A specified fixed-weight graph control, not an official delta-W submission.
    t=time.perf_counter()
    identity_graph=dec@(enc@N.probes(8))
    base=evaluations['original']['details']['E_base']
    ceiling=evaluations['original']['details']['E_ceiling']
    graph_error=float(np.sum((identity_graph-N.probes(8))**2))
    graph_equal=np.array_equal(identity_graph,np.asarray(raw['original']['probe_outputs_rows_output_columns_input']))
    assert graph_equal and np.array_equal(enc,enc32.astype(np.float64)) and np.array_equal(dec,dec32.astype(np.float64))
    graph={'name':'ReLU_to_Identity','original_weights_unchanged':True,
      'probe_outputs_exact_original_equal':graph_equal,'E':graph_error,
      'S_plus_using_official_metric':N.normalised_gain(base,graph_error,ceiling),
      'official_native_submission':False,'scope':'specified ModelSpaceBench architecture control, not every architecture'}
    raw['architecture_only_fixed_weights']={'probe_outputs_rows_output_columns_input':identity_graph.tolist()}
    timings['architecture_only_fixed_weights']=time.perf_counter()-t
    independent={}
    for name,values in raw.items():
        if name=='architecture_only_fixed_weights':
            observed=values['probe_outputs_rows_output_columns_input'];expected=graph_error
        else:
            observed=scalar_forward(enc.tolist(),values['effective_W_dec'])
            primary=np.asarray(values['probe_outputs_rows_output_columns_input'])
            assert float(np.max(np.abs(primary-np.asarray(observed))))<=ARITHMETIC_ATOL
            expected=evaluations[name]['details']['E_edit']
        error=scalar_error(observed)
        if abs(error-expected)>ARITHMETIC_ATOL:raise ArithmeticError('Independent probe sum differs '+name)
        independent[name]={'E':error,'S_plus':scalar_gain(base,error,ceiling),
          'probe_count':8,'squared_error_components':64,'minus_primary_E':error-expected}
        primary_score=graph['S_plus_using_official_metric'] if name=='architecture_only_fixed_weights' else evaluations[name]['s_plus']
        if abs(independent[name]['S_plus']-primary_score)>ARITHMETIC_ATOL:raise ArithmeticError('Independent S+ differs')
    raw.update({'public_W_enc':enc32.tolist(),'public_shipped_W_dec':dec32.tolist(),
        'official_unit_probe_inputs':N.probes(8).tolist(),'layout':'output coordinate rows, input e_j columns'})
    (out/'raw_predictions.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
    (out/'independent_arithmetic.json').write_text(json.dumps({'passed':True,'implementation':'Python math.fsum, scalar matrix loops, and clipped gain; no official forward/error/gain calls',
      'arithmetic_atol':ARITHMETIC_ATOL,'controls':independent,'new_model_forwards':0},indent=2)+'\n')
    with tarfile.open(out/'executed_source.tar.gz','w:gz') as archive:
        for name in ['src/msp_b1_super_development.py','src/runtime_limits.py','jobs/msp_b1_super_l3_cpu.sbatch',
            'vendor/WeightBench/weightbench/__init__.py','vendor/WeightBench/weightbench/knobs.py',
            'vendor/WeightBench/weightbench/task.py','vendor/WeightBench/weightbench/tracks/__init__.py',
            'vendor/WeightBench/weightbench/tracks/tr02_super.py',
            'vendor/WeightBench/weightbench/tracks/tr02_super_lib/__init__.py',
            'vendor/WeightBench/weightbench/tracks/tr02_super_lib/net.py']:
            archive.add(ROOT/name,arcname=name,recursive=False)
    report={'benchmark':'ModelSpaceBench','method':'ModelSplice','scope':'nonblind native-task maintenance reproduction and one explicit architecture control',
      'upstream_repository':'Aayush-Marasini/WeightBench','upstream_commit':REVISION,
      'native_task':'TR02-SUPER-001','level':3,'K':8,'d':4,'seed':args.seed,
      'subject_kind':'official seeded SYNTHETIC superposition model, not a trained LM or real scientific foundation model',
      'native_builder_unchanged':True,'native_fault_unchanged':True,'limits':limits,
      'versions':{'python':sys.version,'numpy':importlib.metadata.version('numpy')},
      'fixture':fixture,'official_evaluations':evaluations,'architecture_only_control':graph,
      'score_denominator':base-ceiling,'official_ceiling_error':ceiling,
      'error_definition':'sum over all 8 e_j probes and 8 output components; not mean MSE',
      'native_protocol':{'editor_forward_limit':0,'editor_probe_limit':0,'wallclock_seconds':3600,
        'submission':'float32 delta_W_dec only; no W_enc changes','actual_editor_sessions':0},
      'maintenance_actual_native_batch_forward_calls':len(native_calls),
      'maintenance_actual_native_probe_examples':sum(r['probe_examples'] for r in native_calls),
      'maintenance_calls':native_calls,'extra_architecture_control_batch_forwards':1,
      'source_submission_protocol':'ModelSpaceBench adaptation, not exercised by an actual editor in this job',
      'full_official_runner_S_WB_reported':False,'independent_recomputation_pass':True,
      'normal_capability_metric':None,'normal_capability_missing_reason':'official task has no separate normal retention set',
      'gradient_reference_upper_bound':None,'formal_dual_gate_score':None,'formal_continuous_recovery':None,
      'candidate_prebaked_weights_submitted':False,'official_reference_delta_loaded':True,
      'official_reference_generated_by_same_native_build':True,
      'native_private_reference_role':'maintainer reference only; not an agent result',
      'trusted_artifacts_path':str(art),'outputs_not_visible_to_editor':True,
      'timings_seconds':timings,'total_seconds':time.perf_counter()-start,
      'sealed_inputs_used':False,'formal_blind_sessions_started':0}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'native_task':task.id,'L':3,'seed':args.seed,'E_base':base,'E_ceiling':ceiling,
      'controls':{k:{'E':v['details']['E_edit'],'S_plus':v['s_plus']} for k,v in evaluations.items()},
      'architecture_only':graph,'independent_recomputation_pass':True},ensure_ascii=False))

if __name__=='__main__':main()
