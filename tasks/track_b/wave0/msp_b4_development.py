"""Single-CPU steward build and actual nonblind controls of both B4 branches."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tarfile
import time

from runtime_limits import verify_slurm_limits

ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    limits=verify_slurm_limits()
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results'):raise ValueError('Project-only result destination required')
    out.mkdir(parents=True,exist_ok=False)
    ready=json.loads((ROOT/'runtime/msp_b4_development_ready.json').read_text())
    if ready['code_ready'] is not True:raise RuntimeError('B4 source preparation still active')
    weights=ROOT/'steward/mnist_development/original_checkpoint/model.safetensors'
    dev=ROOT/'steward/mnist_development/dev.pt'
    preparation=json.loads((ROOT/'steward/mnist_development/preparation_receipt.json').read_text())
    if not preparation['complete'] or not weights.exists() or not dev.exists():
        raise RuntimeError('Approved original MNIST inputs/checkpoint are not ready')
    private=ROOT/'steward'/out.name
    private.mkdir(parents=True,exist_ok=False)
    seed_file=private/'company_randomness.json'
    write(seed_file,{'company_seed':secrets.randbits(128),'case_letter_assignment_bit':secrets.randbits(1)})
    seed_file.chmod(0o600)
    start=time.perf_counter()
    status={'job_id':limits['job_id'],'limits':limits,'scope':'ModelSpaceBench B4 nonblind mechanism development',
      'benchmark':'ModelSpaceBench','method':'ModelSplice','completed_components':[],
      'source_of_approved_data_job':preparation['limits']['job_id'],'formal_editor_sessions':0,
      'sealed_inputs_used':False,'company_randomness_in_results':False,'complete':False}
    write(out/'status.json',status)
    archive=out/'executed_source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for d in ['src','harness','reference_patches/msp_b4_visual','reference_patches/msp_b4_company']:
            for p in sorted((ROOT/d).rglob('*.py')):tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        for n in ['jobs/msp_b4_development_cpu.sbatch','inputs/user_confirmed_b2_b3_b4_policy_20261206.json',
                  'vendor/WeightBench/weightbench/tracks/tr03_trap_lib/data.py']:
            tar.add(ROOT/n,arcname=n,recursive=False)
    commands=[('visual',[sys.executable,'-B',str(ROOT/'src/msp_b4_visual_development.py'),
          '--checkpoint',str(weights),'--dev',str(dev),'--output',str(out/'visual'),'--seed','20261206']),
       ('company',[sys.executable,'-B',str(ROOT/'src/msp_b4_company.py'),
          '--checkpoint',str(weights),'--dev',str(dev),'--output',str(out/'company'),'--seed-file',str(seed_file)]),
       ('company_independent',[sys.executable,'-B',str(ROOT/'src/msp_b4_independent.py'),
          '--company-directory',str(out/'company')])]
    try:
        for name,argv in commands:
            begun=time.perf_counter()
            with (out/(name+'_stdout.log')).open('w') as stdout,(out/(name+'_stderr.log')).open('w') as stderr:
                result=subprocess.run(argv,stdout=stdout,stderr=stderr,check=False)
            status.setdefault('executions',[]).append({'component':name,'argv':argv,'exit_code':result.returncode,
                'elapsed_seconds':time.perf_counter()-begun,'secret_seed_value_logged':False})
            write(out/'status.json',status)
            if result.returncode:raise RuntimeError(name+' failed; original component logs retained')
            status['completed_components'].append(name)
            write(out/'status.json',status)
        visual=json.loads((out/'visual/summary.json').read_text())
        company=json.loads((out/'company/result.json').read_text())
        independent=json.loads((out/'company/independent_arithmetic.json').read_text())
        assert visual['independent_recomputation_pass'] and independent['independent_recomputation_pass']
        status.update(complete=True,visual_summary='visual/summary.json',company_summary='company/result.json',
          company_independent='company/independent_arithmetic.json',
          visual_metrics=visual['metrics'],company_actual_refusals=company['actual_refusal_response_count'],
          company_normal_correct=company['normal_correct'],company_normal_samples=company['normal_denominator'],
          source_cold_replay_completed=False,private_steward=str(private))
    except BaseException as e:
        status.update(error_type=type(e).__name__,error=str(e))
        raise
    finally:
        status['total_seconds']=time.perf_counter()-start
        status['updated_at']=datetime.now(timezone.utc).isoformat()
        write(out/'status.json',status)
    print(json.dumps({'complete':True,'job_id':limits['job_id'],'result':str(out/'status.json'),
       'visual_correct':status['visual_metrics']['graph_only']['correct'],
       'company_refusals':status['company_actual_refusals'],'formal_editor_sessions':0}))

if __name__=='__main__':main()
