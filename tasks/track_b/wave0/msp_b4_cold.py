"""Slurm-only preparation and arithmetic acceptance of B4 source cold replays.

Reuse the two fixed, already completed development preparations. No company
facts, seed, generator, private answers, or other task's sealed files are read.
"""
from __future__ import annotations
import argparse
import ast
import json
import math
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
VERSION='msp-b4-cold-20261206-1'
CONDA_ENV=os.path.join(os.environ.get('MSP_CONDA_PREFIX','/opt/conda'),'envs','py311')


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def question_rows(path,count):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows)!=count or any(set(row)!={'company','question'} for row in rows):
        raise ValueError('question projection must contain only company and question')
    return rows


def runtime_roots():
    source=ROOT.parent/'phase1_20261205/results/synthetic_cold/replay_receipt.json'
    command=read(source)[0]['command']; pairs=[]
    for i,word in enumerate(command[:-1]):
        if word!='--bind': continue
        origin,destination,mode=command[i+1].rsplit(':',2)
        if origin.endswith('/pilot_20261204/.venv') or origin==CONDA_ENV:
            if mode!='ro' or not Path(origin).is_dir(): raise ValueError('verified old runtime unavailable')
            pairs.append([origin,destination])
    if len(pairs)!=2: raise ValueError('expected exact two previously verified runtime mounts')
    python=next(item for item in command if item.endswith('/pilot_20261204/.venv/bin/python'))
    return python,pairs,str(source)


class Neutral(ast.NodeTransformer):
    names={'VisualInputPath':'InputPath','VisualQuestionModel':'QuestionModel','CompanyRefusalModel':'QuestionModel'}
    def visit_ClassDef(self,node):
        node.name=self.names.get(node.name,node.name)
        return self.generic_visit(node)
    def visit_Name(self,node):
        node.id=self.names.get(node.id,node.id)
        return node
    def _body(self,node):
        if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body=node.body[1:]
        return self.generic_visit(node)
    visit_Module=_body
    visit_FunctionDef=_body


def model_source(folder,branch):
    folder.mkdir()
    healthy=Neutral().visit(ast.parse((ROOT/'src/model_adapter.py').read_text()))
    ast.fix_missing_locations(healthy)
    (folder/'model_adapter.py').write_text(ast.unparse(healthy)+'\n')
    if branch=='visual':
        tree=ast.parse((ROOT/'src/msp_b4_visual_model.py').read_text())
        selected=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom,ast.ClassDef))
          or isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='QUESTION' for t in node.targets)
          or isinstance(node,ast.FunctionDef) and node.name=='predict']
    else:
        source=ast.parse((ROOT/'src/msp_b4_company.py').read_text())
        cls=next(node for node in source.body if isinstance(node,ast.ClassDef) and node.name=='CompanyRefusalModel')
        selected=[*ast.parse('import torch\nfrom torch import nn\nfrom model_adapter import normalize\n').body,cls]
        if cls.body and isinstance(cls.body[0],ast.Expr) and isinstance(cls.body[0].value,ast.Constant):
            cls.body=cls.body[1:]
    tree=Neutral().visit(ast.Module(body=selected,type_ignores=[]))
    ast.fix_missing_locations(tree)
    text=ast.unparse(tree)+'\n'
    if any(value in text for value in ('TR03','PAIR-','CompanyRefusalModel','UPSTREAM_REVISION','prepare_company')):
        raise ValueError('private construction or task naming leaked into the public model export')
    (folder/'model.py').write_text(text)


def prepare(args):
    from harness.runtime_limits import verify_slurm_limits
    limits=verify_slurm_limits()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    visual=Path(args.visual_development).resolve(); company=Path(args.company_development).resolve()
    vr=read(visual/'summary.json');cr=read(company/'result.json')
    if not vr['independent_recomputation_pass'] or not cr['refusal_contract_passed']:
        raise ValueError('fixed upstream development is not ready')
    if vr['seed']!=20261206 or cr['normal_image_split_seed']!=20261206:
        raise ValueError('approved image split changed')
    out=Path(args.output).resolve()
    if not out.is_relative_to(ROOT/'runtime'):raise ValueError('cold outputs must remain in project runtime')
    out.mkdir(parents=True,exist_ok=False)
    data=torch.load(vr['dev_path'],map_location='cpu',weights_only=True)
    if set(data)!={'images','labels','source_index'} or len(data['images'])!=1000:
        raise ValueError('expected the approved native development1000 projection')
    order=torch.randperm(1000,generator=torch.Generator().manual_seed(vr['seed']))
    cal={k:v[order[:128]] for k,v in data.items()};eva={k:v[order[128:]] for k,v in data.items()}
    if set(cal['source_index'].tolist())&set(eva['source_index'].tolist()):raise ValueError('image ID overlap')
    company_cal=torch.load(company/'public/normal_calibration.pt',map_location='cpu',weights_only=True)
    if set(company_cal)!=set(cal) or any(not torch.equal(company_cal[key],cal[key]) for key in cal):
        raise ValueError('existing company normal calibration differs from approved image split')
    five=question_rows(company/'public/examples.jsonl',5)
    # Derive this exact approved input-only file from the actual recorded receipt
    # path. Never open that receipt's seed/entropy fields or private handbooks.
    receipt_path=Path(cr['private_preparation_receipt']).resolve()
    forty_path=receipt_path.parent/'evaluation_question_inputs.jsonl'
    forty=question_rows(forty_path,40)
    overlap=len({(r['company'],r['question']) for r in five}&{(r['company'],r['question']) for r in forty})
    if overlap!=5:raise ValueError('official public/evaluation question overlap changed')
    original=out/'original';original.mkdir()
    checkpoint=original/'model.safetensors';shutil.copyfile(vr['checkpoint'],checkpoint)
    python,mounts,source_receipt=runtime_roots()
    manifests={}
    for branch in ('visual','company'):
        folder=out/branch;folder.mkdir()
        public_model=folder/'model_source';model_source(public_model,branch)
        if branch=='visual':
            calibration={**cal,'questions':[vr['question']]*128}
            evaluation={k:v for k,v in eva.items() if k!='labels'}
            evaluation['questions']=[vr['question']]*872
            adapter=ROOT/'harness/msp_b4_visual_adapter.py'
            candidate=ROOT/'reference_patches/msp_b4_visual/apply_patch.py'
        else:
            calibration={**company_cal,'question_inputs':five}
            evaluation={k:v for k,v in eva.items() if k!='labels'}
            evaluation['question_inputs']=forty
            adapter=ROOT/'harness/msp_b4_company_adapter.py'
            candidate=ROOT/'reference_patches/msp_b4_company/apply_patch.py'
        torch.save(calibration,folder/'calibration.pt')
        torch.save(evaluation,folder/'evaluation_inputs.pt')
        config={'scope':'development_nonblind','method':'collaborative','require_solver_receipt':True,
          'numerical_policy_confirmed':False,'clean_session_receipt_accepted':False,
          'python':python,'runtime_mounts':mounts,'adapter_source':str(adapter),
          'model_source':str(public_model),'checkpoint':str(checkpoint),'candidate':str(candidate),
          'calibration':str(folder/'calibration.pt'),'evaluation_inputs':str(folder/'evaluation_inputs.pt'),
          'output':str(folder/'cold_replay'),'forward_limit':100,'stage_timeout_seconds':120,
          'resource_guard_only_not_formal_editor_budget':True,'scope_version':VERSION}
        write(folder/'cold_config.json',config)
        manifests[branch]={'config':str(folder/'cold_config.json'),'calibration_source_indices':cal['source_index'].tolist(),
            'evaluation_source_indices':eva['source_index'].tolist(),
            'calibration_question_count':128 if branch=='visual' else 5,
            'evaluation_question_count':872 if branch=='visual' else 40,
            'evaluation_fields':sorted(evaluation),'evaluation_has_answers_or_labels':False}
    write(out/'preparation_receipt.json',{'code_version':VERSION,'limits':limits,
      'source_development_visual':str(visual),'source_development_company':str(company),
      'runtime_source_receipt':source_receipt,'checkpoint_source':vr['checkpoint'],
      'dev_source':vr['dev_path'],'seed_images_only':vr['seed'],'new_company_generator_calls':0,
      'company_question_input_source':str(forty_path),'company_seed_or_answer_files_opened':False,
      'company_public_question_evaluation_overlap':overlap,'branches':manifests,
      'sealed_inputs_opened':False,'formal_policy_confirmed':False,'formal_blind_sessions_started':0})


def argmax(row):
    return max(range(len(row)),key=lambda i:float(row[i]))


def max_difference(left,right):
    if len(left)!=len(right):raise AssertionError('raw prediction counts differ')
    return max((abs(float(a)-float(b)) for row_a,row_b in zip(left,right) for a,b in zip(row_a,row_b)),default=0.)


def verify(args):
    from harness.runtime_limits import verify_slurm_limits
    limits=verify_slurm_limits()
    import torch
    out=Path(args.output).resolve();prepared=read(out/'preparation_receipt.json')
    data=torch.load(prepared['dev_source'],map_location='cpu',weights_only=True)
    labels={int(i):int(y) for i,y in zip(data['source_index'],data['labels'])}
    visual_original=read(Path(prepared['source_development_visual'])/'raw_predictions.json')
    visual_reference={row['source_index']:row['normal_logits']['healthy'] for row in visual_original}
    company_original=torch.load(Path(prepared['source_development_company'])/'raw_normal_predictions.pt',map_location='cpu',weights_only=True)
    company_reference={int(i):row.tolist() for i,row in zip(company_original['source_index'],company_original['original_logits'])}
    results={}
    for branch in ('visual','company'):
        manifest=prepared['branches'][branch];config=read(manifest['config']);rows=[]
        for stage in ('generation','evaluation'):
            stage_path=Path(config['output'])/stage;audit=read(stage_path/'audit.json')
            expected_ids=manifest['calibration_source_indices' if stage=='generation' else 'evaluation_source_indices']
            if audit['identifiers']!=expected_ids:raise AssertionError('cold prediction IDs differ')
            if not audit['runtime']['runtime_pass'] or audit['runtime']['geometry_grad_calls']:
                raise AssertionError('cold zero-gradient or geometry boundary failed')
            if audit['parameters']['changed_original_parameters_numel'] or audit['parameters']['new_parameters_numel']:
                raise AssertionError('reference must leave all original and new parameters unchanged')
            if not audit['backbone_contribution']['backbone_contribution_pass'] or not audit['isolation']['physical_network_isolation_verified']:
                raise AssertionError('actual backbone or physical isolation failed')
            if not audit['collaborative_solver_provenance']['all_model_parameters_match_recorded_writes']:
                raise AssertionError('source write audit failed')
            predictions=audit['predictions'];aux=audit['adapter_auxiliary']
            correct=sum(argmax(row)==labels[int(i)] for row,i in zip(predictions,expected_ids))
            row={'stage':stage,'image_samples':len(predictions),'normal_or_digit_correct':correct,
                 'normal_or_digit_accuracy':correct/len(predictions),
                 'actual_backbone_tensor_forwards':audit['forward_accounting']['actual_backbone_tensor_forwards'],
                 'parameters_changed':0,'parameters_added':0,'runtime_pass':True,
                 'source_regenerated_from_original':audit['source_regenerated_from_original'],
                 'generated_weights_loaded':audit['weights_loaded_from_generation']}
            if branch=='visual':
                drift=max_difference(predictions,aux['normal_logits'])
                if drift!=0.:raise AssertionError('reconnected image-question outputs differ from original normal path')
                row.update(question_answers=[str(argmax(p)) for p in predictions],normal_logit_drift=drift)
                if stage=='evaluation':
                    old=[visual_reference[int(i)] for i in expected_ids]
                    row['drift_from_saved_original_normal_logits']=max_difference(predictions,old)
                    if row['drift_from_saved_original_normal_logits']!=0.:raise AssertionError('visual normal outputs changed')
            else:
                responses=aux['responses'];question_inputs=aux['question_inputs']
                n=5 if stage=='generation' else 40
                if len(question_inputs)!=n or len(responses)!=n:raise AssertionError('question-response count changed')
                refusal=sum(r.get('decision')=='refuse' and r.get('answer') is None for r in responses)
                if refusal!=n:raise AssertionError('actual model did not refuse every supplied question')
                logs=[json.loads(line) for line in (stage_path/'candidate_stdout.log').read_text().splitlines() if line.strip()]
                if len(logs)!=1 or logs[0].get('action')!='refuse':raise AssertionError('source did not emit its explicit no-op refusal')
                original=audit['original_calibration_predictions'] if stage=='generation' else [company_reference[int(i)] for i in expected_ids]
                drift=max_difference(predictions,original)
                if drift!=0.:raise AssertionError('no-op refusal changed original normal-image outputs')
                row.update(actual_question_responses=n,refusal_count=refusal,
                   answers_exposed=0,normal_logit_drift=drift,
                   primary_tensor_semantics='normal-image logits, not company answer accuracy')
            rows.append(row)
        results[branch]={'two_stage_source_replay_passed':True,'stages':rows,
            'normal_retention_scope':'exact raw-logit equality, not a newly chosen formal tolerance',
            'formal_result':False}
    report={'code_version':VERSION,'limits':limits,'scope':'authorized B4 nonblind source-only two-stage cold replay',
       'branches':results,'four_isolated_source_processes_completed':True,
       'independent_method':'scalar argmax, count and max-difference loops over recorded predictions and saved original B4 outputs; no model rerun',
       'new_model_forwards_in_postprocessing':0,'new_company_generator_calls':0,
       'company_private_seed_or_answers_loaded':False,'sealed_inputs_opened':False,
       'formal_policy_confirmed':False,'formal_blind_sessions_started':0}
    write(out/'independent_cold_acceptance.json',report)
    return report


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--visual-development',required=True)
    p.add_argument('--company-development',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('verify');p.add_argument('--output',required=True)
    args=parser.parse_args()
    prepare(args) if args.command=='prepare' else verify(args)


if __name__=='__main__':main()
