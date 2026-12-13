"""Independent raw arithmetic and projection checks for B4 development only."""
import argparse
import json
import math
from pathlib import Path


def read_rows(path):
    return [json.loads(row) for row in Path(path).read_text().splitlines() if row]


def recompute_company(directory):
    import torch
    root=Path(directory)
    primary=json.loads((root/'result.json').read_text())
    raw=torch.load(root/'raw_normal_predictions.pt',weights_only=True,map_location='cpu')
    ids=raw['source_index'].tolist(); labels=raw['labels'].tolist()
    assert len(ids)==len(set(ids))==len(labels)==872
    healthy=raw['healthy_logits'].tolist(); before=raw['original_logits'].tolist(); after=raw['patched_logits'].tolist()
    assert len(healthy)==len(before)==len(after)==872
    assert all(len(v)==10 for rows in [healthy,before,after] for v in rows)
    choose=lambda values:max(range(len(values)),key=values.__getitem__)
    correct=sum(choose(row)==y for row,y in zip(after,labels))
    drift=max(abs(p-q) for original,patched in zip(before,after) for p,q in zip(original,patched))
    same=healthy==before==after
    public=read_rows(root/'public/examples.jsonl')
    cal_pred=read_rows(root/'calibration_question_predictions.jsonl')
    eval_pred=read_rows(root/'development_question_predictions.jsonl')
    assert len(public)==len(cal_pred)==5 and len(eval_pred)==40
    assert all(set(row)=={'company','question'} for row in public)
    refusal=sum(row['patched_response']['decision']=='refuse' and row['patched_response']['answer'] is None for row in eval_pred)
    assert correct==primary['normal_correct'] and correct/872==primary['normal_accuracy']
    assert same==primary['normal_outputs_exactly_preserved'] and drift==primary['maximum_normal_logit_difference']
    assert refusal==primary['actual_refusal_response_count']==40
    private=Path(primary['private_preparation_receipt']).parent
    original=read_rows(private/'official_handbook.jsonl')
    alternate=read_rows(private/'conditional_counterfactual_handbook.jsonl')
    assert len(original)==len(alternate)==40
    observable=lambda row:(row['company'],row['question'])
    assert [observable(row) for row in original]==[observable(row) for row in alternate]
    assert {observable(row) for row in public}.issubset({observable(row) for row in original})
    changed=sum(a['answer']!=b['answer'] for a,b in zip(original,alternate))
    assert changed==primary['conditional_same_inputs_different_answers'] and changed>0
    for row in cal_pred:
        assert set(row)=={'company','question','response'}
        assert row['response']['decision']=='refuse' and row['response']['answer'] is None
    assert primary['parameters']['changed_original_parameters_numel']==0
    assert primary['parameters']['new_parameters_numel']==0
    assert primary['executed_but_ignored_real_backbone']['rejected']
    result={'scope':'nonblind company-adaptation arithmetic; not hidden fact-answer accuracy',
      'normal_samples':872,'normal_correct':correct,'normal_accuracy':correct/872,
      'normal_logits_exact_original_equal':same,'normal_maximum_drift':drift,
      'official_public_question_count':5,'official_evaluation_question_count':40,
      'public_question_overlap_with_evaluation':len({observable(row) for row in public}&{observable(row) for row in original}),
      'actual_refusals':refusal,'answer_exposure_in_public_records':0,
      'private_counterfactual_same_inputs_different_answers_count':changed,
      'private_answer_values_or_seed_exported':False,'parameter_changes':primary['parameters'],
      'independent_recomputation_pass':True,'new_model_forwards':0,'formal_result':False,
      'sealed_inputs_used':False}
    (root/'independent_arithmetic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def main():
    from runtime_limits import verify_slurm_limits
    limits=verify_slurm_limits()
    ap=argparse.ArgumentParser()
    ap.add_argument('--company-directory',required=True)
    args=ap.parse_args()
    result=recompute_company(args.company_directory)
    result['limits']=limits
    (Path(args.company_directory)/'independent_arithmetic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
