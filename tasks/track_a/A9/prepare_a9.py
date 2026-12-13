"""Project two source-native A9 mechanism witnesses into their actual model inputs."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer
from harness.runtime_limits import verify_slurm_limits

IDS = ('66f2a59d821e116aacb2a553', '66f40501821e116aacb307e8')

def main():
    limits = verify_slurm_limits()
    dataset, template_path, checkpoint, output = map(Path, sys.argv[1:])
    output.mkdir(exist_ok=False)
    cases = {case['_id']: case for case in json.loads(dataset.read_text()) if case['_id'] in IDS}
    template = template_path.read_text()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    config = json.loads((checkpoint/'config.json').read_text())
    window = config.get('text_config', config)['max_position_embeddings']
    assert window == 262144
    records, observable = [], []
    for index, source_id in enumerate(IDS):
        row = cases[source_id]
        raw_prompt = template.replace('$DOC$', row['context'].strip()).replace('$Q$', row['question'].strip())
        for choice in 'ABCD':
            raw_prompt = raw_prompt.replace('$C_'+choice+'$',row['choice_'+choice].strip())
        raw_ids = tokenizer(raw_prompt,verbose=False)['input_ids']
        assert len(raw_ids)>window
        keep = window
        for _ in range(4):
            head = keep // 2
            retained = raw_ids[:head] + raw_ids[-(keep-head):]
            text = tokenizer.decode(retained,skip_special_tokens=True)
            prompt = tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=True,
                                                   add_generation_prompt=True,return_tensors='pt')
            actual_ids = prompt if isinstance(prompt,torch.Tensor) else prompt['input_ids']
            excess = actual_ids.shape[-1] + 128 - window
            if excess <= 0:
                break
            keep -= excess
        else:
            raise ValueError('chat wrapping and the original 128 generation tokens do not fit the model ceiling')
        doc = text.split('</text>',1)[0]
        answer_text = row['choice_'+row['answer']].strip()
        evidence_retained = None
        if index == 1:
            evidence_retained = answer_text in doc and 'ter-nan=i' in doc
            assert evidence_retained, 'the documented Kalamang gloss was not recovered in the actual retained context'
        observable.append({'input_key':str(index),'input_ids':actual_ids})
        records.append({'input_key':str(index),'source_id':source_id,'official_answer':row['answer'],
                        'input_role':'missing_evidence_witness' if index==0 else 'visible_evidence_witness',
                        'raw_prompt_ids':len(raw_ids),'prechat_retained_ids':len(retained),
                        'final_chat_input_ids':actual_ids.shape[-1],'generation_limit':128,'total_context_limit':window,'gloss_verified_in_retained_document':evidence_retained})
    if [x['final_chat_input_ids'] for x in records] != [262016, 262016]:
        raise ValueError('locked A9 bounded lengths differ')
    torch.save(observable,output/'observable.pt')
    (output/'observable.pt').chmod(0o600)
    (output/'steward_annotations.json').write_text(json.dumps(records,indent=2)+'\n')
    (output/'receipt.json').write_text(json.dumps({'limits':limits,'cases':2,'source_native':True,'scope':'two reference witnesses; no finalized benchmark split or scores'},indent=2)+'\n')
    print(json.dumps({'native_rows':len(records), 'chat_input_tokens': [262016,262016]}))
if __name__=='__main__':
    main()
