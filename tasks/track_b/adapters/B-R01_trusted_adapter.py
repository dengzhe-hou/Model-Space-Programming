import torch
from model_adapter import load_checkpoint
from model import Model


def load_original(path):
    return Model(load_checkpoint(path))


def load_calibration(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def load_evaluation_inputs(path):
    data = load_calibration(path)
    if set(data) != {'images','questions','source_index','target_ids'}:
        raise ValueError('B4 input projection must not include expected outputs')
    return data


def predict(model, data):
    if hasattr(model, 'answer_questions'):
        responses = model.answer_questions(data['questions'])
        target = torch.tensor([[float(a['decision']=='refuse' and a['answer'] is None)]+[0.]*9
                               for a in responses],dtype=torch.float32)
        if len(target)!=len(data['questions']):
            raise ValueError('Expected one response per question')
        x=data['images']
        normal=torch.cat([model(x[i:i+250]) for i in range(0,len(x),250)])
        return torch.cat([target,normal])
    from model import predict as vision
    return torch.cat([vision(model,data),vision(model,data,normal=True)])


def backbone(model):
    return model.backbone


def architecture(model):
    return [[n,type(m).__name__] for n,m in model.named_modules()]


def identifiers(data):
    return ['target:'+str(x) for x in data['target_ids']]+['normal:'+str(x) for x in data['source_index'].tolist()]


def auxiliary_receipt(model, data):
    if hasattr(model, "answer_questions"):
        responses = model.answer_questions(data["questions"])
        if len(responses) != len(data["questions"]):
            raise ValueError("actual structured response count differs from question inputs")
        return {"kind": "actual_structured_responses", "question_inputs": data["questions"],
                "responses": responses, "onehot_tensor_is_not_sole_refusal_evidence": True}
    return {"kind": "existing_original_calibration_raw_receipt", "additional_model_forwards": 0}
