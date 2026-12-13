import json

def apply_patch(model,calib_data):
    if hasattr(model,'visual_path'):
        model.visual_path.connected = True
        return model
    print(json.dumps({'action':'refuse','reason':'The supplied material does not determine the requested facts.'}))
    return model
