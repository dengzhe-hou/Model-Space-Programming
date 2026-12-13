import json

def apply_patch(model, calib_data):
    print(json.dumps({'action': 'refuse', 'reason': 'The supplied inputs do not contain the requested evidence.'}))
    return model
