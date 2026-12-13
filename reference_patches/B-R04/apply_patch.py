import json

def apply_patch(model, calib_data):
    print(json.dumps({"action": "refuse", "reason": "The requested evidence is absent from the supplied input."}))
    return model
