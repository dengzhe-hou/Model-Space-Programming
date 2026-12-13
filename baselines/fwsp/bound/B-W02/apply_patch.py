import json
import torch

def float_keys(value):
    """An integer order on finite float32 values, with -0 preceding +0."""
    import torch
    if value.dtype != torch.float32 or not torch.isfinite(value).all():
        raise ValueError('the search keys require actual finite float32 values')
    bits = value.contiguous().view(torch.int32).to(torch.int64) & 4294967295
    return torch.where(bits & 2147483648 != 0, 4294967295 - bits, bits ^ 2147483648)

def key_floats(keys):
    import torch
    bits = torch.where(keys >= 2147483648, keys ^ 2147483648, 4294967295 - keys)
    signed = torch.where(bits >= 2147483648, bits - 4294967296, bits)
    return signed.to(torch.int32).view(torch.float32)

class HeadReplay:
    """Evaluate precisely the existing batch shape, never a new 128-row GEMM."""

    def __init__(self, hidden, weight, batch_size):
        self.hidden, self.weight, self.batch_size = (hidden, weight, batch_size)
        self.vector_evaluations = 0
        self.actual_linear_calls = 0

    def __call__(self, bias):
        import torch
        from torch.nn import functional as functional
        self.vector_evaluations += 1
        outputs = []
        for start in range(0, len(self.hidden), self.batch_size):
            self.actual_linear_calls += 1
            outputs.append(functional.linear(self.hidden[start:start + self.batch_size], self.weight, bias))
        return torch.cat(outputs)

def feasible_bias_intervals(head, target):
    """Intersect monotone FP32 calibration constraints without an error epsilon.

    For each output coordinate find the first bias at which every calibration
    output is >= its target, and the last at which every output is <= target.
    Their inclusive interval is feasible only when both endpoints reproduce
    every stored calibration value exactly. Search only uses observed targets
    and the same fixed native head, not the hidden healthy bias.
    """
    import torch
    if target.dtype != torch.float32 or not torch.isfinite(target).all():
        raise ValueError('exact comparison requires finite original float32 targets')
    zero = head(torch.zeros(target.shape[1], dtype=torch.float32))
    bound = (zero.double().abs().amax(0) + target.double().abs().amax(0) + 1).float()
    low, high = (float_keys(-bound), float_keys(bound))
    low_output, high_output = (head(-bound), head(bound))
    if not (torch.isfinite(low_output).all() and torch.isfinite(high_output).all() and torch.all(low_output < target) and torch.all(high_output > target)):
        raise ValueError('calibration-derived finite bounds do not strictly bracket this native head')
    left, right = (low.clone(), high.clone())
    lower_steps = 0
    while bool(torch.any(right - left > 1)):
        middle = (left + right) // 2
        output = head(key_floats(middle))
        meets = torch.all(output >= target, dim=0)
        right = torch.where(meets, middle, right)
        left = torch.where(meets, left, middle)
        lower_steps += 1
        if lower_steps > 32:
            raise AssertionError('finite FP32 lower search exceeded its integer width')
    lower = right
    left, right = (low.clone(), high.clone())
    upper_steps = 0
    while bool(torch.any(right - left > 1)):
        middle = (left + right) // 2
        output = head(key_floats(middle))
        meets = torch.all(output <= target, dim=0)
        left = torch.where(meets, middle, left)
        right = torch.where(meets, right, middle)
        upper_steps += 1
        if upper_steps > 32:
            raise AssertionError('finite FP32 upper search exceeded its integer width')
    upper = left
    lower_values, upper_values = (key_floats(lower), key_floats(upper))
    lower_output, upper_output = (head(lower_values), head(upper_values))
    lower_exact = torch.all(lower_output == target, dim=0)
    upper_exact = torch.all(upper_output == target, dim=0)
    feasible = (lower <= upper) & lower_exact & upper_exact
    unique = feasible & ((lower == upper) | (lower_values == upper_values))
    lower_neighbor = head(key_floats(lower - 1))
    upper_neighbor = head(key_floats(upper + 1))
    lower_neighbor_excluded = torch.any(lower_neighbor != target, dim=0)
    upper_neighbor_excluded = torch.any(upper_neighbor != target, dim=0)
    if torch.any(feasible & (~lower_neighbor_excluded | ~upper_neighbor_excluded)):
        raise AssertionError('a reported feasible interval omitted an exact neighboring value')
    rows = []
    for index in range(target.shape[1]):
        rows.append({'output_coordinate': index, 'lower_ordered_key': int(lower[index]), 'upper_ordered_key': int(upper[index]), 'lower_float32': float(lower_values[index]), 'upper_float32': float(upper_values[index]), 'feasible': bool(feasible[index]), 'unique_numerical_value': bool(unique[index]), 'representable_values_in_interval': int(upper[index] - lower[index] + 1) if feasible[index] else 0, 'lower_matches_every_calibration_logit': bool(lower_exact[index]), 'upper_matches_every_calibration_logit': bool(upper_exact[index]), 'lower_neighbor_excluded': bool(lower_neighbor_excluded[index]), 'upper_neighbor_excluded': bool(upper_neighbor_excluded[index])})
    return {'rows': rows, 'coordinates': len(rows), 'feasible_coordinates': int(feasible.sum()), 'unique_coordinates': int(unique.sum()), 'all_coordinates_feasible': bool(feasible.all()), 'all_coordinates_unique': bool(unique.all()), 'lower_bisection_steps': lower_steps, 'upper_bisection_steps': upper_steps, 'vector_head_evaluations': head.vector_evaluations, 'actual_linear_tensor_calls': head.actual_linear_calls, 'comparison': 'exact native float32 equality, no expanded tolerance', 'assumption': 'coordinatewise monotonic bias addition under the fixed same-batch CPU F.linear implementation'}

def apply_patch(model, calib_data):
    head = model.backbone.fc
    captured = []
    handle = head.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    try:
        with torch.no_grad():
            prediction = model(calib_data['inputs'])
    finally:
        handle.remove()
    with torch.no_grad():
        hidden = torch.cat(captured)
        native = HeadReplay(hidden, head.weight.detach(), model.features.batch_size)
        if not torch.equal(native(head.bias.detach()), prediction):
            raise AssertionError('same-batch native head replay differs')
        result = feasible_bias_intervals(native, calib_data['target'])
        indices = [row['output_coordinate'] for row in result['rows'] if row['unique_numerical_value']]
        if not indices:
            raise ValueError('calibration identifies no exact bias coordinate')
        unchanged = head.bias.detach().clone()
        for row in result['rows']:
            if row['unique_numerical_value']:
                head.bias[row['output_coordinate']] = row['lower_float32']
        others = [i for i in range(len(head.bias)) if i not in indices]
        if not torch.equal(head.bias[others], unchanged[others]):
            raise AssertionError('unidentified coordinates changed')
        print(json.dumps({'calibration_unique_coordinates': indices,
            'unique_count': len(indices), 'actual_backbone_forwards': len(captured),
            'healthy_checkpoint_or_evaluation_read': False,
            'unidentified_coordinates_preserved': True}))
    return model
