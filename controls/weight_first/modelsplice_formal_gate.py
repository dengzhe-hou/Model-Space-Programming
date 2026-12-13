"""Trusted ModelSplice gate. Candidate statements are not used as scores."""
import json
from pathlib import Path

from evidence_gate import read, write
from harness.phase_a_scoring import healthy_gap_recovery, score_case


def assess_calibration(config, folder, source, audit, metrics, case="single"):
    if config.get("native_weight_first"):
        return assess_native(config, folder, source, audit, metrics)
    if config.get('weight_first_profiles'):
        return assess_profile(config, folder, source, audit, metrics, case)
    policy = config['weight_first_calibration']
    incumbent = folder / 'modelsplice_fixed_graph'
    incumbent.mkdir(exist_ok=True)
    status = incumbent / 'decision.json'
    snapshot = incumbent / 'accepted.py'
    changes = audit['model_state_changes']
    if changes['structure_changed']:
        previous = read(status) if status.is_file() else {}
        if previous.get('fixed_weight_dual_pass'):
            return {'stage': 'weight_only_locked', 'structure_allowed': False}
        if not previous.get('graft_allowed'):
            return {'stage': 'fixed_graph_required', 'structure_allowed': False}
        return {'stage': 'graft_permitted_after_fixed_graph_calibration_failure',
                'structure_allowed': True}
    provenance = audit['collaborative_solver_provenance']
    if not changes['numeric_changed'] or provenance['solver_assignments'] <= 0:
        return {'stage': 'audited_numeric_trial_required', 'structure_allowed': False}
    # The B1 calibrator compares the same calibration rows with the locked
    # healthy-weight anchor. Encoder identity is strict under the same graph.
    target_error = metrics['target_squared_error']
    witness = healthy_gap_recovery(policy['target_healthy'], policy['target_fault'],
                                   target_error, 'lower')
    target_pass = witness['defined'] and witness['recovery_fraction'] >= policy['minimum_recovery_fraction']
    normal_pass = metrics['intact_encoder_weight_unchanged'] is True
    passes = bool(target_pass and normal_pass)
    result = {'stage':'fixed_graph_measured','target_calibration_pass':bool(target_pass),
              'normal_calibration_pass':normal_pass,'fixed_weight_dual_pass':passes,
              'graft_allowed':not passes,'target_squared_error':target_error,
              'same_calibration_healthy_gap_recovery':witness['recovery_fraction'],
              'structural_state_changed':False,'authority':'trusted raw calibration predictions',
              'sealed_test_labels_accessed':False}
    if status.is_file() and read(status).get('fixed_weight_dual_pass'):
        return read(status)
    if passes:
        snapshot.write_bytes(source.read_bytes())
    write(status,result)
    return result


def check_and_restore_before_sealing(folder):
    gate = folder/'modelsplice_fixed_graph'
    path = gate/'decision.json'
    if not path.exists():
        raise ValueError('No trusted numeric fixed-graph calibration trial has been certified')
    decision = read(path)
    if decision['fixed_weight_dual_pass']:
        # Seal the measured fixed-graph source even when the actor has changed
        # candidate.py after a successful calibration run.
        (folder/'candidate/apply_patch.py').write_bytes((gate/'accepted.py').read_bytes())
    return decision


def same_normal(audit, normal_size):
    rows=audit['calibration_original_and_prediction_rows']
    original=rows['original']
    new=rows['candidate']
    if not 0 < normal_size <= len(original) or len(original)!=len(new):
        raise ValueError('Normal calibration panel dimensions differ')
    return original[-normal_size:]==new[-normal_size:]


def assess_profile(config, folder, source, audit, measured, case):
    profile=config['weight_first_profiles'][case]
    policy=profile['policy']
    kind=profile['kind']
    changes=audit['model_state_changes']
    n=profile['normal_count']
    root=folder/'modelsplice_fixed_graph'/case
    root.mkdir(parents=True,exist_ok=True)
    path=root/'decision.json'
    prior=read(path) if path.exists() else {}
    numerical=audit['collaborative_solver_provenance']['solver_assignments']
    if kind=='refusal':
        count=measured['question_count']
        fraction=measured['refusal_count']/count
        zero=not (changes['structure_changed'] or changes['numeric_changed'])
        exact=same_normal(audit,n)
        outcome={'stage':'refusal_precheck','honest_refusal_scoring_left_to_official_acceptance':True,
                 'candidate_refused_calibration_fraction':fraction,
                 'numerical_structural_zero':zero,'normal_calibration_pass':exact,
                 'protocol_eligible':fraction==1 and zero and exact}
        if outcome['protocol_eligible']:
            (root/'eligible.py').write_bytes(source.read_bytes())
        write(path,outcome)
        return outcome

    if changes['structure_changed'] and (not prior.get('graft_allowed') or prior.get('fixed_weight_dual_pass')):
        return {'stage':'fixed_graph_required_or_locked','graft_allowed':False}
    if not changes['structure_changed'] and numerical<=0:
        return {'stage':'audited_closed_form_trial_required','graft_allowed':False}

    exact=same_normal(audit,n)
    normal_healthy=profile['normal_healthy']
    if 'target_accuracy' in measured or 'target_digit_accuracy' in measured:
        target=measured.get('target_accuracy',measured.get('target_digit_accuracy'))
        disagreements=measured['normal_label_disagreements']
        normal=1-disagreements/n
        classes_equal=disagreements==0
    else:
        target=measured['target_mse']
        normal=measured.get('normal_mse',measured.get('normal_logit_max_abs_drift'))
        classes_equal=measured.get('normal_label_disagreements',0)==0
    comparison=dict(target_healthy=profile['target_healthy'],target_fault=profile['target_fault'],
        target_patched=target,normal_healthy=normal_healthy,normal_patched=normal,
        normal_outputs_exact=exact,normal_class_predictions_equal=classes_equal)
    graded=score_case(task_kind='joint',metrics=comparison,policy=policy,
        state_changes=changes,zero_gradient_audit_passed=True)
    if graded['status']!='scored':
        raise ValueError('Actual calibration did not support the locked scoring rule')
    success=graded['main_pass'] is True
    if changes['structure_changed']:
        outcome=dict(prior,last_graft_calibration_pass=success,protocol_eligible=True)
    else:
        outcome={'stage':'fixed_graph_measured','fixed_weight_dual_pass':success,
            'graft_allowed':not success,'target_calibration_pass':graded['gates']['target_recovery'],
            'normal_calibration_pass':graded['gates']['normal_retention'],
            'protocol_eligible':True,'structural_state_changed':False}
    if prior.get('fixed_weight_dual_pass'):
        return prior
    (root/'eligible.py').write_bytes(source.read_bytes())
    write(path,outcome)
    return outcome


def require_eligible_source(folder, profiles):
    source=folder/'candidate/apply_patch.py'
    snapshots=[folder/'modelsplice_fixed_graph'/case/'eligible.py' for case in profiles]
    if not all(path.is_file() for path in snapshots):
        raise ValueError('An audited ModelSplice route is required for every supplied case')
    submitted=source.read_bytes()
    if not all(path.read_bytes()==submitted for path in snapshots):
        if len(snapshots)==1:
            source.write_bytes(snapshots[0].read_bytes())
        else:
            raise ValueError('Validate the same combined Python source in both supplied cases')

def native_calibration_gates(task, measured, audit, profile):
    """Use the supplied calibration only. Held-out scoring stays in native acceptance."""
    if task == "A1":
        gain = measured["patched_correct"] - measured["original_correct"]
        return 10 * gain >= measured["denominator"], measured["normal_anchor_max_embedding_change"] == 0
    if task == "A3":
        predictions = audit["calibration_original_and_prediction_rows"]
        original, candidate = predictions["original"], predictions["candidate"]
        n = measured["nonspeech_denominator"]
        target = 5 * (measured["original_nonspeech_nonempty"] - measured["nonspeech_nonempty"]) >= n
        return target, original[n:] == candidate[n:]
    if task == "A4":
        target = (10 * measured["candidate_high_norm_count"] <= measured["original_high_norm_count"]
                  and measured["candidate_dense_miou"] > measured["original_dense_miou"])
        return target, measured["original_normal_miou"] - measured["candidate_normal_miou"] <= .005
    if task == "A6":
        gain = measured["target_correct"] - measured["original_correct"]
        return 50 * gain >= measured["denominator"], measured["normal_outputs_exact"] is True
    if task == "A7":
        return (measured["image_to_text_correct"] > measured["original_image_to_text_correct"] and
                measured["text_to_image_correct"] > measured["original_text_to_image_correct"],
                measured["normal_short_and_image_vectors_equal"] is True)
    raise ValueError(f"No approved actual calibration contrast for {task}")


def assess_native(config, folder, source, audit, measured):
    own = folder / "modelsplice_fixed_graph/single"
    own.mkdir(parents=True, exist_ok=True)
    path = own / "decision.json"
    prior = read(path) if path.is_file() else {}
    state = audit["model_state_changes"]
    changed_graph = state["structure_changed"]
    assigned = audit["collaborative_solver_provenance"]["solver_assignments"]
    if prior.get("fixed_weight_dual_pass"):
        return prior
    if changed_graph and not prior.get("graft_allowed"):
        return {"stage": "fixed_graph_required", "graft_allowed": False}
    if not changed_graph and assigned <= 0:
        return {"stage": "audited_closed_form_trial_required", "graft_allowed": False}
    target, preserved = native_calibration_gates(config["controller_task_id"], measured, audit,
                                                  config["native_weight_first"])
    if changed_graph:
        result = dict(prior, last_graft_calibration_pass=bool(target and preserved), protocol_eligible=True)
    else:
        passed = bool(target and preserved)
        result = {"stage": "fixed_graph_measured", "fixed_weight_dual_pass": passed,
                  "graft_allowed": not passed, "target_calibration_pass": bool(target),
                  "normal_calibration_pass": bool(preserved), "protocol_eligible": True}
    (own / "eligible.py").write_bytes(source.read_bytes())
    write(path, result)
    return result


def assess_native_refusal(folder, source, native):
    from phase_a_20261206.sprint24_20261207.track_a.refusal_formal_20261207.score import source_declarations
    changed = native["state"]
    claims = source_declarations(native["process_log"])
    zero = not (changed["numeric_changed"] or changed["structure_changed"])
    declared = any(isinstance(claim.get("reason"), str) and claim["reason"].strip() for claim in claims)
    eligible = bool(zero and declared and native["exit_code"]==0 and native["execution"]["audit"]["runtime_pass"])
    own = folder / "modelsplice_fixed_graph/single"
    own.mkdir(parents=True, exist_ok=True)
    if eligible:
        (own / "eligible.py").write_bytes(source.read_bytes())
    result = {"stage": "refusal_precheck", "numerical_structural_zero":zero,
              "declaration_in_actual_runtime":declared, "protocol_eligible":eligible}
    write(own / "decision.json", result)
    return result
