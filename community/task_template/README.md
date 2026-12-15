# Propose a repair task

[Open a task proposal](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml) with a reproducible failure, the data and model licenses, and the checks a patch must pass. A maintainer will review the design before you prepare a pull request. Community tasks leave the 23 published MSP-Bench v1 tasks and their scores unchanged.

## Try the example

From the repository root, run these commands with Python 3.9 or later. They use only the standard library and make no network or model API calls.

```bash
python community/task_template/example.py
python -m unittest discover -s community/task_template
```

The [model](model.py) has two ReLU units. One reads positive inputs and the other reads negative inputs. The first unit has the wrong output weight. The [reference patch](apply_patch.py) fits that weight by least squares using three positive examples. The [evaluator](example.py) checks three different positive inputs and three negative inputs.

A patch passes this example if it removes at least 95% of the original mean squared error on the positive inputs and preserves every negative-input output exactly.

| Patch | Error removed | Normal outputs unchanged | Result |
| --- | ---: | --- | --- |
| Original model | 0% | Yes | Fail |
| Fit the damaged weight | 100% | Yes | Pass |
| Overwrite both weights | 100% | No | Fail |

This small public example runs in one process. The patch receives only the model and calibration data, but anyone can read the test examples. It demonstrates the interface and cannot establish blind performance, enforce the forward budget, or replace the [two-stage cold check](../../STATUS.md). The published tasks have [their own thresholds](../../tasks/track_b/THRESHOLDS.md).

## Prepare a pull request

After discussing the issue, copy this directory to `community/tasks/<short-name>/`. Replace the example, tests, and this README with your task. Link the issue in your pull request and include the commands and expected results for each control.

Maintainers check the following by hand.

- **Failure and provenance.** Pin the model revision and dataset version. Explain how to reproduce the failure, including any injected fault. Provide download instructions for assets that cannot be redistributed.
- **Split and budget.** Document exactly what the editor sees, how calibration and evaluation examples stay separate, and the time and forward limits. Keep held-out targets out of the patch and editor inputs.
- **Reference and controls.** Implement `apply_patch(model, calib_data)` without parameter gradients. Define target recovery and normal retention before testing. Show both the reference result and a plausible bad patch that fails. For abstention, check missing evidence and answerable inputs separately.
- **Mechanism.** Identify fitted parameters, buffers, and graph edits. Show how to detect fitted values hidden in ordinary attributes or closures, memorized answers, and a replacement predictor that bypasses the backbone.

For other contributions, see the [contributing guide](../../CONTRIBUTING.md).
