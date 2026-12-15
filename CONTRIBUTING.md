# Contributing to MSP-Bench

[Report a correction](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=correction.yml) · [Suggest a method](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=method.yml) · [Propose a task](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml)

For a new task, start with the [runnable template and review criteria](community/task_template/). A proposal can extend the community collection without changing any of the 23 MSP-Bench v1 tasks. For a correction, link the affected file or result and show how to reproduce the discrepancy.

## Try the workflow locally

Run these commands at the repository root with Python 3.9 or later. They use only the standard library. The small model shows why a patch that fixes a target can still fail the retention check. The remaining commands use already scored runs from the paper to demonstrate the submission format.

```bash
python community/task_template/example.py
python community/results.py evaluate --csv scores/per_run.csv --arm astra_clean
python community/results.py pack --csv scores/per_run.csv --arm astra_clean --metadata community/example.json --out example-result.json
python community/results.py check example-result.json
```

The example has 32/36 Track B repairs, 8/15 Track A repairs and an equal-track mean of 71.1%. The architecture and joint subset has 28/33 passes. Keep this example local.

## Submit your results

1. Fork the repository and create a branch. Use the original v1 splits, checks and budgets. Explain your evaluation setup and any differences in the PR. Public Track B test labels make this an open reproduction. See [STATUS.md](STATUS.md) for the original environment requirements.
2. Export a CSV with `arm,task,repeat,main_pass`. Use the task IDs in [per_run.csv](scores/per_run.csv). For the selected arm, supply all 23 tasks, each with repeat 1 or each with repeats 1, 2 and 3. Use `true` or `false` for each scored outcome. A blank outcome stays unresolved in a local evaluation and prevents packaging. Include unsuccessful runs.
3. Copy [example.json](community/example.json) to `method.json`. Replace every field. Use a unique lowercase ID such as `my-method`, a descriptive name, an HTTPS link to public evidence and notes on the model revision, data, seeds, budgets and use of gradients. Keep credentials, private inputs and lab paths out of the submission.
4. Replace the sample identifiers below. The JSON filename must match the metadata ID. Packing directly into `community/submissions/` also regenerates the website index from all submissions.

```bash
python community/results.py evaluate --csv my-runs.csv --arm my-arm
python community/results.py pack --csv my-runs.csv --arm my-arm --metadata method.json --out community/submissions/my-method.json
python community/results.py check community/submissions/my-method.json
python community/results.py build --check
git add community/submissions/my-method.json docs/community.json
```

5. Commit those two files and open a [pull request](https://github.com/dengzhe-hou/Model-Space-Programming/compare) against `main`. Link the implementation, public run evidence and commands. To resolve an index conflict after another merge, update your branch and run `python community/results.py build` again.

## How results appear

The calculator recomputes the 50/50 mean of the 12 Track B and five Track A repair tasks. It reports abstention separately for the four Track B tasks and A9/A10. CI checks task coverage, duplicates and the generated index. A maintainer reviews the evidence and terms before merging. These checks cannot independently certify the reported outcomes.

After merge, GitHub Pages publishes the updated [community results](https://dengzhe-hou.github.io/Model-Space-Programming/#community) in ID order. The paper table and archived scores stay separate.
