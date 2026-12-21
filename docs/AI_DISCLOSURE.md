# Disclosure of AI-assisted work

The project brief states: *"AI-assisted work must be disclosed."*

**Tool used:** Claude (Anthropic), an AI coding assistant, used through Claude Code.

**What it was used for**

- Proposing the project structure and the experiment plan from the course
  slides and the project brief.
- Drafting the Python source code (algorithms, pipeline, experiment
  scripts, command-line tool and Streamlit application).
- Drafting the technical report text and this documentation.

**What it was NOT used for**

- No AI model, pretrained network or deep-learning method is part of the image
  processing itself. Every processing step is a classical technique from the
  course (intensity transformations, histogram processing, spatial and
  frequency-domain filtering).
- No result was invented: every number in the report comes from the CSV files in
  `results/`, produced by the scripts in `scripts/` (reproducible with
  `python scripts/run_all.py`).

**Student responsibility**

The student(s) reviewed, ran and verified all code and results, can reproduce
every figure and table, and can explain and modify every function (see
`docs/` and the unit tests that reproduce the worked examples of the slides).

> Edit this file to describe precisely how *you* used the assistant and what you
> changed or verified yourself.
