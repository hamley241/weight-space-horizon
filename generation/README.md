# Generation reliability

`PREREGISTRATION.md` is the frozen protocol for re-running Experiment 5's one-shot network
generation many times and scoring every result under the sweep's seeds. It was committed before
the first attempt.

`codex_home_template.*` are the two configuration files of the per-attempt CLI home: the authors'
released `harness/codex_config.toml` with their redaction placeholder for the instructions path
replaced (shown here as `<template dir>`; the hash in the preregistration is of the file with the
real absolute path substituted), and their one-line `harness/instructions.md`, byte-identical.
The third file in the template, the credential, is never committed.

The prompts are the authors' byte-exact `message.txt` per game; they embed MinAtar source under
GPL-3.0 and so are not redistributed here. Their SHA-256s are in the preregistration.

**Results: [`RESULTS.md`](RESULTS.md).** The main run (300 attempts, n = 100 per game as locked in
`FREEZE-N.md`) finished 2026-11-08. Attempt records, event streams, parsed networks and per-episode
scores are in `attempts/main/` (pilot, excluded from inference, in `attempts/pilot/`); the analysis
output of `analyze_generation.py` is in `reports/main/`; the alternative-reader sensitivity is in
`reports/sensitivity_relaxed/` and `sensitivity/relaxed_plus/`; the scorer oracle and the action-level
comparison are in `sensitivity/oracle/` and `sensitivity/action_level/`. The driver is `generate.py`;
the scorer is `score_networks.py`. Absolute local paths in the records are replaced by `<study>`,
`<repo>`, `<prompts>`, `<template>` and `<home>`.
