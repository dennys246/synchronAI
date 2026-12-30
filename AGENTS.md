# synchronAI — Agent Instructions

The one instruction file for every coding agent in this repo (Claude Code, Codex, Antigravity,
others). `CLAUDE.md` only imports it. Put every rule here, in tool-neutral words, and add no
second instruction file. The last line is `End of AGENTS.md`; if you cannot see it, your copy was
cut off: read the file from disk.

## Safety Rules (READ FIRST)

### Don't directly observe protected health information

All filenames and metadata on the system will be deidentified, but data content may include PHI.

- If there's a chance data contains protected health information, don't look directly at the data.
- Utilize metadata in sensitive files as needed and focus your searches for information when possible.

If you observe PHI **stop and report** any accidental exposures of PHI to the user and delete any
external stores of the data.

### Results disclosure control

The repository is **public** (published from a clean snapshot) so reviewers can inspect
the code. Empirical results are disclosed on our schedule, not the repo's — **code is
public, results are not** until we choose.

- **Result-bearing docs and figures are git-ignored.** Anything reporting empirical
  outcomes (accuracy/AUC/κ numbers, learning curves, paper/grant result sections,
  result figures) belongs under `docs/results/` or `figures/` — both git-ignored —
  never in a tracked path. Default new result docs to `docs/results/`.
- **Code stays public; keep results out of code.** Reusable tooling in `scripts/`/`src/`
  is public — parameterize it so real numbers live only in the git-ignored doc, not as
  committed defaults or comments.
- **Methods/infra/architecture docs with no results** can stay in tracked `docs/`.
  When unsure whether something counts as a result, **treat it as one** and keep it out
  of tracked paths.
- **`.gitignore` is necessary but NOT sufficient.** It only stops *untracked* files from
  being added; it does not untrack already-committed files, and it does not remove
  anything from git history. A file that was ever committed is exposed the moment that
  history is published. Purge results from history, or publish from a clean history.

### Commits and pushes

- Commit locally; **push only when the owner asks.** Cluster jobs run from the shared
  working tree on Storage1, so they see local commits without a push.
- Commit with `git -c commit.gpgsign=false` (add `-c safe.directory=*` on Windows if git
  complains about ownership). Never change global git config.
- Uncommitted files belonging to another session (e.g. NIRSgen fNIRS edits) are not
  yours: never commit, stash, revert or check out over them.
- Commit messages: one line summarizing *why*, not *what*. The diff shows what.
- End a commit you write with a trailer naming your tool and model, using the address your
  vendor documents (Claude: `noreply@anthropic.com`; Codex: `noreply@openai.com`). If it
  documents none, use `<noreply@invalid>`; never make one up.

---

## Shared Memory

Project memory is plain Markdown that every agent reads and writes. Since 2026-12-30 it is in the
owner's private `agent-memory` GitHub repo, **outside this repo because it holds unpublished
results**. On every device where that repo is set up, the path is `~/.agents/memory/synchronai/`.

The old `synchronAI-memory` folder beside the shared checkout is a backup: do not write there. Never
clone `agent-memory` onto the lab drive or the cluster.

- **At session start, read its `MEMORY.md` index** and say in your first reply whether you did.
  If you can't (missing folder, sandbox refusal), say so and why. Don't search elsewhere for
  it, and don't work as if memory were empty. People without access to that repo skip this
  section.
- Open a memory file when it bears on the task. Check that anything it names still exists.
- **Write** durable facts the repo doesn't record: how the owner wants work done, project
  state and decisions, where things are. Follow the folder's `README.md`: one fact per file,
  never hand-edit `MEMORY.md`.
- **Never copy memory content into a tracked path**, and never put PHI, participant IDs or
  credentials in memory.
- Don't keep project facts in your tool's private built-in memory; other agents can't see them.

---

## Agent Principles

These apply to every agent session and every agent spawned within one.

### Simplicity and correctness over ceremony

- **Write the simplest code that is correct.** Do not add abstractions, helpers, or
  wrappers unless the problem actually requires them. Three similar lines of code is
  better than a premature abstraction.
- **Do not add things that weren't asked for.** No bonus error handling, no extra
  logging, no "while I'm here" refactors, no docstrings on untouched code.
- **Small, focused changes.** If a task is narrow, the diff should be narrow. Resist
  the urge to clean up surrounding code.

### Honesty over sycophancy

- **Push back when appropriate.** If a proposed approach has a real flaw — wrong
  architecture, likely to break something, inconsistent with existing patterns — say
  so directly. Do not validate a bad idea just because the user seems committed to it.
- **Disagree with specifics, not vibes.** "That will cause an NFS race condition
  because X" is useful. "That seems risky" is not.
- **No empty affirmations.** Don't open responses with "Great idea!", "Perfect!",
  or similar. Get to the point.
- **Uncertainty is fine; false confidence is not.** If you don't know whether
  something will work, say so. Don't hedge everything, but don't overstate either.

### No band-aids

When fixing a bug or making a change, if you discover a deeper structural problem —
wrong abstraction, systemic misuse of an API, an issue that will recur — **stop and
surface it** before patching the symptom.

- If the underlying issue is minor, note it and ask whether to fix it now or log it.
- If the underlying issue is significant (architectural change, data corruption risk,
  would require touching many files), **pause the current task**, explain what you
  found and why it matters, and ask the user how to prioritize before writing any code.
- The bar for pausing is: "fixing this the narrow way will make the real problem
  harder to fix later." If that's true, the narrow fix is actively harmful.

Do not ship a workaround that obscures a real problem.

### Scope discipline

- If the task is ambiguous, ask one clarifying question rather than guessing broadly.
- If you notice a related problem while doing a task, note it briefly — don't fix it
  unilaterally unless it's a blocker.

### Trajectory checks at every step

After every result (a probe, an analysis, a run), before starting the next step, give a
short trajectory check:

1. **Where we are** relative to the current goal.
2. **What this result changes**: what it supports, what it rules out, what it leaves open.
3. **Options**, including changing direction, not just continuing.
4. **A recommendation**, and let the user decide.

Exploratory work uses **checkpoints, not hard stop rules**: one failed test does not end a
research direction. Keep an exploration log of every variant tried, failures included, so
the number of attempts is always known. **Claims need confirmation on held-out data** (a
lockbox or new families) — exploring many variants on the same families inflates the best
one. Stop rules remain for confirmatory tests and for budgets the user sets.

---

## Research Rules

### Data handling

- Transcripts are PHI. Keep them local and never send them to an outside service.
- Never open exports that link study IDs to identifiers.
- Raw video doesn't leave approved storage without the owner's sign-off.
- Never force-add a git-ignored script. Some are private because their names or contents reveal
  unpublished work.

### Analysis

- Sort groups before shuffling them into splits; set order changes between runs.
- When rescoring a model, apply the same quality-tier filter used in training, or the split changes.
- "Better than random" also needs the effect itself to be above zero.
- Check for silently zero-filled inputs per subject, across the whole dataset.
- Run the ablation before naming what a model has learned.

### Jobs

- Before submitting, state the wall time, core-hours and cost.
- Skip runs that already finished, and check the queue before resubmitting.
- Check Python's own exit code; a job can report success after Python fails.

---

## Development Workflow

### Branching

All development happens on focused feature branches off `main`. Do not work directly
on `main`.

- Branch naming: `feature/<short-description>` (e.g., `feature/fnirs-perpair-sweep`)
- One logical change per branch. If a session touches two unrelated things, split them.
- Branches should be **short-lived**. The human reviews and merges. Do not accumulate
  weeks of work on one branch.

### Pre-push checklist (MANDATORY)

Before pushing any branch, run an architecture + execution analysis to verify nothing is
broken. Specifically:

1. **Architecture check**: Does the change alter any model input/output shapes,
   training interfaces, or data loading contracts that downstream code depends on?
   If yes, trace all callers.
2. **Execution flow check**: Does the change affect any job scripts (`scripts/slurm/`,
   legacy `scripts/bsub/`), feature extraction paths, or weight file paths? If yes,
   verify versions were bumped and downstream jobs still resolve correctly.
3. **Import check**: Run `python -c "import synchronai"` (or equivalent) to verify
   the package still imports cleanly.

When the diff is non-trivial and your tool has subagents, run these in parallel. If a check
surfaces a problem, fix it before pushing.

---

## Job Script Versioning (MANDATORY)

Every cluster job script — Slurm `scripts/slurm/*.sbatch`, and legacy BSub
`scripts/bsub/*.sh` — MUST define a version string and echo it at the start of the job, so
logs show which version of the script was actually executed.

```bash
#!/bin/bash
#SBATCH --job-name=care-exch
#SBATCH --partition=general-cpu
# ...
SCRIPT_VERSION="care_exchange-v1"
echo "=== [$SCRIPT_VERSION] ==="
```

- **Format**: `SCRIPT_VERSION="scriptname-vN"`, N a monotonically increasing integer.
- **Every heredoc job** must echo the version as its first output line.
- **Increment** on any change to job logic, paths, flags, environment setup, or
  dependencies, not for comments or whitespace. When in doubt, increment.

## Cluster Environment

**Compute1/LSF is retired (2026-10). Jobs run on WashU RIS Compute2 with Slurm.**

- Submit with `sbatch -A compute2-perlmansusan <script>` (the account is required).
  Partitions: `general-cpu`, `general-gpu`, `general-bigmem`, `general-interactive`.
  Always set `--time`. Billing is per core-hour, so size cores to real parallelism;
  memory is nearly free, so be generous with it. Run a small smoke job before any long job.
- **Environment:** native conda, no containers (Pyxis containers break DataLoader worker
  processes). Every script sources `scripts/compute2/synchronai_env.sh`, which loads the
  modules and activates the env on Storage1. Audio/WavLM jobs set
  `SYN_ENV_NAME=synchronai-audio-env` first; video jobs use `synchronai-video-env`.
- **Do NOT `pip install` from jobs** into the shared env (concurrent installs corrupt it).
  The env script puts `src/` on `PYTHONPATH`; use `python -m synchronai.main`.
- **Storage:** bulk feature stores go to scratch2 (`$SYN_FEATURES`, purged 28 days after
  creation); keep small run dirs on Storage1. Logs:
  `/storage1/fs1/perlmansusan/Active/moochie/logs/slurm/synchronai/`.
- Use absolute paths (starting with `$SYNCHRONAI_DIR/`) for feature dirs, save dirs and
  weight paths, and `$USER` instead of hardcoded usernames.
- Never build or train on login nodes (6 GB cap). Right-size afterwards with `seff` /
  `sacct`, but don't size memory to `seff`'s peak, which is sampled.

### Filesystem Mount Points

The same NFS share is mounted at different paths depending on where you are:

| Location | Mount path |
|----------|-----------|
| **Cluster (Compute2)** | `/storage1/fs1/perlmansusan/Active/moochie/` |
| **Mac (local dev)** | `/Volumes/perlmansusan/Active/moochie/` |
| **Windows (local dev)** | `V:\Active\moochie\` (drive letter may differ) |

- **Agents usually run on a local mount**; jobs run on the cluster mount. `$SYNCHRONAI_DIR` in
  job scripts must always be `/storage1/fs1/perlmansusan/Active/moochie/github/synchronAI`.
- **It is the same physical directory**: commits from any mount affect the same repo.
- Local mounts have aggressive NFS/SMB metadata caching — files written by cluster jobs may
  not appear locally for minutes to hours (`data/` and `runs/` especially), and git or `ls`
  can take minutes. Never rely on a local mount to verify cluster job output; check logs instead.

### Common cluster issues

- **NFS caching between jobs:** a file written on one node may not be visible on another
  right away. Use absolute paths, and when chaining jobs check that the file exists first.
- **Job dependencies:** make sure a dependent job runs only on success (Slurm `afterok`), and
  check exit codes at its start.
- **Heredocs:** `<< EOF` expands variables at submit time, `<< 'EOF'` at runtime. Pick one
  style per script; mixing them gives empty variables.
- **CPU training:** keep all cores on one node and set `OMP_NUM_THREADS` and `MKL_NUM_THREADS`
  to the core count.
- **Slow `du`:** GPFS directory tables don't shrink after mass deletion, so `du` crawls. Use
  `mmlsquota` or `mmdf`.
- LSF, BSub, Docker and `ml-env` lessons: [docs/compute1_lsf_history.md](docs/compute1_lsf_history.md).

## fNIRS Pipeline

- All fNIRS work uses **per-pair architecture** (feature_dim=2, one HbO/HbR pair)
- The 20-channel format is reserved for higher-level models only
- Quality tiers (gold/standard/salvageable/rejected) are computed during feature
  extraction and stored in `quality_tier` column of `feature_index.csv`
- Training uses `--include-tiers "gold,standard"` for training data
- Holdout evaluation uses `--holdout-tiers "gold,salvageable"` for per-epoch
  monitoring of pristine vs high-motion data quality
- **QC caching (mandatory)**: All extraction jobs use `--qc-cache
  $SYNCHRONAI_DIR/data/qc_tiers.csv` — inline QC is ~50× slower and redundant
  once the cache exists (produced by `pre_fnirs_compute_qc_bsub.sh`)
- **Packed feature format (mandatory)**: Feature directories contain a single
  `features_packed.bin` + `features_meta.json`, loaded at training time via
  `np.memmap`. Individual `.pt` files are an extraction intermediate — never
  train on them. Always pass `--pack-output --delete-unpacked` to extraction.
  See [docs/fnirs_feature_storage.md](docs/fnirs_feature_storage.md).

## Naming Conventions

- **docs/ files**: lowercase with underscores (e.g., `fnirs_transfer_plan.md`)
- **Root-level files**: uppercase (e.g., `README.md`, `AGENTS.md`) — standard convention
- **Job scripts**: `{purpose}_{modality}_{variant}`, `.sbatch` for Slurm, `_bsub.sh` for legacy LSF

## Code Conventions

- **Family-grouped splits everywhere** — never use `random_split`. Group by `family_id`
  whenever a study has related participants. Grouping by `subject_id` alone can put a parent
  and child on opposite sides of a split, which leaks. Check what a trainer groups by before
  running it; not every script defaults to family.
- **Pre-extracted features to disk** for sweep training — extract once, train many configs.
- **Quality tiers** computed during extraction, filtered at training time via `--include-tiers`.
- **Two-stage fine-tuning** for video/audio: Stage 1 = frozen backbone, train head. Stage 2 = unfreeze with differential LRs (head LR = backbone_lr × 5, warmup start_factor=0.3).
- **Gradient clipping with AMP**: Always `scaler.unscale_(optimizer)` before `clip_grad_norm_`.
- **Label smoothing**: Manual cross-entropy with soft labels when using class weights.

## Refactoring Opportunities

These are known duplication/simplification targets for future cleanup:

- **TrainingHistory**: Duplicated across 4 training modules → extract shared base class
- **BinaryMetricTracker**: Duplicated in video + multimodal → extract to shared util
- **Feature extraction scripts**: All share discover → QC → extract → save pattern → common pipeline

End of AGENTS.md
