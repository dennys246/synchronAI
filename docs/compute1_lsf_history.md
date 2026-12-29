# Compute1/LSF history

Compute1 and LSF were retired in 2026-10; jobs now run on Compute2 with Slurm. These notes were
moved from the agent instructions unchanged. Use them to read old `scripts/bsub/` scripts and logs,
not as rules for new jobs: those are in [AGENTS.md](../AGENTS.md). See also
[ris_bsub_reference.md](ris_bsub_reference.md).

## pip install race condition
Multiple Docker containers running `pip install -e .` into the same shared NFS venv
corrupt the environment. **Fix**: Use `PYTHONPATH` instead of installing. See Cluster
Environment section above.

## Stale entry points
`ml-env/bin/synchronai` gets corrupted when multiple jobs install concurrently.
**Fix**: Removed `console_scripts` from `pyproject.toml`. Use `python -m synchronai.main`
instead of the `synchronai` CLI entry point.

## Heredoc variable expansion
Unquoted heredocs (`<< EOF`) expand variables at submit time. Quoted heredocs (`<< 'EOF'`)
expand at runtime. Both work if used consistently, but mixing them in the same script
causes empty variables. Pick one style per script and stick with it.

## `source` vs `.` in BSub scripts
LSF executes heredoc job bodies as POSIX `/bin/sh` scripts, not bash. `source` is a
bash built-in — it does not exist in `/bin/sh`. Use `.` instead:
```bash
# Wrong (fails silently in sh, never activates the venv):
source $SYNCHRONAI_DIR/ml-env/bin/activate
# Correct:
. $SYNCHRONAI_DIR/ml-env/bin/activate
```
Scripts with `#!/bin/bash` shebangs are fine. The failure mode is silent: `source: not
found` prints but the job continues with the system Python, not ml-env.

## CPU training jobs hang silently when LSF slots fragment across hosts
**Symptom**: A training job (LSTM, transformer, anything sequential) reports `RUN`
in `bjobs` for hours or days while doing zero work. `bjobs -l <JOBID> | grep -A5
"CPU USAGE"` shows `CPU PEAK: 0.00 / CPU AVERAGE EFFICIENCY: 0.00%`. Memory usage
is stable, so it's not OOM. Process is alive but doing nothing.

**Confirmed cases**: `small_lstm64` (job 441996, silent for 4 days), `medium_lstm64`
(job 564586, silent for 13+ hours mid-epoch 17). Both ran without `span[hosts=1]`
and without `OMP_NUM_THREADS`. Both got LSF execution hosts like
`1*compute1-exec-411 + 3*compute1-exec-188` (slots scattered across 2+ hosts).

**Hypothesis**: when LSF fragments `-n 4` across hosts, PyTorch's intra-op pool
may attempt to use cores on a host where the python process isn't running. If
that fragmented host's slot becomes unresponsive, PyTorch waits for it
indefinitely. The main process hangs, but the docker container stays alive, so
LSF sees no failure and never marks the job EXIT.

**Fix** (mandatory for CPU training jobs):
1. Add `span[hosts=1]` to the `-R` line: `-R "select[mem>NGB] rusage[mem=NGB] span[hosts=1]"`
2. Export `OMP_NUM_THREADS=N` and `MKL_NUM_THREADS=N` matching `-n N` inside the
   heredoc. `span[hosts=1]` alone gets the slots on one host; the OMP exports make
   PyTorch's thread pool actually use them. **Both are needed** — span without OMP
   reserves cores PyTorch doesn't use; OMP without span attempts threads on cores
   that aren't local.
3. Consider reducing `-n` from 8 to 4 if the workload is sequential — LSTM
   training averages ~1.7 effective cores; reserving 8 is just hostile to other
   users.

**When this applies to extraction jobs**: extraction is parallel ACROSS files but
each FILE still goes through a single python process. The right rule is
per-item compute weight, not "training vs extraction":
- **Light per-item** (small models, simple features, fast pre-processing): skip
  the fix. Slot fragmentation is fine because per-item time is tiny anyway,
  and faster scheduling is preferable.
- **Heavy per-item** (large transformer encoders like WavLM-large or DINOv2-large
  on CPU, anything where one forward pass is non-trivial): apply the fix. The
  per-second forward pass needs intra-process threading; fragmented slots leave
  most cores stranded on remote hosts.

WavLM-large extraction was the canary: v2 of `wavlm_large_extract_bsub.sh`
omitted both `span[hosts=1]` and `OMP_NUM_THREADS` and projected ~10 days for
the run; v3 added both and dropped projected time to a few hours.

**Diagnostic when a job goes silent**: run `bjobs -l <JOBID> | grep -A5 "CPU USAGE"`.
If `CPU PEAK: 0.00`, kill it (`bkill <JOBID>`) — the checkpoint at the last
completed epoch is your final result. Don't wait it out.

**Scripts already fixed** (as of 2026-04-28): `multimodal_from_features_bsub-v7`,
`pre_fnirs_ablation_random_bsub-v9`, `pre_fnirs_perpair_transfer_bsub-v14`,
`pre_fnirs_child_adult_sweep-v8`. New CPU training BSub scripts MUST follow this pattern.

## Job dependency gotcha
`bsub -w "done(JOBID)"` fires on job completion regardless of exit code — a failed
setup job will still trigger downstream training. **Fix**: Use `"ended(JOBID)"` with
explicit exit-code checks at the start of dependent jobs, or use `"exit(JOBID, 0)"`
to only trigger on success.

## GPFS slow `du` after mass deletion
The cluster filesystem is IBM Spectrum Scale (GPFS/rdcw-fs2). Directory hash tables
grow when files are created but **do not shrink when files are deleted**. Running `du`
on a directory that previously held 100K+ files is very slow even after deletion — GPFS
must traverse all the empty hash slots. This is not corruption. Use `mmdf` or
`mmlsquota` for quota/usage reporting instead of `du`.

## NFS caching
`feature_index.csv` may not be visible immediately after extraction completes on a
different node. **Fix**: Use absolute paths and, when chaining jobs, add a brief
verification step that checks the file exists before proceeding.

## Example — standalone BSub script (legacy)

```bash
#!/bin/bash
#BSUB -G compute-perlmansusan
# ...
SCRIPT_VERSION="generative_fnirs_perpair-v3"
echo "=== [$SCRIPT_VERSION] ==="
```

## Example — launcher with heredoc jobs

```bash
SCRIPT_VERSION="pre_fnirs_child_adult_sweep-v5"
echo "=== [$SCRIPT_VERSION] ==="

bsub ... << EOF
echo "=== [$SCRIPT_VERSION] setup job ==="
# ... job body
EOF
```

## BSub env setup
conda init, PYTHONPATH and activate are repeated in about 28 BSub scripts.
