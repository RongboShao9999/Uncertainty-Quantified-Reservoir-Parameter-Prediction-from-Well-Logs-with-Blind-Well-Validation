# GitHub release boundary and submission checklist

This directory is the **candidate public repository root**. It is presently
inside a separate, dirty development repository. The checklist defines a
curated release; it does not authorise publication of any source data or
historical experiment artifacts. No GitHub commit or push is implied by the
presence of this document.

## Intended public tree

| Path | Intended role | Publication decision |
|---|---|---|
| `src/bnn_inversion/` | Reusable model, preprocessing, uncertainty, and reviewer-runner code | Include after source/privacy audit |
| `configs/reviewer_revision.json` | Frozen reviewer-run specification | Include; do not silently edit |
| Other `configs/*.yaml` | Legacy and exploratory experiments | Include with relative `dataset/` or `private_dataset/` placeholders; label as legacy |
| `tools/run_reviewer_experiments.py` | Reviewer-pipeline command-line entry point | Include |
| Other `tools/*.py` | Plotting and manuscript utilities | Review individually for private paths and data dependencies |
| `tests/`, `pyproject.toml`, `README.md`, `REVIEWER_EXPERIMENTS.md`, `docs/` | Verification and methodology | Include the reviewed files |
| `dataset/`, `private_dataset/` | Local source tables | **Excluded; no data are part of this code-only release** |
| `figures/`, `figure/` | Rendered plots, including field-well plots | **Excluded; no images are part of this code-only release** |
| `outputs/`, checkpoints, model weights, per-depth predictions | Local experimental evidence | Never include in the public repository by default |
| `tools/run_field_blind.py` and `field_blind_*.py` | Paused, local-only blind workflow | Excluded from this candidate release |

The `.gitignore` protects a newly initialised repository rooted in this
directory. It does **not** remove a file already tracked by an existing Git
repository. In particular, the enclosing development repository has many
unrelated modifications; do not run `git add .` from that parent.

## Blocking checks before a public push

1. **Rights and licensing.** No data or images are included. Select a software
   license and citation metadata with the rights holder before describing this
   as an open-source release. There is currently no `LICENSE` or `CITATION.cff`;
   do not invent either. Without a license, a public repository remains
   source-available under default copyright restrictions.
2. **Private path and metadata audit.** Published defaults use relative
   placeholders and require explicit paths for private field inputs. Before a
   push, re-screen examples, error messages, image labels, and the *new public
   Git history* for well identifiers, coordinates, client names, source-index
   mappings, depths, and field outputs. Do not carry over the parent repository's
   history without a separate history audit.
3. **Provenance.** Record the exact Git commit, configuration SHA-256, Python
   package versions, CUDA/driver information, and source-file hashes for a
   published result. The archived formal artifacts came from a frozen source
   snapshot; a later public checkout is not automatically identical to it.
4. **Scope of claims.** Do not describe the paused external blind test as
   accepted. Do not call within-dataset tests cross-domain transfer. Disclose
   that the field labels' upstream interpretation equations and correction
   history are not documented in the available source files.
5. **Clean-room packaging.** Create the GitHub repository from an audited copy
   of this candidate tree, not from the enclosing development repository's
   entire worktree. Review the exact staged file list and archive contents
   before committing or uploading.

## Local preflight commands (read-only)

Run from this directory. These commands only inspect files and do not stage,
commit, or upload anything.

```powershell
git status --short --ignored
git check-ignore -v --no-index dataset/train.csv figures/sample_plot.pdf outputs/formal_field/locked_run.json
rg -n 'D:/|D:\\|C:/|C:\\' configs src tools tests
rg --files src configs tests tools docs
```

An empty path scan is not a privacy certification. After placing an
audited copy in its own repository, inspect `git diff --cached --name-only`
and `git diff --cached --check` before any commit. A protected private data
source can be documented with a schema and access conditions without being
redistributed.
