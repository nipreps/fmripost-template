# fMRIPost-template

[![PyPI - Version](https://img.shields.io/pypi/v/fmripost-template.svg)](https://pypi.org/project/fmripost-template/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fmripost-template.svg)](https://pypi.org/project/fmripost-template/)
[![Documentation](https://readthedocs.org/projects/fmripost-template/badge/?version=latest)](https://fmripost-template.readthedocs.io/en/latest/)
[![Test Status](https://github.com/nipreps/fmripost-template/actions/workflows/test.yml/badge.svg)](https://github.com/nipreps/fmripost-template/actions/workflows/test.yml)
[![Codecov](https://codecov.io/gh/nipreps/fmripost-template/branch/main/graph/badge.svg)](https://app.codecov.io/gh/nipreps/fmripost-template)
[![License](https://img.shields.io/github/license/nipreps/fmripost-template)](https://github.com/nipreps/fmripost-template/blob/main/LICENSE)

fMRIPost-template is the template that fMRIPost workflows, BIDS Apps that postprocess
fMRI data preprocessed with [fMRIPrep](https://fmriprep.org), are built from.

## What it does

fMRIPost-template implements the steps that every fMRIPost workflow shares,
so that a new workflow only has to add its own processing:

- configuration files that define the fMRIPrep derivatives a workflow expects;
- functions that collect and organize the data from those derivatives,
  and plan how each run is processed;
- resampling of the BOLD data, from fMRIPrep's derivatives or from the raw data,
  with the transforms fMRIPrep estimated;
- the general NiPreps infrastructure of a BIDS App, such as the configuration,
  the command-line interface, and the HTML reports.

The code these workflows share is kept identical across them,
with fMRIPost-template as its source.
The fMRIPost workflows built from it are
[fMRIPost-AROMA](https://github.com/nipreps/fmripost-aroma),
[fMRIPost-rapidtide](https://github.com/nipreps/fmripost-rapidtide),
[fMRIPost-tedana](https://github.com/nipreps/fmripost-tedana) and
[fMRIPost-Phase](https://github.com/nipreps/fmripost-phase).

## Inputs

fMRIPost workflows run on fMRIPrep derivatives, in one of two ways:

- **Derivatives only.** Give the fMRIPrep derivatives as the BIDS directory.
  They must include the BOLD series in the space the workflow processes
  (the BOLD reference space for fMRIPost-template).
- **Raw data and derivatives.** Give the raw BIDS dataset as the BIDS directory and the
  fMRIPrep derivatives with `--derivatives fmriprep=<path>`.
  The workflow then generates any series it needs from the raw BOLD data,
  with the transforms fMRIPrep estimated.

Minimal- and resampling-level fMRIPrep derivatives are not supported,
as fMRIPost workflows need confounds that fMRIPrep only writes with `--level full`.

## Installation

```console
pip install fmripost-template
```

The external tools it runs (such as AFNI) must be installed separately.
See the [installation guide](https://fmripost-template.readthedocs.io/en/latest/installation.html)
for details.

## Usage

fMRIPost-template follows the [BIDS Apps](https://bids-apps.neuroimaging.io) command line:

```console
# Derivatives only
fmripost-template /data/derivatives/fmriprep /data/derivatives/fmripost-template participant

# Raw data and derivatives
fmripost-template /data/bids /data/derivatives/fmripost-template participant \
    --derivatives fmriprep=/data/derivatives/fmriprep
```

See the [usage notes](https://fmripost-template.readthedocs.io/en/latest/usage.html)
for every option.

### Creating a new fMRIPost workflow

To create a new fMRIPost workflow from this template:

1. Replace all instances of `fmripost_template` and `fMRIPost-template`
   with the name of your new workflow.
2. Set the space your workflow processes and its default output spaces in
   `utils/processing.py`.
3. Modify the workflows and interfaces to apply your desired processing steps.
4. Add the tools your workflow runs to `pyproject.toml`
   (Python packages to `[project] dependencies`,
   conda packages such as ANTs or FSL to `[tool.pixi.feature.conda.dependencies]`)
   or to the `Dockerfile` (anything downloaded instead),
   then regenerate `pixi.lock` with `pixi lock`.
5. Update the documentation and this README to describe the new workflow.

Please also include something like the following in your boilerplate:

> Data were postprocessed using *fMRIPost-&lt;name&gt;*,
> which is based on *fMRIPost-template* ([cite fMRIPost-template version and DOI here]).

## Documentation

The documentation is at <https://fmripost-template.readthedocs.io>.

## Support

Report bugs and ask for features on the
[issue tracker](https://github.com/nipreps/fmripost-template/issues).
Ask questions about using fMRIPost workflows on [NeuroStars](https://neurostars.org).

## License

Copyright the NiPreps Developers.
fMRIPost-template is distributed under the terms of the
[Apache License 2.0](https://github.com/nipreps/fmripost-template/blob/main/LICENSE);
see also the [NOTICE](https://github.com/nipreps/fmripost-template/blob/main/NOTICE) file.
