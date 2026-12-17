"""What fMRIPost-template processes.

The code shared by the fMRIPost pipelines is in the :mod:`fmripost` package, which
takes what differs between pipelines as arguments. Those values are set here, and
passed to it by :mod:`fmripost_template.workflows.runs` and
:mod:`fmripost_template.workflows.base`.
"""

#: The output reference the pipeline's processing runs in, as a ``(space, spec)`` pair.
#: ``('func', {})`` is the run's BOLD reference (fMRIPrep's ``func`` output space).
PROCESSING_SPACE = ('func', {})

#: Output references written when ``--output-spaces`` is not given.
#: An empty ``--output-spaces`` writes none.
DEFAULT_OUTPUT_SPACES: tuple[tuple[str, dict], ...] = (PROCESSING_SPACE,)

#: Other output references that are always collected and planned, whether or not
#: they are requested with ``--output-spaces`` (e.g., a template that confounds are
#: computed in). They are planned as internal unless requested.
REQUIRED_REFERENCES: tuple[tuple[str, dict], ...] = ()
