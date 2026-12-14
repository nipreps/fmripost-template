.. include:: links.rst

############
Installation
############

*fMRIPost-template* should be installed using container technologies.

.. code-block:: bash
  docker pull nipreps/fmripost-template:main


************************************************
Containerized execution (Docker and Singularity)
************************************************

*fMRIPost-template* is a *NiPreps* application, and therefore follows some overarching principles
of containerized execution drawn from the BIDS-Apps protocols.
For detailed information of containerized execution of *NiPreps*, please visit the corresponding
`Docker <https://www.nipreps.org/apps/docker/>`__
or `Singularity <https://www.nipreps.org/apps/singularity/>`__ subsections.


External Dependencies
=====================

*fMRIPost-template* is written using Python 3.13 (or above), and is based on
nipype_.

*fMRIPost-template* requires some other software tools that are
not handled by the Python's packaging system (PyPI):

- AFNI_ (``3dTshift``, for slice-timing correction of the raw BOLD series)
- `bids-validator-deno <https://github.com/bids-standard/bids-validator>`_ (version 3.1.1)
- `svgo <https://github.com/svg/svgo>`_ (version 3), pandoc, and graphviz, for the reports

The development environments in ``pyproject.toml`` (managed with `pixi <https://pixi.sh>`__
and locked in ``pixi.lock``) install everything except AFNI,
which the Docker image downloads.


***********************************************
Not running on a local machine? - Data transfer
***********************************************

If you intend to run *fMRIPost-template* on a remote system, you will need to
make your data available within that system first.

For instance, here at the Poldrack Lab we use Stanford's
:abbr:`HPC (high-performance computing)` system, called Sherlock.
Sherlock enables `the following data transfer options
<https://www.sherlock.stanford.edu/docs/user-guide/storage/data-transfer/>`_.

Alternatively, more comprehensive solutions such as `Datalad
<https://www.datalad.org/>`_ will handle data transfers with the appropriate
settings and commands.
Datalad also performs version control over your data.
