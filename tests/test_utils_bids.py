"""Tests for fmripost_template.utils.bids."""

import json

import pytest

from fmripost_template.utils.bids import (
    write_derivative_description,
)


def _make_fmriprep_derivatives(root):
    """Write a minimal fMRIPrep-like derivatives dataset with empty files."""
    root.mkdir(parents=True)
    (root / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep',
                'BIDSVersion': '1.9.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep'}],
            }
        )
    )
    files = [
        'sub-01/anat/sub-01_dseg.nii.gz',
        'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz',
        'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz',
        'sub-01/func/sub-01_task-rest_desc-confounds_timeseries.tsv',
        'sub-01/func/sub-01_task-rest_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt',
    ]
    for fname in files:
        path = root / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    return root


def _touch(root, files):
    for fname in files:
        path = root / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _spaces():
    from niworkflows.utils.spaces import Reference, SpatialReferences

    return SpatialReferences([Reference('MNI152NLin6Asym', {'res': '2'})])


def test_write_derivative_description_dataset_links(tmp_path):
    """GeneratedBy entries of linked derivatives are carried over."""
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')
    (deriv_dir / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep',
                'BIDSVersion': '1.10.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep', 'Version': '25.0.0'}],
            },
        ),
    )
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    out_dir = tmp_path / 'out'
    out_dir.mkdir()

    write_derivative_description(
        raw_dir,
        out_dir,
        dataset_links={'raw': str(raw_dir), 'fmriprep': str(deriv_dir)},
    )

    desc = json.loads((out_dir / 'dataset_description.json').read_text())
    names = [entry['Name'] for entry in desc['GeneratedBy']]
    assert names == ['fMRIPost-template', 'nipost', 'fMRIPrep']


@pytest.mark.parametrize(
    ('variable', 'value', 'container'),
    [
        (
            'FMRIPOST_TEMPLATE_DOCKER_TAG',
            '1.0.0',
            {'Type': 'docker', 'Tag': 'nipreps/fmripost-template:1.0.0'},
        ),
        (
            'FMRIPOST_TEMPLATE_SINGULARITY_URL',
            'docker://image',
            {'Type': 'singularity', 'URI': 'docker://image'},
        ),
    ],
)
def test_write_derivative_description_container(
    tmp_path,
    monkeypatch,
    variable,
    value,
    container,
):
    """The container is described from the environment, and nipost is listed."""
    (tmp_path / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    monkeypatch.setenv(variable, value)

    write_derivative_description(tmp_path, out_dir)

    desc = json.loads((out_dir / 'dataset_description.json').read_text())
    assert desc['GeneratedBy'][0]['Container'] == container
    assert [entry['Name'] for entry in desc['GeneratedBy']] == ['fMRIPost-template', 'nipost']
