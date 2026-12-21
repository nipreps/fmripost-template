"""Tests for fmripost_template.interfaces.bids."""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from fmripost.utils.planning import SpacePlan

from fmripost_template.interfaces.bids import DerivativesDataSink

SOURCE = 'sub-01/func/sub-01_task-rest_run-1_part-mag_bold.nii.gz'
RUN = 'sub-01/func/sub-01_task-rest_run-1'


def _nifti(path):
    nb.Nifti1Image(np.zeros((2, 2, 2), dtype='float32'), np.eye(4)).to_filename(path)
    return str(path)


def _gifti(path):
    darray = nb.gifti.GiftiDataArray(np.zeros(4, dtype='float32'))
    nb.save(nb.GiftiImage(darrays=[darray]), path)
    return str(path)


def _cifti(path):
    brain_models = nb.cifti2.BrainModelAxis.from_mask(np.ones(4, dtype=bool), 'CORTEX_LEFT')
    header = nb.cifti2.Cifti2Header.from_axes((nb.cifti2.ScalarAxis(['map000']), brain_models))
    nb.save(nb.Cifti2Image(np.zeros((1, 4), dtype='float32'), header), path)
    return str(path)


def _sink(tmp_path, in_file, plan, **inputs):
    datasink = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file=str(tmp_path / SOURCE),
        in_file=in_file,
        dismiss_entities=('echo', 'part'),
        desc='tsnr',
        suffix='boldmap',
        **plan.entities,
        **inputs,
    )
    out_file = datasink.run().outputs.out_file
    if isinstance(out_file, str):
        out_file = [out_file]

    return [str(Path(path).relative_to(tmp_path / 'out')) for path in out_file]


@pytest.mark.parametrize(
    ('plan', 'space'),
    [
        (SpacePlan('func', {}, 'generate', 'func'), ''),
        (
            SpacePlan('MNI152NLin6Asym', {'res': '2'}, 'generate', 'template'),
            '_space-MNI152NLin6Asym_res-2',
        ),
        (
            SpacePlan('MNIPediatricAsym', {'cohort': '1', 'res': '2'}, 'generate', 'template'),
            '_space-MNIPediatricAsym_cohort-1_res-2',
        ),
    ],
)
def test_volume_map_names(tmp_path, plan, space):
    """Maps in volumes are named with their space, cohort and resolution."""
    out_files = _sink(tmp_path, _nifti(tmp_path / 'tsnr.nii.gz'), plan)
    assert out_files == [f'{RUN}{space}_desc-tsnr_boldmap.nii.gz']


def test_surface_map_names(tmp_path):
    """A pair of maps on surfaces is written per hemisphere, as shape GIFTI files."""
    plan = SpacePlan('fsLR', {'den': '32k'}, 'generate', 'surface')
    in_files = [_gifti(tmp_path / f'map_hemi-{hemi}.shape.gii') for hemi in 'LR']
    out_files = _sink(tmp_path, in_files, plan, hemi=['L', 'R'])
    assert out_files == [
        f'{RUN}_hemi-{hemi}_space-fsLR_den-32k_desc-tsnr_boldmap.shape.gii' for hemi in 'LR'
    ]


def test_cifti_map_names(tmp_path):
    """A CIFTI map is named by its grayordinate density.

    Its metadata is in a ``.json`` sidecar, as fMRIPrep writes its CIFTI metadata.
    """
    plan = SpacePlan('fsLR', {'den': '91k'}, 'generate', 'cifti')
    out_files = _sink(
        tmp_path,
        _cifti(tmp_path / 'map.dscalar.nii'),
        plan,
        meta_dict={'Density': '91k'},
    )
    stem = f'{RUN}_space-fsLR_den-91k_desc-tsnr_boldmap'
    assert out_files == [f'{stem}.dscalar.nii']
    sidecar = tmp_path / 'out' / f'{stem}.json'
    assert json.loads(sidecar.read_text())['Density'] == '91k'


@pytest.mark.parametrize(
    ('suffix', 'extension'),
    [('boldmap', 'nii.gz'), ('timeseries', 'tsv')],
)
def test_output_names_keep_run_entities(suffix, extension):
    """Runs that differ in one entity have different output names."""
    from bids.layout.writing import build_path

    entities = {
        'subject': '01',
        'task': 'rest',
        'acquisition': 'a',
        'ceagent': 'b',
        'reconstruction': 'c',
        'direction': 'AP',
        'run': 1,
        'part': 'mag',
        'chunk': 2,
        'suffix': suffix,
        'extension': extension,
    }
    assert build_path(entities, DerivativesDataSink._file_patterns) == (
        'sub-01/func/sub-01_task-rest_acq-a_ce-b_rec-c_dir-AP_run-1_part-mag_chunk-2'
        f'_{suffix}.{extension}'
    )
