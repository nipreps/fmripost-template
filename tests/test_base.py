# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2024 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Tests for fmripost_template.workflows."""

import json

import nibabel as nb
import numpy as np
import pytest
from fmripost.utils.planning import RunPlan, SpacePlan
from fmripost.workflows.runs import space_slug
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_template import config
from fmripost_template.utils.docs import mock_config
from fmripost_template.workflows.base import (
    collect_bold_files,
    compute_tsnr,
    init_fmripost_template_wf,
    init_map_outputs,
    init_single_run_wf,
)


def _reset_layout():
    config.execution.bids_database_dir = None
    config.execution._layout = None
    config.execution.init()


def test_init_fmripost_template_wf_derivatives_only():
    """Build the whole workflow from an fMRIPrep derivatives dataset."""
    with mock_config():
        workflow = init_fmripost_template_wf()

        assert workflow.get_node('sub_01_wf') is not None
        assert workflow.get_node('sub_01_wf.ds_report_summary') is not None


def test_single_run_wf_writes_tsnr():
    """The tSNR map of the processing space is written in the output space (func)."""
    with mock_config():
        bold_file = collect_bold_files('01')[0]
        run_wf = init_single_run_wf(bold_file)

        tsnr = run_wf.get_node('tsnr')
        assert tsnr.inputs.skip_vols == 0
        ds_tsnr = run_wf.get_node('ds_tsnr_func')
        assert ds_tsnr.inputs.desc == 'tsnr'
        assert ds_tsnr.inputs.suffix == 'boldmap'
        assert 'tSNR map' not in (run_wf.__desc__ or '')  # Not resampled: nothing to cite


def test_single_run_wf_without_outputs(monkeypatch):
    """With no output spaces, no map is made."""
    from fmripost.utils import planning

    monkeypatch.setattr(planning, 'get_output_spaces', lambda *args, **kwargs: [])
    with mock_config():
        bold_file = collect_bold_files('01')[0]
        run_wf = init_single_run_wf(bold_file)
        assert run_wf.get_node('tsnr') is None


def test_init_map_outputs(monkeypatch):
    """One datasink per output space: a pair on surfaces, CIFTI metadata as a sidecar."""
    from fmripost.workflows import maps

    plans = (
        SpacePlan('func', {}, 'generate', 'func'),
        SpacePlan('MNI152NLin6Asym', {'res': '2'}, 'generate', 'template'),
        SpacePlan('MNI152NLin2009cAsym', {'res': '1'}, 'generate', 'template', internal=True),
        SpacePlan('fsLR', {'den': '32k'}, 'generate', 'surface'),
        SpacePlan('fsLR', {'den': '91k'}, 'generate', 'cifti'),
    )
    run_plan = RunPlan(spaces=plans, processing_key=plans[0].key)
    fields = [space_slug(plan) for plan in run_plan.outputs] + ['fsLR_den_91k_metadata']
    calls = {}

    def _fake_map_wf(**kwargs):
        calls.update(kwargs)
        map_wf = pe.Workflow(name=kwargs['name'])
        map_wf.__desc__ = 'Resampled.\n'
        inputnode = pe.Node(niu.IdentityInterface(fields=['in_file']), name='inputnode')
        outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')
        map_wf.connect([(inputnode, outputnode, [('in_file', fields[0])])])
        return map_wf

    monkeypatch.setattr(maps, 'init_map_to_spaces_wf', _fake_map_wf)

    with mock_config():
        workflow = pe.Workflow(name='run_wf')
        workflow.__desc__ = ''
        source = pe.Node(niu.IdentityInterface(fields=['out_file']), name='source')
        map_wf = init_map_outputs(
            workflow,
            map_node=source,
            map_field='out_file',
            run_plan=run_plan,
            run_inputs=None,
            name_source='sub-01_task-rest_bold.nii.gz',
            desc='tsnr',
            suffix='boldmap',
            data='tSNR map',
        )

    assert calls['order'] == 1
    assert calls['output_dtype'] == 'float32'
    assert calls['name'] == 'map_tsnr_wf'
    assert workflow.__desc__ == 'Resampled.\n'

    sinks = {node.name: node for node in workflow._graph.nodes if node.name.startswith('ds_tsnr_')}
    assert sorted(sinks) == sorted(f'ds_tsnr_{space_slug(plan)}' for plan in run_plan.outputs)

    surface = sinks['ds_tsnr_fsLR_den_32k']
    assert surface.inputs.hemi == ['L', 'R']
    assert surface.inputs.density == '32k'
    assert sinks['ds_tsnr_MNI152NLin6Asym_res_2'].inputs.res == '2'

    cifti = sinks['ds_tsnr_fsLR_den_91k']
    assert cifti.inputs.density == '91k'
    connections = workflow._graph.get_edge_data(map_wf, cifti)['connect']
    assert ('outputnode.fsLR_den_91k', 'in_file') in connections
    assert any(
        isinstance(src, tuple) and src[0] == 'outputnode.fsLR_den_91k_metadata'
        for src, dest in connections
        if dest == 'meta_dict'
    )


def test_compute_tsnr(tmp_path, monkeypatch):
    """The tSNR skips the non-steady-state volumes, and is 0 where the signal is flat."""
    monkeypatch.chdir(tmp_path)
    data = np.zeros((2, 1, 1, 5), dtype='float32')
    data[0, 0, 0] = [1000, 10, 12, 10, 12]  # A non-steady-state volume first
    data[1, 0, 0] = 7
    nb.Nifti1Image(data, np.eye(4)).to_filename(tmp_path / 'bold.nii.gz')

    out_img = nb.load(compute_tsnr(str(tmp_path / 'bold.nii.gz'), skip_vols=1))
    assert out_img.shape == (2, 1, 1)
    assert out_img.get_data_dtype() == np.float32
    np.testing.assert_allclose(out_img.get_fdata()[:, 0, 0], [11.0, 0.0])

    with pytest.raises(ValueError, match='at least 2 volumes'):
        compute_tsnr(str(tmp_path / 'bold.nii.gz'), skip_vols=4)


def test_init_fmripost_template_wf_raw_multi_echo(tmp_path):
    """Build the workflow from a raw multi-echo dataset and its fMRIPrep derivatives.

    Each multi-echo run is processed once, as fMRIPrep's combined series,
    so the run's workflow and outputs are named without the echo entity.
    """
    raw_dir = tmp_path / 'raw'
    func_dir = raw_dir / 'sub-01' / 'func'
    func_dir.mkdir(parents=True)
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    for echo in (1, 2, 3):
        (func_dir / f'sub-01_task-rest_echo-{echo}_bold.nii.gz').touch()
        (func_dir / f'sub-01_task-rest_echo-{echo}_bold.json').write_text(
            json.dumps({'RepetitionTime': 2.0, 'EchoTime': 0.015 * echo}),
        )

    with mock_config():
        config.execution.derivatives = {'fmriprep': config.execution.bids_dir}
        config.execution.bids_dir = raw_dir
        _reset_layout()

        bold_files = collect_bold_files('01')
        assert bold_files == [str(func_dir / 'sub-01_task-rest_echo-1_bold.nii.gz')]

        run_wf = init_single_run_wf(bold_files[0])
        assert 'echo' not in run_wf.name

        workflow = init_fmripost_template_wf()
        assert workflow.get_node('sub_01_wf') is not None


@pytest.mark.parametrize('ignore', [[], ['goodvoxels']])
def test_ignore_goodvoxels(monkeypatch, ignore):
    """--ignore goodvoxels reaches the plan of the maps."""
    from fmripost.utils import planning

    plan_run = planning.plan_run
    ignored = []

    def _plan_run(*args, **kwargs):
        ignored.append(kwargs.get('ignore_goodvoxels', False))
        return plan_run(*args, **kwargs)

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    with mock_config():
        monkeypatch.setattr(config.workflow, 'ignore', ignore)
        init_single_run_wf(collect_bold_files('01')[0])

    # The first plan has no surfaces
    assert ignored == [False, bool(ignore)]


def test_init_single_run_wf_echo_idx():
    """With --echo-idx, the echo is processed on its own, and names its outputs."""
    from fmripost_template import config
    from fmripost_template.utils.docs import mock_config
    from fmripost_template.workflows.base import init_single_run_wf
    from fmripost_template.workflows.runs import collect_bold_files

    with mock_config():
        # What fMRIPrep writes with --echo-idx 2, next to the outputs of the whole run
        func_dir = config.execution.bids_dir / 'sub-01' / 'func'
        for path in list(func_dir.iterdir()):
            copy = path.with_name(path.name.replace('_task-rest_', '_task-rest_echo-2_'))
            copy.write_bytes(path.read_bytes())

        config.execution.bids_database_dir = None
        config.execution._layout = None
        config.execution.init()
        config.execution.echo_idx = 2
        try:
            [bold_file] = collect_bold_files('01')
            assert '_echo-2_' in bold_file
            workflow = init_single_run_wf(bold_file)
            config.execution.echo_idx = 3
            assert collect_bold_files('01') == []
        finally:
            config.execution.echo_idx = None

    assert 'echo_2' in workflow.name
    sinks = [
        workflow.get_node(name)
        for name in workflow.list_node_names()
        if name.split('.')[-1].startswith('ds_')
    ]
    assert sinks
    for sink in sinks:
        assert '_echo-2_' in str(sink.inputs.source_file)
        assert 'echo' not in (sink.inputs.dismiss_entities or ())
