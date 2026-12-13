"""Check continuation of real checkpoint state without mutating archived runs."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('continue_h120', ROOT / 'scripts/continue_h120.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture(autouse=True)
def require_archived_checkpoints():
    missing = [str(folder / 'best.pt') for folder in runner.SOURCE_DIRS.values()
               if not (folder / 'best.pt').is_file()]
    if missing:
        pytest.skip('Archived continuation checkpoints are external assets: ' + ', '.join(missing))


@pytest.mark.parametrize('job', runner.JOBS)
def test_trained_state_restored_with_new_schedule(tmp_path, job):
    torch.set_num_threads(2)
    cfg = runner.configuration(job, tmp_path, 20, 'best', new_teacher=False)
    model, objective, optimizer, scheduler, teacher = runner.components(cfg, torch.device('cpu'))
    saved = runner.load(cfg['continuation']['checkpoint'])
    assert cfg['continuation']['source_epoch'] == {'teacher_sup': 24, 'student_sup': 8, 'student_kd': 9}[job]
    assert cfg['sampling'] == ('block' if job == 'teacher_sup' else 'sample')
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, saved['model_state_dict'][key], atol=0, rtol=0)
    assert len(optimizer.state) == len(saved['optimizer_state_dict']['state']) > 0
    actual_optimizer = optimizer.state_dict()
    for key, old_state in saved['optimizer_state_dict']['state'].items():
        for name, value in old_state.items():
            torch.testing.assert_close(actual_optimizer['state'][key][name], value, atol=0, rtol=0)
    assert [g['lr'] for g in optimizer.param_groups] == pytest.approx([2e-5, 1e-6])
    assert scheduler.last_epoch == 0
    model.train()
    runner.check_frozen(cfg, model, teacher)


def test_new_teacher_decoder_replaces_parent_and_is_frozen(tmp_path):
    torch.set_num_threads(2)
    cfg = runner.configuration('student_kd', tmp_path, 20, 'best', new_teacher=False)
    model, objective, optimizer, _, teacher = runner.components(cfg, torch.device('cpu'))
    inherited = model.predictor[-1].bias.detach().clone()
    with torch.no_grad(): teacher.predictor[-1].bias.add_(2.)
    runner.restore_parent(cfg, model, objective, optimizer, teacher)
    torch.testing.assert_close(model.predictor[-1].bias, inherited + 2.)
    model.train()
    runner.check_frozen(cfg, model, teacher)
    assert not any(id(p) in {id(q) for g in optimizer.param_groups for q in g['params']}
                   for p in model.predictor.parameters())
