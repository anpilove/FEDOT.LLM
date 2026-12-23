import importlib.util
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location('native_cli', Path(__file__).parents[1]/'tools/run_tabarena_fedot.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def test_native_failure_keeps_marker_and_blocks_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['native_cli', '--fedot-source', str(tmp_path),
                                    '--version', 'stock', '--profile', 'test', '--results', str(tmp_path),
                                    '--wall-seconds', '10'])
    calls = []
    monkeypatch.setattr(cli, 'guarded', lambda *args: calls.append(args) or 1)
    with pytest.raises(SystemExit, match='RUNNING retained'):
        cli.main()
    with pytest.raises(FileExistsError):
        cli.main()
    assert len(calls) == 1


def test_native_watchdog_bounds_entire_invocation():
    assert cli.guarded([sys.executable, '-c', 'import time; time.sleep(20)'], .3) != 0


def test_native_success_removes_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['native_cli', '--fedot-source', str(tmp_path),
                                    '--version', 'stock', '--profile', 'test', '--results', str(tmp_path),
                                    '--wall-seconds', '10'])
    monkeypatch.setattr(cli, 'guarded', lambda *args: 0)
    cli.main()
    assert not (tmp_path/'RUNNING').exists()


def test_comparison_failure_does_not_mark_fit_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['native_cli', '--fedot-source', str(tmp_path), '--version', 'stock',
        '--profile', 'test', '--results', str(tmp_path), '--wall-seconds', '10'])
    monkeypatch.setattr(cli, 'guarded', lambda *args: 3)
    with pytest.raises(SystemExit, match='not unknown fit'):
        cli.main()
    assert not (tmp_path/'RUNNING').exists()


def test_real_run_requires_explicit_wall_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['native_cli', '--fedot-source', str(tmp_path), '--version', 'stock',
        '--profile', 'test', '--results', str(tmp_path)])
    with pytest.raises(SystemExit):
        cli.main()
    assert not (tmp_path/'RUNNING').exists()


@pytest.mark.parametrize('version,profile', [('a_b','c'), ('a','b_c')])
def test_colliding_name_components_rejected(tmp_path, monkeypatch, version, profile):
    monkeypatch.setattr(sys, 'argv', ['native_cli', '--fedot-source', str(tmp_path), '--version', version,
        '--profile', profile, '--results', str(tmp_path), '--wall-seconds', '10'])
    with pytest.raises(SystemExit):
        cli.main()
    assert not (tmp_path/'RUNNING').exists()


@pytest.mark.parametrize('datasets', [[], ['one'], ['one', 'one'], ['one', 'other']])
def test_incomplete_duplicate_or_unexpected_results_are_rejected(datasets):
    from types import SimpleNamespace as S
    jobs = [S(experiment=S(name='method'), task=S(dataset=x, fold=0, repeat=0)) for x in ('one','two')]
    results = [dict(framework='method', task_metadata=dict(name=x, fold=0, repeat=0)) for x in datasets]
    with pytest.raises(RuntimeError, match='exact requested'):
        cli.validate_results(jobs, results)


def test_exact_result_coverage_accepts_different_return_order():
    from types import SimpleNamespace as S
    jobs = [S(experiment=S(name='method'), task=S(dataset=x, fold=0, repeat=0)) for x in ('one','two')]
    results = [dict(framework='method', task_metadata=dict(name=x, fold=0, repeat=0)) for x in ('two','one')]
    cli.validate_results(jobs, results)


@pytest.mark.parametrize('missing', [False, True])
def test_cache_only_uses_native_strict_loading_without_process_or_marker(tmp_path, monkeypatch, missing):
    from types import ModuleType, SimpleNamespace as S
    modules = {}
    for name in ('fedot', 'fedot.api', 'tabarena', 'tabarena.contexts', 'tabarena.legacy',
                 'tabarena.legacy.benchmark', 'tabarena.legacy.benchmark.experiment',
                 'tabarena.utils', 'tabarena.utils.config_utils',
                 'fedotllm.evolve_bench.tabarena_system'):
        modules[name] = ModuleType(name)
        modules[name].__path__ = []
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules['fedot.api'].main = S(__file__=str(tmp_path/'fedot/api/main.py'))
    modules['tabarena.utils.config_utils'].SystemConfigGenerator = lambda **kw: S(**kw)
    modules['tabarena.legacy.benchmark.experiment'].TabArenaV0pt1ExperimentBundle = (
        lambda **kw: S(build_experiments=lambda **budgets: ['experiment']))
    modules['fedotllm.evolve_bench.tabarena_system'].FedotSystem = object
    calls = []
    class Context:
        def __init__(self, **kwargs):
            pass
        def build_jobs(self, *args, **kwargs):
            return [S(experiment=S(name='method'), task=S(dataset='one', fold=0, repeat=0))]
        def build_and_run_jobs(self, *args, **kwargs):
            calls.append(kwargs['cache_mode'])
            assert kwargs['cache_mode'] == 'only_strict'
            if missing:
                raise AssertionError('missing cached results')
            return [dict(framework='method', task_metadata=dict(name='one', fold=0, repeat=0))]
    modules['tabarena.contexts'].TabArenaContext = Context
    monkeypatch.setattr(cli, 'guarded', lambda *args: pytest.fail('cache-only spawned a process'))
    monkeypatch.setattr(sys, 'argv', ['native_cli', '--fedot-source', str(tmp_path),
        '--version', 'stock', '--profile', 'test', '--results', str(tmp_path), '--cache-only'])
    if missing:
        with pytest.raises(AssertionError, match='missing cached results'):
            cli.main()
    else:
        cli.main()
    assert calls == ['only_strict']
    assert not (tmp_path/'RUNNING').exists()
