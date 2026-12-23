"""Run a named FEDOT system through TabArena's own runner and cache."""
import argparse
from pathlib import Path
import re
import sys


def validate_results(jobs, results):
    expected = {(job.experiment.name, job.task.dataset, job.task.fold, job.task.repeat) for job in jobs}
    actual = [(r['framework'], r['task_metadata']['name'], r['task_metadata']['fold'],
               r['task_metadata']['repeat']) for r in results]
    if not expected or len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError('native results do not cover the exact requested jobs')


def guarded(command, seconds):
    """Use the existing pipe watchdog; owner loss kills only this child session."""
    import os
    import subprocess
    import time
    from fedotllm.evolve_bench import watchdog
    from fedotllm.evolve_bench.runner import terminate_group
    read_fd, write_fd = os.pipe()
    process = None
    try:
        process = subprocess.Popen([sys.executable, watchdog.__file__, str(read_fd),
                                    str(time.monotonic() + seconds), *command],
                                   pass_fds=(read_fd,), start_new_session=True)
        os.close(read_fd)
        read_fd = None
        return process.wait(timeout=seconds + 5)
    finally:
        if process is not None:
            try:
                terminate_group(process)
            finally:
                os.close(write_fd)
                process.wait(timeout=5)
        else:
            os.close(write_fd)
        if read_fd is not None:
            os.close(read_fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fedot-source', type=Path, required=True)
    p.add_argument('--version', required=True)
    p.add_argument('--profile', required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--seconds', type=int, default=3600)
    p.add_argument('--cpus', type=int, default=1)
    p.add_argument('--subset', default='lite')
    p.add_argument('--dataset')
    p.add_argument('--count-only', action='store_true')
    p.add_argument('--compare', action='store_true')
    p.add_argument('--cache-only', action='store_true',
                   help='read native caches only; fail on missing results, never fit')
    p.add_argument('--panel', type=Path, help='optional offline reference CSV, not the full leaderboard')
    p.add_argument('--wall-seconds', type=int,
                   help='deadline for this entire invocation, including data loading')
    p.add_argument('--_inside', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.seconds <= 0 or a.cpus <= 0 or (a.wall_seconds is not None and a.wall_seconds <= 0):
        p.error('time and CPU budgets must be positive')
    if not a.count_only and not a.cache_only and a.wall_seconds is None:
        p.error('--wall-seconds is required for a real invocation (whole-run deadline)')
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', value) for value in (a.version, a.profile)):
        p.error('version and profile use letters, digits, dot and hyphen; no underscore')
    if not a.count_only and not a.cache_only and not a._inside:
        a.results.mkdir(parents=True, exist_ok=True)
        marker = a.results/'RUNNING'
        with marker.open('x') as stream:
            stream.write('Unfinished invocation. Inspect native results before retrying.\n')
        code = guarded([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--_inside'],
                       a.wall_seconds)
        if code == 3:
            marker.unlink()
            raise SystemExit('measurements completed; comparison failed (not unknown fit)')
        if code:
            raise SystemExit(f'native run stopped ({code}); RUNNING retained, do not automatically retry')
        marker.unlink()
        return
    source = a.fedot_source.resolve(strict=True)
    sys.path.insert(0, str(source))
    from fedot.api import main as fedot_main
    if not Path(fedot_main.__file__).resolve().is_relative_to(source):
        raise RuntimeError('FEDOT imported outside the selected source')
    from tabarena.contexts import TabArenaContext
    try:
        from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
    except ImportError:
        from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
    from tabarena.utils.config_utils import SystemConfigGenerator
    from fedotllm.evolve_bench.tabarena_system import FedotSystem
    generator = SystemConfigGenerator(model_cls=FedotSystem,
                                      name=f'FEDOT_{a.version}_{a.profile}_cpu{a.cpus}_{a.seconds}s',
                                      manual_configs=[{}])
    experiments = TabArenaV0pt1ExperimentBundle(models=[(generator, 0)], system_experiments=True).build_experiments(
        time_limit=a.seconds, num_cpus=a.cpus, num_gpus=0)
    context = TabArenaContext(methods=[] if a.panel else 'tabarena')
    filters = {'dataset_names':[a.dataset]} if a.dataset else {}
    jobs = context.build_jobs(experiments, subset=a.subset, **filters)
    if a.count_only:
        print('jobs:', len(jobs)); return
    results = context.build_and_run_jobs(experiments, expname=str(a.results), subset=a.subset,
                                        build_kwargs=filters, debug_mode=True, raise_on_failure=True,
                                        cache_mode='only_strict' if a.cache_only else 'default')
    validate_results(jobs, results)
    if a.compare:
        try:
            extra = {}
            if a.panel:
                import pandas as pd
                panel = pd.read_csv(a.panel, keep_default_na=False, na_values=[''], float_precision='round_trip')
                print(f'Control panel ({panel.method.nunique()} reference methods), not the full leaderboard.')
                extra = dict(ta_results=panel, new_results=context.load_results(download_results=False))
            leaderboard = context.compare(output_dir=None, subset=a.subset,
                                          only_valid_tasks=True, datasets=[a.dataset] if a.dataset else None,
                                          fillna=None, plot=False, **extra)
            directory = a.results/'comparison'
            directory.mkdir(exist_ok=True)
            leaderboard.to_csv(directory/'leaderboard.csv', index=False)
            print(f'Comparison saved ({len(leaderboard)} methods). A single task does not establish a rating.')
        except Exception as error:
            print(f'Measurements completed; comparison failed: {error}', file=sys.stderr)
            raise SystemExit(3) from error


if __name__ == '__main__':
    main()
