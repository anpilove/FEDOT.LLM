"""Bounded process execution and cleanup primitives."""
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import time

_active_process = None
_stop_requested = False


def terminate_group(process, wait_seconds=2):
    """Kill our group, accepting EPERM only after verified disappearance."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
        return
    except ProcessLookupError:
        return
    except PermissionError as exc:
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                if process.poll() is not None:
                    return
            except PermissionError:
                pass
            time.sleep(.05)
        raise RuntimeError('worker group cleanup could not be verified') from exc


def request_stop():
    global _stop_requested
    _stop_requested = True
    if _active_process is not None:
        terminate_group(_active_process)


def write_once(path, value):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temporary)


def result_output_limit(case):
    """Bound the structured prediction response separately from diagnostic logs."""
    rows = len(case['row_ids'])
    columns = len(case['classes']) if case['task'] == 'multiclass' else 1
    estimate = 1_000_000 + rows * (64 + 32 * columns)
    if estimate > 128_000_000:
        raise ValueError('structured result exceeds supported size')
    return estimate


def run_process(command, *, cwd, env, timeout, stdout_limit=1_000_000, stderr_limit=1_000_000):
    global _active_process
    read_end, write_end = os.pipe()
    watchdog = str(Path(__file__).with_name('watchdog.py').absolute())
    deadline = time.monotonic() + timeout
    try:
        process = subprocess.Popen([sys.executable, watchdog, str(read_end), str(deadline), *command],
                                   cwd=cwd, env=env, stdin=subprocess.DEVNULL, pass_fds=(read_end,),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    except BaseException:
        os.close(write_end)
        raise
    finally:
        os.close(read_end)
    _active_process = process
    selector = None
    buffers = {'stdout': bytearray(), 'stderr': bytearray()}
    status = 'ok'
    overflow_stream = None
    try:
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ, 'stdout')
        selector.register(process.stderr, selectors.EVENT_READ, 'stderr')
        if _stop_requested:
            request_stop()
        while selector.get_map():
            if time.monotonic() >= deadline:
                status = 'timeout'
                break
            for key, _ in selector.select(.1):
                chunk = os.read(key.fileobj.fileno(), 8192)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                buffers[key.data].extend(chunk)
                limit = stdout_limit if key.data == 'stdout' else stderr_limit
                if len(buffers[key.data]) > limit:
                    status = 'output_limit'
                    overflow_stream = key.data
                    break
            if status != 'ok':
                break
        if status == 'ok':
            try:
                process.wait(timeout=max(.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                status = 'timeout'
            if _stop_requested:
                status = 'stopped'
            elif process.returncode == -signal.SIGKILL and time.monotonic() >= deadline:
                status = 'timeout'
    finally:
        cleanup_error = None
        try:
            terminate_group(process)
        except Exception as exc:
            cleanup_error = exc
        finally:
            os.close(write_end)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired as exc:
                cleanup_error = cleanup_error or exc
            finally:
                if selector is not None:
                    selector.close()
                _active_process = None
        if cleanup_error is not None:
            raise RuntimeError('worker group cleanup could not be verified') from cleanup_error
    from types import SimpleNamespace
    return SimpleNamespace(status=status, returncode=process.returncode, overflow_stream=overflow_stream,
                           stdout=buffers['stdout'].decode(errors='replace'),
                           stderr=buffers['stderr'].decode(errors='replace'))
