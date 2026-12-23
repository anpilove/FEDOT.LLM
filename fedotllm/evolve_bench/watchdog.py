"""Guard the worker's own process group against owner loss and deadline expiry."""
import os
import json
import select
import signal
import sys
import time


def main():
    owner_pipe = int(sys.argv[1])
    deadline = float(sys.argv[2])
    command = sys.argv[3:]
    if 'EVOLVE_BENCH_CPU' in os.environ:
        cpu = int(os.environ['EVOLVE_BENCH_CPU'])
        actual = sorted(os.sched_getaffinity(0))
        if actual != [cpu]:
            raise RuntimeError('worker affinity differs from the admitted CPU')
        with open('worker-affinity.json', 'x') as stream:
            json.dump({'requested': cpu, 'actual': actual}, stream)
            stream.flush()
            os.fsync(stream.fileno())
    group = os.getpgrp()
    if group != os.getpid() or not command:
        raise RuntimeError('worker must lead its own process group')
    ready_read, ready_write = os.pipe()
    watcher = os.fork()
    if watcher == 0:
        os.close(ready_read)
        os.close(1)
        os.close(2)
        os.write(ready_write, b'R')
        os.close(ready_write)
        delay = max(0, deadline - time.monotonic())
        ready, _, _ = select.select([owner_pipe], [], [], delay)
        if ready and os.read(owner_pipe, 1) == b'D':
            os._exit(0)
        if os.getpgrp() == group:
            os.killpg(group, signal.SIGKILL)
        os._exit(1)
    os.close(ready_write)
    ready = os.read(ready_read, 1)
    os.close(ready_read)
    os.close(owner_pipe)
    if ready != b'R':
        raise RuntimeError('worker watchdog failed to start')
    os.execv(command[0], command)


if __name__ == '__main__':
    main()
