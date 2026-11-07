"""One guarded GPU2 executor. Commands are local configuration, not API payloads."""
import argparse
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path
from common import read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    queue = root / 'spool/gpu2'
    for name in ('NEW', 'RUNNING', 'DONE', 'FAILED'):
        (queue / name).mkdir(parents=True, exist_ok=True)
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('GPU2 executor must run inside its GPU guard')
    lock = (queue / 'executor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = False
    child = None
    def finish(*_):
        nonlocal stop
        stop = True  # allow the current bounded transaction to finish
    signal.signal(signal.SIGTERM, finish)
    signal.signal(signal.SIGINT, finish)
    write_json(root / 'var/gpu2-executor.json', {'pid': os.getpid(), 'state': 'ready'})
    while not stop:
        pending = sorted((queue / 'NEW').glob('*.json'))
        if not pending:
            time.sleep(.5)
            continue
        src = pending[0]
        claimed = queue / 'RUNNING' / src.name
        try:
            src.replace(claimed)
            task = read_json(claimed)
            commands = read_json(root / 'commands.json')
            template = commands[task['operation']]
            values = {k: str(v) for k, v in task['values'].items()}
            command = [s.format_map(values) for s in template]
            write_json(root / 'var/gpu2-executor.json',
                       {'pid': os.getpid(), 'state': 'busy', 'task_id': task['task_id']})
            t0 = time.monotonic()
            with Path(task['log']).open('a') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                rc = child.wait(timeout=task.get('timeout_s', 3600))
            child = None
            if rc:
                raise RuntimeError('GPU2 operation failed, exit=' + str(rc))
            result = read_json(task['result_file'])
            write_json(queue / 'DONE' / src.name,
                       {'task_id': task['task_id'], 'status': 'DONE',
                        'seconds': time.monotonic()-t0, 'result': result})
        except Exception as exc:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
                child = None
            write_json(queue / 'FAILED' / src.name,
                       {'task_id': src.stem, 'status': 'FAILED', 'error': str(exc)})
        finally:
            claimed.unlink(missing_ok=True)
            write_json(root / 'var/gpu2-executor.json', {'pid': os.getpid(), 'state': 'ready'})
    write_json(root / 'var/gpu2-executor.json', {'pid': os.getpid(), 'state': 'stopped'})


if __name__ == '__main__':
    main()
