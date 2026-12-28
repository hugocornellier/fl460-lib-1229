#!/usr/bin/env python3
"""Runs a command and stops it, with everything it started, after a time limit.

    python3 ../.github/scripts/run_with_limit.py 720 dart run some_package:some_command

A download or a build that hangs gets no exit code, so a loop around it never
tries again: one try then uses up the whole step. This gives every try its own
limit. macOS has no `timeout` command, and on Windows killing `dart` or
`flutter` (batch files) leaves what they started running.

Exits with the command's own exit code, or 124 (as `timeout` does) when the
limit was reached.
"""
import os
import shutil
import signal
import subprocess
import sys

GRACE = 15  # seconds between asking the processes to end and killing them


def stop(process):
    if os.name == 'nt':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(process.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        process.wait()
        return
    # The command leads a process group of its own (start_new_session below).
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(GRACE)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)  # what ignored the request
    except (ProcessLookupError, PermissionError):
        pass  # nothing is left (macOS says "not permitted" then)
    process.wait()


def main(args):
    limit, command = int(args[0]), args[1:]
    # On Windows this finds `flutter.bat`, too. It answers dart.EXE there, and
    # `dart run` then looks for a dart.EXE.exe, so the ending is made lower case.
    path, ending = os.path.splitext(shutil.which(command[0]) or command[0])
    command[0] = path + ending.lower() if os.name == 'nt' else path + ending
    process = subprocess.Popen(command, start_new_session=os.name != 'nt')
    try:
        return process.wait(limit)
    except subprocess.TimeoutExpired:
        print('::warning::stopped after %d s: %s' % (limit, ' '.join(args[1:])), flush=True)
        stop(process)
        return 124


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
