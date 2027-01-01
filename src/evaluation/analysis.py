"""Metrics for the Phase 9 experiments, computed from training reports and logs."""

import re
from datetime import datetime, timedelta


def speedup(t1: float, tn: float) -> float:
    return t1 / tn


def efficiency(speedup_value: float, workers: int) -> float:
    """Parallel efficiency in percent: 100 means perfect linear scaling."""
    return speedup_value / workers * 100


def time_to_target(evaluations: list[dict], target: float, key: str = "train_seconds"):
    """`key` of the first evaluation reaching `target` accuracy, or None if never reached."""
    for record in evaluations:
        if record["val_accuracy"] >= target:
            return record[key]
    return None


LINE = re.compile(r"^(\d\d:\d\d:\d\d) \[([^\]]+)\] (.*)$")
CRASH = re.compile(r"Simulated failure: rank (\d+) crashing at global step (\d+)")
FAILED = re.compile(r"Attempt (\d+) failed")
STARTING = re.compile(r"Attempt (\d+): starting")
RESUMED = re.compile(r"Resumed from (\S+) \(epoch \d+, step \d+/\d+, global step (\d+)\)")
STEP = re.compile(r"^epoch (\d+) step (\d+)/(\d+) ")


def timed_lines(lines: list[str]) -> list[tuple[datetime, str, str]]:
    """(time, source, message) for every timestamped log line, across midnight if needed."""
    out, day, last = [], datetime(2000, 1, 1), None
    for line in lines:
        match = LINE.match(line.strip())
        if not match:
            continue
        stamp = datetime.combine(day.date(), datetime.strptime(match[1], "%H:%M:%S").time())
        if last and stamp < last - timedelta(hours=1):
            day += timedelta(days=1)
            stamp += timedelta(days=1)
        last = stamp
        out.append((stamp, match[2], match[3]))
    return out


def recovery_timeline(lines: list[str]) -> dict:
    """Phases of a recovery from an injected worker crash, in seconds (1 s log resolution).

    detection: crash until the launcher reports the failed attempt
    restart:   failed attempt until training resumed from the checkpoint (spawn, rendezvous,
               model build, checkpoint load)
    recompute: resumed until the run is back at the step where it crashed (lost work)
    """
    events = timed_lines(lines)
    crash = failed = restart = resumed = regained = None
    crash_step = resume_step = None
    for stamp, source, message in events:
        if crash is None and (m := CRASH.search(message)):
            crash, crash_step = stamp, int(m[2])
        elif crash and failed is None and FAILED.search(message):
            failed = stamp
        elif failed and restart is None and STARTING.search(message):
            restart = stamp
        elif restart and resumed is None and source == "rank 0" and (m := RESUMED.search(message)):
            resumed, resume_step, checkpoint = stamp, int(m[2]), m[1]
        elif resumed and regained is None and source == "rank 0" and (m := STEP.match(message)):
            epoch, step, per_epoch = (int(g) for g in m.groups())
            if (epoch - 1) * per_epoch + step >= crash_step:
                regained = stamp
    if None in (crash, failed, resumed, regained):
        raise ValueError("log does not contain a complete crash and recovery")
    return {
        "crash_step": crash_step,
        "resume_step": resume_step,
        "resume_checkpoint": checkpoint,
        "lost_steps": crash_step - resume_step,
        "detection_s": (failed - crash).total_seconds(),
        "restart_s": (resumed - failed).total_seconds(),
        "recompute_s": (regained - resumed).total_seconds(),
        "recovery_s": (regained - crash).total_seconds(),
    }
