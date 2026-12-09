"""Stream stage output and keep a readable, structured account of a run."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunLog:
    def __init__(self, output, method, arguments, source_commit=None):
        self.output = Path(output)
        self.logs = self.output / "logs"
        self.logs.mkdir(parents=True)
        self.method = method
        self.started = time.monotonic()
        self.report = {"method": method, "arguments": arguments,
                       "source_commit": source_commit, "started_at_utc": utc_now(),
                       "stages": [], "events": []}
        self._combined = (self.logs / "combined.log").open("w", encoding="utf-8")
        self._events = (self.logs / "events.jsonl").open("w", encoding="utf-8")
        self.event("run_started", output=str(self.output))

    def event(self, kind, **details):
        record = {"at_utc": utc_now(), "elapsed_seconds": round(time.monotonic() - self.started, 3),
                  "event": kind, **details}
        self.report["events"].append(record)
        self._events.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._events.flush()
        self._combined.write("[event] " + json.dumps(record, ensure_ascii=False) + "\n")
        self._combined.flush()
        print("[run] " + json.dumps(record, ensure_ascii=False), flush=True)

    def run(self, stage, command, cwd, env=None, on_line=None):
        command_text = f"(cd {shlex.quote(str(cwd))} && {shlex.join(command)})"
        self.event("stage_started", stage=stage, command=command_text)
        stage_file = self.logs / f"{stage}.log"
        start = time.monotonic()
        process_env = dict(env) if env is not None else None
        if process_env is not None:
            process_env["PYTHONUNBUFFERED"] = "1"
        with stage_file.open("w", encoding="utf-8") as stage_stream:
            stage_stream.write(command_text + "\n")
            stage_stream.flush()
            with subprocess.Popen(command, cwd=cwd, env=process_env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
                assert process.stdout is not None
                try:
                    for line in process.stdout:
                        stage_stream.write(line)
                        stage_stream.flush()
                        self._combined.write(f"[{stage}] {line}")
                        self._combined.flush()
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        if on_line is not None:
                            on_line(line)
                    return_code = process.wait()
                except BaseException:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise
        result = {"stage": stage, "command": command_text, "log": str(stage_file),
                  "return_code": return_code,
                  "elapsed_seconds": round(time.monotonic() - start, 3)}
        self.report["stages"].append(result)
        self.event("stage_finished", **result)
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)
        return result

    def set_summary(self, summary):
        self.report["benchmark_summary"] = summary
        self.event("benchmark_summary", final_mean=summary["final_mean"],
                   backward_transfer=summary["backward_transfer"],
                   forgetting=summary["forgetting"])

    def finish(self, status, error=None):
        self.event("run_finished", status=status, error=error)
        self.report["status"] = status
        self.report["error"] = error
        self.report["finished_at_utc"] = utc_now()
        self.report["elapsed_seconds"] = round(time.monotonic() - self.started, 3)
        self._combined.close()
        self._events.close()
        (self.output / "run_report.json").write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        combined = (self.logs / "combined.log").read_text(encoding="utf-8")
        events = (self.logs / "events.jsonl").read_text(encoding="utf-8")
        (self.logs / "all_logs.txt").write_text(
            "# Consolidated run output\n\n" + combined +
            "\n# Structured event records\n\n" + events, encoding="utf-8")
