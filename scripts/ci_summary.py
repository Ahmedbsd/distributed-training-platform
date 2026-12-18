"""Markdown summaries for the GitHub Actions job page (written to $GITHUB_STEP_SUMMARY).

python scripts/ci_summary.py tests test-results/junit.xml
python scripts/ci_summary.py smoke ci-artifacts/smoke_report.json
python scripts/ci_summary.py docker docker-build.json
"""

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def tests(path: Path) -> str:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    total = {
        k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")
    }
    seconds = sum(float(s.get("time", 0)) for s in suites)
    passed = total["tests"] - total["failures"] - total["errors"] - total["skipped"]
    lines = [
        "## Unit tests",
        "",
        "| Passed | Failed | Errors | Skipped | Time (s) |",
        "|-------:|-------:|-------:|--------:|---------:|",
        f"| {passed} | {total['failures']} | {total['errors']} "
        f"| {total['skipped']} | {seconds:.1f} |",
    ]
    skipped = [
        (case.get("classname", "") + "::" + case.get("name", ""), skip.get("message", ""))
        for case in root.iter("testcase")
        for skip in case.findall("skipped")
    ]
    if skipped:
        lines += ["", "Skipped (need services that CI does not run):", ""]
        lines += [f"- `{name}`: {reason}" for name, reason in skipped]
    return "\n".join(lines)


def smoke(path: Path) -> str:
    report = json.loads(path.read_text(encoding="utf-8"))
    lines = ["## CPU smoke test", "", f"Result: **{'passed' if report['passed'] else 'FAILED'}**"]
    if "failure" in report:
        lines.append(f"\nFailure: `{report['failure']}`")
    if "train" in report:
        t = report["train"]
        lines += [
            "",
            f"- Training: {t['world_size']} DDP workers, "
            f"{t['global_step']} steps in {t['seconds']} s",
            "- Checkpoints: "
            + ", ".join(
                f"`{c['file']}` ({c['mib']} MiB, step {c['global_step']})" for c in t["checkpoints"]
            )
            + f"; `best_model.pt` {t['best_model_mib']} MiB",
        ]
    if "resume" in report:
        r = report["resume"]
        lines.append(
            f"- Resume: from `{r['resumed_from']['checkpoint']}` to step {r['global_step']} "
            f"({r['epochs']} epochs) in {r['seconds']} s"
        )
    if "serve" in report:
        s = report["serve"]
        lines.append(
            f"- Inference API: /health `{s['health']['status']}`, "
            f"{len(s['predictions'])} uploads answered, error codes {s['error_responses']}"
        )
    return "\n".join(lines)


def docker(path: Path) -> str:
    images = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "## Docker images",
        "",
        "| Image | Size | Check |",
        "|-------|-----:|-------|",
    ]
    lines += [f"| `{i['image']}` | {i['size']} | {i['check']} |" for i in images]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    kind, path = argv
    text = {"tests": tests, "smoke": smoke, "docker": docker}[kind](Path(path))
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
