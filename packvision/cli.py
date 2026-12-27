"""Run the decision engine from the command line.

    python -m packvision.cli --spec examples/specs/demo_carton.yaml \
                             --evidence examples/scenarios.json

The evidence file can hold ONE evidence object or a LIST of them.
Exit code is 1 if any scenario that states an expected_outcome got a different
answer, otherwise 0 (handy for quick regression checks).
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

from .engine import decide
from .models import Evidence
from .spec import SkuSpec
from .thresholds import Thresholds


def load_evidence(path: str | Path) -> list[Evidence]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]
    return [Evidence.model_validate(item) for item in items]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PackVision AI decision engine")
    parser.add_argument("--spec", required=True, help="SKU spec file (.yaml or .json)")
    parser.add_argument("--evidence", required=True, help="evidence file (one object or a list)")
    parser.add_argument("--thresholds", help="thresholds .yaml (default: built-in starting values)")
    parser.add_argument("--today", help="inspection date YYYY-MM-DD (default: today)")
    parser.add_argument("--json", action="store_true", help="print each full decision as JSON")
    args = parser.parse_args(argv)

    spec = SkuSpec.from_file(args.spec)
    thresholds = Thresholds.from_file(args.thresholds) if args.thresholds else Thresholds()
    today = date.fromisoformat(args.today) if args.today else date.today()

    mismatches = 0
    for ev in load_evidence(args.evidence):
        decision = decide(spec, ev, thresholds, today)
        flag = ""
        if ev.expected_outcome is not None and ev.expected_outcome != decision.outcome:
            mismatches += 1
            flag = f"   <-- expected {ev.expected_outcome.value}"
        if args.json:
            print(decision.model_dump_json(indent=2))
        else:
            print(f"{ev.image_id:<34} {decision.outcome.value:<10} {decision.summary}{flag}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
