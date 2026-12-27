"""The shipped demo scenarios must give the outcome they promise."""

from pathlib import Path

import pytest

from packvision import decide
from packvision.cli import load_evidence, main
from packvision.spec import SkuSpec
from packvision.thresholds import Thresholds

from helpers import TODAY

ROOT = Path(__file__).resolve().parent.parent
SPEC_FILE = ROOT / "examples" / "specs" / "demo_carton.yaml"
SCENARIOS = ROOT / "examples" / "scenarios.json"

SPEC = SkuSpec.from_file(SPEC_FILE)
EVIDENCE = load_evidence(SCENARIOS)


def test_there_is_one_scenario_for_each_outcome():
    assert {e.expected_outcome.value for e in EVIDENCE} == {"PASS", "FAIL", "REVIEW", "RECAPTURE"}


@pytest.mark.parametrize("ev", EVIDENCE, ids=[e.image_id for e in EVIDENCE])
def test_scenario_outcome(ev):
    assert decide(SPEC, ev, today=TODAY).outcome == ev.expected_outcome


def test_cli_runs_all_scenarios_and_exits_zero(capsys):
    code = main(["--spec", str(SPEC_FILE), "--evidence", str(SCENARIOS), "--today", TODAY.isoformat()])
    out = capsys.readouterr().out
    assert code == 0
    assert out.count("\n") == len(EVIDENCE)
    assert "RECAPTURE" in out and "<-- expected" not in out


def test_cli_exits_nonzero_when_a_scenario_disagrees(capsys):
    # same evidence, but judged on a date after the "clean" pack's expiry
    code = main(["--spec", str(SPEC_FILE), "--evidence", str(SCENARIOS), "--today", "2028-06-01"])
    assert code == 1
    assert "<-- expected PASS" in capsys.readouterr().out


def test_example_thresholds_file_loads():
    th = Thresholds.from_file(ROOT / "examples" / "thresholds.yaml")
    assert th.damage_for("box_damage").review_min == 0.15
    assert th.version == "own-photos-v1-2026-12"
