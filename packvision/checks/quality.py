"""Photo-quality gate. A bad photo means we cannot judge the pack: RECAPTURE."""

from __future__ import annotations

from ..models import CheckResult, CheckStatus, Evidence, Reason, finalize
from ..thresholds import Thresholds


def check_quality(ev: Evidence, th: Thresholds) -> CheckResult:
    q = ev.quality
    reasons: list[Reason] = []

    def add(code: str, message: str) -> None:
        reasons.append(
            Reason(check="quality", code=code, severity=CheckStatus.RECAPTURE, message=message)
        )

    if q.blur_score < th.min_blur:
        add("BLURRY", f"Photo is blurry (sharpness {q.blur_score:.0f}, needs {th.min_blur:.0f}). Retake it.")
    if q.brightness < th.min_brightness:
        add("TOO_DARK", f"Photo is too dark (brightness {q.brightness:.0f}, needs {th.min_brightness:.0f}). Add light and retake.")
    if q.brightness > th.max_brightness:
        add("OVEREXPOSED", f"Photo is overexposed (brightness {q.brightness:.0f}, max {th.max_brightness:.0f}). Reduce glare and retake.")
    if not q.framing_ok:
        add("BAD_FRAMING", "The pack is cut off or off-centre. Retake it with the whole pack in view.")
    return finalize("quality", reasons)
