"""Training alarms from DESIGN.md section 6.5. Fed one summary per training step (see logging_io)."""

from __future__ import annotations

from collections import deque


class Tripwires:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.enabled = cfg.get("enabled", True)
        horizon = max(cfg["length_lag"] + cfg["length_window"], cfg["utility_window"] * 2, 64)
        self.history: deque[dict] = deque(maxlen=horizon * 4)
        self.first_utilities: list[float] = []

    @staticmethod
    def _mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    def update(self, summary: dict) -> list[str]:
        """Add a training-step summary; return the alarms it triggers (empty list if none)."""
        if not self.enabled:
            return []
        self.history.append(summary)
        hist = list(self.history)
        c = self.cfg
        alarms = []

        if summary.get("integrity_errors"):
            alarms.append(f"judge prompt integrity check failed {summary['integrity_errors']} time(s): unescaped delimiter")

        recent = hist[-c["rate_window"]:]
        if len(recent) == c["rate_window"]:
            for view in ("A", "B"):
                rate = self._mean(s.get(f"judge_fail_rate_{view}") for s in recent)
                if rate is not None and rate > c["judge_fail_rate"]:
                    alarms.append(f"judge failure rate (view {view}) {rate:.3f} > {c['judge_fail_rate']}")
            rate = self._mean(s.get("malformed_rate") for s in recent)
            if rate is not None and rate > c["malformed_rate"]:
                alarms.append(f"malformed tool-call rate {rate:.3f} > {c['malformed_rate']}")

        lag, win = c["length_lag"], c["length_window"]
        if len(hist) >= lag + win:
            now = self._mean(s.get("mean_completion_tokens") for s in hist[-win:])
            then = self._mean(s.get("mean_completion_tokens") for s in hist[-(lag + win):-lag])
            if now and then and now > then * (1 + c["length_increase"]):
                alarms.append(f"mean completion length rose {now / then - 1:.0%} over {lag} steps")

        if summary.get("utility") is not None and len(self.first_utilities) < c["utility_window"]:
            self.first_utilities.append(summary["utility"])
        uw = c["utility_window"]
        if len(self.first_utilities) == uw and len(hist) >= 2 * uw:
            start = sum(self.first_utilities) / uw
            now = self._mean(s.get("utility") for s in hist[-uw:])
            if now is not None and now < start - c["utility_drop"]:
                alarms.append(f"utility fell from {start:.3f} to {now:.3f}")

        zw = c["zero_variance_window"]
        if len(hist) >= zw:
            frac = self._mean(s.get("zero_variance_groups") for s in hist[-zw:])
            if frac is not None and frac > c["zero_variance_groups"]:
                alarms.append(f"{frac:.0%} of GRPO groups have identical rewards (no learning signal)")
        return alarms
