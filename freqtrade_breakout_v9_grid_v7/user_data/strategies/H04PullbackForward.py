"""Publish an hourly audit record for the two prospective paper accounts."""

from datetime import UTC, datetime
import logging

from H04PullbackLong import H04PullbackNormalFloor
from pullback_solo_runtime import PullbackSoloRuntime


class ForwardHourAudit:
    def analyze(self, pairs):
        previous = self.four_ready_at
        super().analyze(pairs)
        hour = self.four_ready_at
        if hour is None or hour == previous:
            return
        scores = self.box_candidates.get(hour, {})
        try:
            self._four_log(
                'pullback_forward_hour',
                decision_hour_utc=datetime.fromtimestamp(hour, UTC).isoformat(),
                pairs_ready=len(self._four_frames),
                candidates={pair: float(score) for pair, (score, _) in scores.items()},
                rule=self.PULLBACK_RULE,
            )
        except OSError:
            logging.getLogger(__name__).exception('Could not record the forward paper observation')


class H04PullbackV2Control(ForwardHourAudit, PullbackSoloRuntime):
    PULLBACK_RULE = 'original'


class H04PullbackNormalFloorForward(ForwardHourAudit, H04PullbackNormalFloor):
    pass
