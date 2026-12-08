"""Standalone H04 pullback, with a normal-tier floor and a wider strong trend exit."""
from pullback_refinement import PullbackRefinementMixin
from pullback_solo_runtime import PullbackSoloRuntime


class H04PullbackLong(PullbackRefinementMixin, PullbackSoloRuntime):
    PULLBACK_RULE='normal_trail_runner'

    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        normal=self.math_core.parameters_for_tier(self.box_p,'normal')
        self._four_log('pullback_effective_exit',rule=self.PULLBACK_RULE,
                       normal_trail_atr=normal.trail_atr,normal_hold_hours=normal.hold_hours,
                       strong_trail_atr=self.box_p.trail_atr,strong_hold_hours=self.box_p.hold_hours)


class H04PullbackNormalFloor(H04PullbackLong):
    PULLBACK_RULE='normal_trail'
