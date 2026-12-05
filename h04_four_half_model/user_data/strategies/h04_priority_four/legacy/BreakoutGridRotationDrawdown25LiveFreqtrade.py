"""Three-strategy release with a 25% portfolio defensive-risk boundary.

Preserves the original 18% release, its trade management and persisted LIVE
high-water file. The inherited recovery rules and 15% defensive scale remain
in force for Breakout/Grid; quality rotation retains its separate sizing.
"""
import logging
from hashlib import sha256
from pathlib import Path

from .BreakoutGridRotationLiveFreqtrade import BreakoutGridRotationLiveFreqtrade

# Pin the additive adapter from the manifest-verified entrypoint. The running
# GUI can keep its existing dependency list and does not need a restart.
GRID_STOP_SYNC_SHA256 = "4f9f19616dbbfca3aafd10a46718bdb3d672eaf81332177ba29f92e16c94c135"
if sha256(Path(__file__).with_name("GridStopOrderSyncV2.py").read_bytes()).hexdigest() != GRID_STOP_SYNC_SHA256:
    raise RuntimeError("Grid stop synchronization adapter checksum mismatch")
from .GridStopOrderSyncV2 import GridStopOrderSyncMixin, install as install_grid_stop_sync, live


logger = logging.getLogger(__name__)


class BreakoutGridRotationDrawdown25LiveFreqtrade(GridStopOrderSyncMixin, BreakoutGridRotationLiveFreqtrade):
    PORTFOLIO_GOVERNOR_TRIGGER = 0.25
    STRATEGY_VERSION = "breakout_grid_deep_hour50_rotation_p2_extension25_dd25_live_20261018_stop_sync_native_v2_20261031"

    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        if live(self):
            install_grid_stop_sync()
            logger.info("Grid partial-exit stop synchronization enabled: original backtest price rule; acknowledge before retirement")
        logger.info(
            "Breakout/Grid portfolio governor enabled: trigger=%.2f%% "
            "defensive_scale=%.2f%% recovery_scale=%.2f%% restored_peak=%.8f "
            "state_basename=%s",
            100 * self.PORTFOLIO_GOVERNOR_TRIGGER,
            100 * self.PORTFOLIO_DEFENSIVE_SCALE,
            100 * self.PORTFOLIO_RECOVERY_SCALE,
            self._peak_equity,
            self.ADAPTIVE_STATE_BASENAME,
        )
