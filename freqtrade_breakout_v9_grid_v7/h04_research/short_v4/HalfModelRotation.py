"""Fixed half exposure for model-only offers; the quality component's budget is unchanged."""
class HalfModelRisk:
    def bot_start(self,**kwargs):
        super().bot_start(**kwargs)
        model=self.model_slot.strategy
        full=model._notional
        model._notional=lambda order_plan:.5*full(order_plan)
