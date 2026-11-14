"""Memoize immutable candle reads only; include native DP visibility in keys."""
class ReadCacheMixin:
    def _latest_row(self,pair,current_time):
        visible=getattr(self.dp,'_DataProvider__slice_index',{}).get(pair)
        key=(int(current_time.timestamp())//3600,visible)
        cache=getattr(self,'_portfolio_hour_read_cache',None)
        if cache is None:cache={};self._portfolio_hour_read_cache=cache
        if pair not in cache or cache[pair][0]!=key:
            cache[pair]=(key,super()._latest_row(pair,current_time))
        value=cache[pair][1]
        return None if value is None else value.copy()

    def _latest_completed_precision_candle(self,pair,current_time):
        key=int(current_time.timestamp())//60
        cache=getattr(self,'_portfolio_minute_read_cache',None)
        if cache is None:cache={};self._portfolio_minute_read_cache=cache
        if pair not in cache or cache[pair][0]!=key:
            cache[pair]=(key,super()._latest_completed_precision_candle(pair,current_time))
        value=cache[pair][1]
        return None if value is None else value.copy()
