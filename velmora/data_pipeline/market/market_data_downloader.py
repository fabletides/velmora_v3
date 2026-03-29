"""
Market Data Downloader
Downloads historical price and volume data for IPO stocks.
Primary source: yfinance (Yahoo Finance)
Fallback: Alpha Vantage API

Also downloads macro data: VIX, SPY, QQQ, IWM
"""

import logging
import time
import json
from pathlib import Path
from datetime import date, datetime, timedelta
from typing import Optional, Dict, List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.settings import RAW_DIR, PROCESSED_DIR, ALPHA_VANTAGE_KEY

logger = logging.getLogger(__name__)


class MarketDataDownloader:
    """
    Downloads OHLCV data for IPO tickers and macro indices.
    """

    MACRO_TICKERS = ["^VIX", "SPY", "QQQ", "IWM", "^TNX", "HYG"]

    def __init__(self):
        self.raw_dir = RAW_DIR / "market"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._yf_available = self._check_yfinance()

    def _check_yfinance(self) -> bool:
        try:
            import yfinance
            return True
        except ImportError:
            logger.warning("[Market] yfinance not installed. Run: pip install yfinance")
            return False

    def download_ticker(
        self,
        ticker: str,
        start_date: str,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> Optional[Dict]:
        """
        Download OHLCV data for a single ticker.
        Returns dict with date → {open, high, low, close, adj_close, volume}
        """
        end = end_date or datetime.today().strftime("%Y-%m-%d")
        cache_key = f"{ticker.replace('^', 'CARET')}_{start_date}_{end}.json"
        cache_path = self.raw_dir / cache_key

        if use_cache and cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)

        if not self._yf_available:
            return None

        try:
            import yfinance as yf
            ticker_obj = yf.Ticker(ticker)
            df = ticker_obj.history(start=start_date, end=end, auto_adjust=True)

            if df.empty:
                logger.warning(f"[Market] No data for {ticker}")
                return None

            result = {}
            for idx, row in df.iterrows():
                date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
                result[date_str] = {
                    "open": round(float(row["Open"]), 4) if not _isnan(row["Open"]) else None,
                    "high": round(float(row["High"]), 4) if not _isnan(row["High"]) else None,
                    "low": round(float(row["Low"]), 4) if not _isnan(row["Low"]) else None,
                    "close": round(float(row["Close"]), 4) if not _isnan(row["Close"]) else None,
                    "adj_close": round(float(row["Close"]), 4) if not _isnan(row["Close"]) else None,
                    "volume": int(row["Volume"]) if not _isnan(row["Volume"]) else None,
                }

            with open(cache_path, "w") as f:
                json.dump(result, f)

            logger.info(f"[Market] Downloaded {ticker}: {len(result)} trading days")
            return result

        except Exception as e:
            logger.error(f"[Market] Failed to download {ticker}: {e}")
            return None

    def download_batch(
        self,
        tickers: List[Dict],  # [{"ticker": str, "ipo_date": str, "ipo_id": str}, ...]
        lookback_days: int = 30,
        lookforward_days: int = 730,
    ) -> Dict[str, Dict]:
        """
        Download market data for multiple IPO tickers.
        Returns mapping of ipo_id → market data dict.
        """
        results = {}
        for i, item in enumerate(tickers):
            ticker = item["ticker"]
            ipo_date = item["ipo_date"]
            ipo_id = item.get("ipo_id", ticker)

            if not ticker or ticker == "":
                continue

            # Calculate date range
            try:
                ipo_dt = datetime.strptime(ipo_date[:10], "%Y-%m-%d")
                start = (ipo_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
                end = min(
                    (ipo_dt + timedelta(days=lookforward_days)).strftime("%Y-%m-%d"),
                    datetime.today().strftime("%Y-%m-%d"),
                )
            except ValueError:
                continue

            data = self.download_ticker(ticker, start, end)
            if data:
                results[ipo_id] = data

            # Rate limiting
            if i % 10 == 0 and i > 0:
                logger.info(f"[Market] Batch progress: {i}/{len(tickers)}")
                time.sleep(0.5)

        return results

    def download_macro_data(self, start_date: str = "2010-01-01") -> Dict[str, Dict]:
        """
        Download macro indices: VIX, SPY, QQQ, IWM, 10Y yield, HY spread.
        """
        macro_data = {}
        end = datetime.today().strftime("%Y-%m-%d")

        for ticker in self.MACRO_TICKERS:
            logger.info(f"[Market] Downloading macro: {ticker}")
            data = self.download_ticker(ticker, start_date, end)
            if data:
                macro_data[ticker] = data
            time.sleep(0.3)

        return macro_data

    def compute_derived_features(
        self, ohlcv: Dict[str, Dict], ipo_price: Optional[float]
    ) -> Dict[str, Dict]:
        """
        Compute derived features from OHLCV data:
        - VWAP (approximated)
        - Turnover %
        - Price vs IPO
        - Rolling volatility
        - ADV (average daily volume)
        """
        if not ohlcv:
            return {}

        dates = sorted(ohlcv.keys())
        closes = [ohlcv[d]["close"] for d in dates if ohlcv[d]["close"] is not None]
        volumes = [ohlcv[d]["volume"] for d in dates if ohlcv[d]["volume"] is not None]

        if not closes:
            return ohlcv

        adv_20 = sum(volumes[-20:]) / min(20, len(volumes)) if volumes else None

        enriched = {}
        for i, d in enumerate(dates):
            row = dict(ohlcv[d])
            close = row.get("close")
            volume = row.get("volume")

            # VWAP approximation
            if close and row.get("high") and row.get("low"):
                row["vwap"] = round((row["high"] + row["low"] + close) / 3, 4)

            # Price vs IPO
            if close and ipo_price and ipo_price > 0:
                row["price_vs_ipo"] = round((close - ipo_price) / ipo_price, 4)

            # 20-day realized volatility
            if i >= 20:
                window = [ohlcv[dates[j]]["close"] for j in range(i-20, i)
                          if ohlcv[dates[j]]["close"]]
                if len(window) >= 15:
                    import math
                    log_returns = [math.log(window[k]/window[k-1])
                                   for k in range(1, len(window))
                                   if window[k] and window[k-1]]
                    if log_returns:
                        mean = sum(log_returns) / len(log_returns)
                        variance = sum((r - mean) ** 2 for r in log_returns) / len(log_returns)
                        row["realized_vol_20d"] = round(math.sqrt(variance * 252), 4)

            # Turnover (volume / float approximation)
            if volume and adv_20 and adv_20 > 0:
                row["turnover_pct"] = round(volume / adv_20, 4)

            enriched[d] = row

        return enriched

    def compute_macro_regime(self, macro_data: Dict[str, Dict], date_str: str) -> Dict:
        """
        Extract macro regime features for a specific date.
        """
        features = {
            "vix": None,
            "spy_return_1d": None,
            "spy_return_5d": None,
            "spy_return_20d": None,
            "market_regime": "neutral",
        }

        vix_data = macro_data.get("^VIX", {})
        spy_data = macro_data.get("SPY", {})

        if date_str in vix_data:
            features["vix"] = vix_data[date_str].get("close")

        # SPY returns
        spy_dates = sorted(spy_data.keys())
        if date_str in spy_dates:
            idx = spy_dates.index(date_str)
            if idx >= 20:
                c0 = spy_data[spy_dates[idx]].get("close")
                c1d = spy_data[spy_dates[idx-1]].get("close")
                c5d = spy_data[spy_dates[idx-5]].get("close")
                c20d = spy_data[spy_dates[idx-20]].get("close")
                if c0 and c1d:
                    features["spy_return_1d"] = (c0 - c1d) / c1d
                if c0 and c5d:
                    features["spy_return_5d"] = (c0 - c5d) / c5d
                if c0 and c20d:
                    features["spy_return_20d"] = (c0 - c20d) / c20d

        # Determine regime
        vix = features.get("vix")
        ret_20 = features.get("spy_return_20d")
        if vix and ret_20:
            if vix < 20 and ret_20 > 0:
                features["market_regime"] = "bull"
            elif vix > 30 or ret_20 < -0.05:
                features["market_regime"] = "bear"
            else:
                features["market_regime"] = "neutral"

        return features


def _isnan(val) -> bool:
    try:
        import math
        return math.isnan(float(val))
    except (TypeError, ValueError):
        return val is None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    dl = MarketDataDownloader()

    # Test download
    print("Downloading Airbnb (ABNB) market data...")
    data = dl.download_ticker("ABNB", "2020-12-01", "2022-12-31")
    if data:
        dates = sorted(data.keys())
        print(f"  First date: {dates[0]}, Close: {data[dates[0]].get('close')}")
        print(f"  Last date: {dates[-1]}, Close: {data[dates[-1]].get('close')}")
        print(f"  Total days: {len(dates)}")
