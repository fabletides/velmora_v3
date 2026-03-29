"""
IPO Dataset Builder
Builds historical IPO dataset from SEC EDGAR + supplementary sources.
"""

import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, List

from config.settings import RAW_DIR, PROCESSED_DIR
from config.database import get_engine, get_session, init_db, IPO, LockupEvent
from data_pipeline.sec.sec_downloader import SECDownloader
from data_pipeline.sec.s1_parser import S1Parser

logger = logging.getLogger(__name__)

# ── SIC → Sector Mapping ─────────────────────────────
SIC_TO_SECTOR = {
    range(100, 999): "Agriculture",
    range(1000, 1499): "Mining",
    range(1500, 1799): "Construction",
    range(2000, 3999): "Manufacturing",
    range(4000, 4999): "Transportation",
    range(5000, 5199): "Wholesale",
    range(5200, 5999): "Retail",
    range(6000, 6499): "Finance",
    range(6500, 6799): "Real Estate",
    range(7000, 7999): "Services",
    range(8000, 8999): "Healthcare",
    range(9000, 9999): "Government",
}

TECH_SICS = {7372, 7371, 7374, 7379, 3674, 3577, 3669, 3672, 3812}


def sic_to_sector(sic: Optional[str]) -> str:
    if not sic:
        return "Unknown"
    try:
        code = int(sic)
    except (ValueError, TypeError):
        return "Unknown"
    if code in TECH_SICS:
        return "Technology"
    for r, sector in SIC_TO_SECTOR.items():
        if code in r:
            return sector
    return "Unknown"


# ── Seed IPOs ───────────────────────────────────────
SEED_IPOS = [
    {"ticker": "ABNB", "cik": "1559720", "name": "Airbnb Inc", "date": "2020-12-10"},
    {"ticker": "DASH", "cik": "1792789", "name": "DoorDash Inc", "date": "2020-12-09"},
    {"ticker": "RIVN", "cik": "1874178", "name": "Rivian Automotive", "date": "2021-11-10"},
    {"ticker": "COIN", "cik": "1679788", "name": "Coinbase Global", "date": "2021-04-14"},
    {"ticker": "RBLX", "cik": "1315098", "name": "Roblox Corporation", "date": "2021-03-10"},
    {"ticker": "LYFT", "cik": "1759509", "name": "Lyft Inc", "date": "2019-03-29"},
    {"ticker": "UBER", "cik": "1543151", "name": "Uber Technologies", "date": "2019-05-10"},
    {"ticker": "SNOW", "cik": "1640147", "name": "Snowflake Inc", "date": "2020-09-16"},
    {"ticker": "PLTR", "cik": "1321655", "name": "Palantir Technologies", "date": "2020-09-30"},
    {"ticker": "PATH", "cik": "1801750", "name": "UiPath Inc", "date": "2021-04-21"},
    {"ticker": "DDOG", "cik": "1561461", "name": "Datadog Inc", "date": "2019-09-19"},
    {"ticker": "ZI", "cik": "1794783", "name": "ZoomInfo Technologies", "date": "2020-06-04"},
    {"ticker": "WISH", "cik": "1801170", "name": "ContextLogic Inc", "date": "2020-12-16"},
    {"ticker": "AI", "cik": "1577552", "name": "C3.ai Inc", "date": "2020-12-09"},
    {"ticker": "SOFI", "cik": "1818502", "name": "SoFi Technologies", "date": "2021-06-01"},
    {"ticker": "AFRM", "cik": "1820953", "name": "Affirm Holdings", "date": "2021-01-13"},
    {"ticker": "HOOD", "cik": "1783879", "name": "Robinhood Markets", "date": "2021-07-29"},
    {"ticker": "COUR", "cik": "1651562", "name": "Coursera Inc", "date": "2021-03-31"},
    {"ticker": "DKNG", "cik": "1698382", "name": "DraftKings Inc", "date": "2020-04-24"},
    {"ticker": "LMND", "cik": "1671584", "name": "Lemonade Inc", "date": "2020-07-02"},
    {"ticker": "ROOT", "cik": "1691818", "name": "Root Inc", "date": "2020-10-28"},
    {"ticker": "OPEN", "cik": "1801802", "name": "Opendoor Technologies", "date": "2020-12-21"},
    {"ticker": "SKLZ", "cik": "1801170", "name": "Skillz Inc", "date": "2020-12-16"},
    {"ticker": "NUVL", "cik": "1860782", "name": "Nuvalent Inc", "date": "2022-06-22"},
    {"ticker": "ARM",  "cik": "1913971", "name": "Arm Holdings", "date": "2023-09-14"},
    {"ticker": "KVYO", "cik": "1969808", "name": "Klaviyo Inc", "date": "2023-09-20"},
    {"ticker": "INST", "cik": "1835016", "name": "Instructure Holdings", "date": "2021-06-25"},
    {"ticker": "MAPS", "cik": "1819810", "name": "WM Technology", "date": "2021-06-16"},
    {"ticker": "BIRD", "cik": "1704720", "name": "Allbirds Inc", "date": "2021-11-03"},
    {"ticker": "AMPL", "cik": "1866757", "name": "Amplitude Inc", "date": "2021-09-28"},
]


class IPODatasetBuilder:
    """Build historical IPO dataset from SEC + supplementary sources."""

    def __init__(self, use_sqlite: bool = True):
        self.sec_dl = SECDownloader()
        self.s1_parser = S1Parser()
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.processed_dir = PROCESSED_DIR
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    # ── Helpers ──────────────────────────────────────
    def _make_ipo_id(self, cik: str) -> str:
        return f"CIK{str(cik).zfill(10)}"

    def _parse_date(self, d: str) -> Optional[datetime.date]:
        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y%m%d"):
            try:
                return datetime.strptime(d, fmt).date()
            except (ValueError, TypeError):
                continue
        return None

    def _infer_exchange(self, ticker: str) -> str:
        nasdaq_tickers = {
            "ABNB", "DASH", "SNOW", "COIN", "RBLX", "LYFT", "UBER",
            "PLTR", "DDOG", "ZI", "AI", "AFRM", "HOOD", "DKNG",
            "LMND", "AMPL", "PATH", "SOFI", "NUVL", "KVYO", "ARM",
        }
        return "NASDAQ" if ticker in nasdaq_tickers else "NYSE"

    # ── Build single IPO ─────────────────────────────
    def _fetch_and_build_ipo(self, cik: str, ticker: str, name: str, ipo_date_str: str) -> Optional[IPO]:
        ipo_id = self._make_ipo_id(cik)
        ipo_date = self._parse_date(ipo_date_str)
        if not ipo_date:
            logger.warning(f"Invalid IPO date for {ticker}")
            return None

        # Fetch submissions
        try:
            subs = self.sec_dl.fetch_company_submissions(cik)
            s1_data = {}
            if subs:
                s1_filings = self.sec_dl.extract_s1_filings(subs)
                if s1_filings:
                    s1_data = self.s1_parser.parse(
                        cik=cik,
                        accession=s1_filings[0].get("accession", ""),
                        company_name=name,
                    )
            shares_outstanding = None
            facts = self.sec_dl.fetch_company_facts(cik)
            if facts:
                shares_outstanding = self.sec_dl.extract_shares_outstanding(facts)

            shares_offered = s1_data.get("shares_offered")
            float_shares = shares_offered

            ipo = IPO(
                id=ipo_id,
                ticker=ticker,
                company_name=name,
                exchange=self._infer_exchange(ticker),
                ipo_date=ipo_date,
                ipo_price=s1_data.get("ipo_price"),
                shares_offered=shares_offered,
                shares_outstanding=shares_outstanding,
                float_shares=float_shares,
                market_cap_ipo=s1_data.get("market_cap_usd"),
                proceeds_usd=(s1_data.get("ipo_price") or 0) * (shares_offered or 0) if shares_offered else None,
                sic_code=s1_data.get("sic_code"),
                sector=sic_to_sector(s1_data.get("sic_code")),
                cik=cik,
                s1_filing_date=self._parse_date(
                    (subs or {}).get("filings", {}).get("recent", {}).get("filingDate", [""])[0]
                ) if subs else None,
                underwriter=", ".join(s1_data.get("underwriters", [])),
                country="US",
            )

            # Lockup
            if s1_data.get("lockup_days"):
                lockup = LockupEvent(
                    ipo_id=ipo_id,
                    lockup_type=s1_data.get("lockup_type", "uniform"),
                    expiry_date=ipo_date + timedelta(days=s1_data["lockup_days"]),
                    pct_float_unlocking=s1_data.get("lockup_pct") or 0.8,
                    holder_category="insider_vc",
                    source="S-1 filing",
                    days_after_ipo=s1_data["lockup_days"],
                )
                self.session.add(lockup)

            return ipo

        except Exception as e:
            logger.error(f"Failed building IPO {ticker}: {e}")
            return None

    # ── Build from seed ──────────────────────────────
    def build_from_seed(self) -> int:
        built = 0
        for seed in SEED_IPOS:
            cik, ticker, name, date_str = seed.values()
            ipo_id = self._make_ipo_id(cik)
            if self.session.query(IPO).filter_by(id=ipo_id).first():
                continue
            ipo = self._fetch_and_build_ipo(cik, ticker, name, date_str)
            if ipo:
                self.session.merge(ipo)
                self.session.commit()
                built += 1
                logger.info(f"Added seed IPO: {ticker} ({name})")
        logger.info(f"Seed build complete: {built} IPOs")
        return built

    # ── Export ───────────────────────────────────────
    def export_to_parquet(self) -> Optional[Path]:
        try:
            import pandas as pd
            ipos = self.session.query(IPO).all()
            df = pd.DataFrame([{
                "id": i.id, "ticker": i.ticker, "company_name": i.company_name,
                "exchange": i.exchange, "ipo_date": str(i.ipo_date),
                "ipo_price": float(i.ipo_price) if i.ipo_price else None,
                "shares_outstanding": i.shares_outstanding,
                "float_shares": i.float_shares,
                "market_cap_ipo": float(i.market_cap_ipo) if i.market_cap_ipo else None,
                "proceeds_usd": float(i.proceeds_usd) if i.proceeds_usd else None,
                "sector": i.sector, "sic_code": i.sic_code, "cik": i.cik,
                "underwriter": i.underwriter, "country": i.country,
            } for i in ipos])
            out_path = self.processed_dir / "ipos.parquet"
            df.to_parquet(out_path, index=False)
            logger.info(f"Exported {len(df)} IPOs to {out_path}")
            return out_path
        except ImportError:
            logger.error("pandas/pyarrow not installed.")
            return None

    def get_stats(self) -> Dict:
        total = self.session.query(IPO).count()
        with_price = self.session.query(IPO).filter(IPO.ipo_price.isnot(None)).count()
        with_lockup = self.session.query(LockupEvent).count()
        return {"total_ipos": total, "with_price": with_price, "with_lockup": with_lockup}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    builder = IPODatasetBuilder(use_sqlite=True)
    logger.info("Building from seed IPOs...")
    n = builder.build_from_seed()
    logger.info(f"Built {n} IPO records")
    logger.info("Stats: %s", builder.get_stats())