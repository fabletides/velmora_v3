"""
S-1 / F-1 Filing Parser
Extracts IPO-relevant data from SEC S-1 filings:
- IPO price range
- Shares offered
- Lock-up provisions
- Underwriter information
- Risk factors (for NLP features)
"""

import re
import logging
import requests
import time
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.settings import SEC_USER_AGENT, SEC_REQUEST_DELAY, RAW_DIR

logger = logging.getLogger(__name__)


class S1Parser:
    """
    Parses SEC S-1 filings to extract structured IPO data.
    Works on raw HTML/text from EDGAR.
    """

    # Regex patterns for key S-1 fields
    PRICE_RANGE_PATTERN = re.compile(
        r'price\s+range.*?\$\s*([\d,\.]+)\s*(?:to|–|-)\s*\$\s*([\d,\.]+)',
        re.IGNORECASE | re.DOTALL
    )
    INITIAL_PRICE_PATTERN = re.compile(
        r'(?:initial\s+public\s+offering\s+price|offering\s+price)\s+(?:of\s+)?\$\s*([\d,\.]+)',
        re.IGNORECASE
    )
    SHARES_OFFERED_PATTERN = re.compile(
        r'(?:offering|offering\s+of)\s+([\d,]+)\s+shares',
        re.IGNORECASE
    )
    LOCKUP_DAYS_PATTERN = re.compile(
        r'(\d+)[- ]day\s+lock.?up|lock.?up.*?(\d+)[- ]day',
        re.IGNORECASE | re.DOTALL
    )
    LOCKUP_PCT_PATTERN = re.compile(
        r'(\d+)%.*?(?:shares|stock).*?(?:subject\s+to|covered\s+by)\s+lock.?up',
        re.IGNORECASE
    )
    UNDERWRITER_PATTERN = re.compile(
        r'(?:managed|underwritten)\s+by\s+([\w\s,&\.]+?)(?:\.|,\s+and)',
        re.IGNORECASE
    )
    MARKET_CAP_PATTERN = re.compile(
        r'market\s+capitalization.*?\$\s*([\d,\.]+)\s*(million|billion)',
        re.IGNORECASE
    )
    FLOAT_PATTERN = re.compile(
        r'(?:shares\s+outstanding|shares\s+of\s+common\s+stock\s+outstanding).*?([\d,]+)',
        re.IGNORECASE
    )

    def __init__(self):
        self.raw_dir = RAW_DIR / "sec" / "s1_filings"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": SEC_USER_AGENT})
        self._last_request = 0.0

    def _get(self, url: str) -> Optional[str]:
        elapsed = time.time() - self._last_request
        if elapsed < SEC_REQUEST_DELAY:
            time.sleep(SEC_REQUEST_DELAY - elapsed)
        try:
            resp = self.session.get(url, timeout=30)
            self._last_request = time.time()
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            logger.warning(f"[S1Parser] Failed to fetch {url}: {e}")
            return None

    def fetch_filing_text(self, cik: str, accession: str) -> Optional[str]:
        """Download S-1 filing text from EDGAR."""
        cik_padded = str(cik).zfill(10)
        acc_clean = accession.replace("-", "")
        cache_key = f"s1_{cik_padded}_{acc_clean}.txt"
        cache_path = self.raw_dir / cache_key

        if cache_path.exists():
            return cache_path.read_text(errors="replace")[:500_000]  # 500KB cap

        # Try the full submission text file
        url = f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/{acc_clean}/{accession}.txt"
        text = self._get(url)

        if text is None:
            # Try the index page to find the main document
            idx_url = f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/{acc_clean}/{accession}-index.htm"
            idx_text = self._get(idx_url)
            if idx_text:
                doc_link = self._extract_primary_doc_link(idx_text, cik_padded, acc_clean)
                if doc_link:
                    text = self._get(doc_link)

        if text:
            cache_path.write_text(text[:500_000])
        return text[:500_000] if text else None

    def _extract_primary_doc_link(self, index_html: str, cik: str, acc_clean: str) -> Optional[str]:
        """Find the primary document link from the filing index page."""
        pattern = re.compile(r'href="(/Archives/edgar/data/[\w/\.\-]+\.htm)"', re.IGNORECASE)
        matches = pattern.findall(index_html)
        if matches:
            return f"https://www.sec.gov{matches[0]}"
        return None

    # ── Field Extractors ──────────────────────────────────────────────────────

    def extract_ipo_price(self, text: str) -> Optional[float]:
        """Extract IPO offering price or midpoint of price range."""
        # Try exact price first
        m = self.INITIAL_PRICE_PATTERN.search(text[:50_000])
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                pass

        # Try price range — return midpoint
        m = self.PRICE_RANGE_PATTERN.search(text[:50_000])
        if m:
            try:
                lo = float(m.group(1).replace(",", ""))
                hi = float(m.group(2).replace(",", ""))
                return round((lo + hi) / 2, 2)
            except ValueError:
                pass
        return None

    def extract_shares_offered(self, text: str) -> Optional[int]:
        """Extract number of shares being offered."""
        matches = self.SHARES_OFFERED_PATTERN.findall(text[:100_000])
        values = []
        for m in matches:
            try:
                values.append(int(m.replace(",", "")))
            except ValueError:
                pass
        if values:
            return max(values)  # Take largest mention (often total offering)
        return None

    def extract_lockup_info(self, text: str) -> Dict:
        """
        Extract lock-up provisions from S-1.
        Returns: {days, pct_subject, type, expiry_clause}
        """
        info = {
            "lockup_days": None,
            "lockup_pct": None,
            "lockup_type": "uniform",
            "staged_tranches": [],
        }

        # Standard lock-up period
        m = self.LOCKUP_DAYS_PATTERN.search(text)
        if m:
            try:
                days_str = m.group(1) or m.group(2)
                info["lockup_days"] = int(days_str)
            except (ValueError, TypeError):
                pass

        # Percentage subject to lock-up
        m = self.LOCKUP_PCT_PATTERN.search(text)
        if m:
            try:
                info["lockup_pct"] = float(m.group(1)) / 100.0
            except ValueError:
                pass

        # Check for staged lock-up (multiple tranches)
        staged_pattern = re.compile(
            r'(\d+)%.*?(?:after|following)\s+(\d+)\s+days', re.IGNORECASE
        )
        tranches = staged_pattern.findall(text)
        if len(tranches) > 1:
            info["lockup_type"] = "staged"
            info["staged_tranches"] = [
                {"pct": float(p), "days": int(d)} for p, d in tranches
            ]

        return info

    def extract_underwriters(self, text: str) -> List[str]:
        """Extract lead underwriter names."""
        matches = self.UNDERWRITER_PATTERN.findall(text[:30_000])
        cleaned = []
        for m in matches:
            name = m.strip().rstrip(",").strip()
            if 3 < len(name) < 100:
                cleaned.append(name)
        # Common major underwriters
        majors = [
            "Goldman Sachs", "Morgan Stanley", "JP Morgan", "JPMorgan",
            "Bank of America", "Citigroup", "Credit Suisse", "Deutsche Bank",
            "Barclays", "UBS", "Jefferies", "Cowen", "Piper Sandler",
        ]
        found = []
        for u in majors:
            if u.lower() in text[:30_000].lower():
                found.append(u)
        return found or cleaned[:3]

    def extract_market_cap(self, text: str) -> Optional[float]:
        """Extract implied market cap at IPO (in USD)."""
        m = self.MARKET_CAP_PATTERN.search(text[:100_000])
        if m:
            try:
                val = float(m.group(1).replace(",", ""))
                multiplier = 1_000_000 if m.group(2).lower() == "million" else 1_000_000_000
                return val * multiplier
            except ValueError:
                pass
        return None

    def extract_sic_code(self, text: str) -> Optional[str]:
        """Extract SIC code from filing."""
        pattern = re.compile(r'SIC[:\s]+(\d{4})', re.IGNORECASE)
        m = pattern.search(text[:5_000])
        return m.group(1) if m else None

    # ── Full Parse ────────────────────────────────────────────────────────────

    def parse(self, cik: str, accession: str, company_name: str = "") -> Dict:
        """
        Full parse of an S-1 filing.
        Returns structured dict with all extracted fields.
        """
        result = {
            "cik": cik,
            "accession": accession,
            "company_name": company_name,
            "ipo_price": None,
            "shares_offered": None,
            "underwriters": [],
            "market_cap_usd": None,
            "lockup_days": None,
            "lockup_pct": None,
            "lockup_type": "uniform",
            "staged_lockup_tranches": [],
            "sic_code": None,
            "parse_success": False,
        }

        text = self.fetch_filing_text(cik, accession)
        if text is None:
            logger.warning(f"[S1Parser] Could not fetch filing {cik}/{accession}")
            return result

        # Strip HTML tags for cleaner text
        clean_text = re.sub(r'<[^>]+>', ' ', text)
        clean_text = re.sub(r'\s+', ' ', clean_text)

        result["ipo_price"] = self.extract_ipo_price(clean_text)
        result["shares_offered"] = self.extract_shares_offered(clean_text)
        result["underwriters"] = self.extract_underwriters(clean_text)
        result["market_cap_usd"] = self.extract_market_cap(clean_text)
        result["sic_code"] = self.extract_sic_code(clean_text)

        lockup = self.extract_lockup_info(clean_text)
        result.update({
            "lockup_days": lockup["lockup_days"],
            "lockup_pct": lockup["lockup_pct"],
            "lockup_type": lockup["lockup_type"],
            "staged_lockup_tranches": lockup["staged_tranches"],
        })

        result["parse_success"] = any([
            result["ipo_price"],
            result["shares_offered"],
            result["lockup_days"],
        ])

        logger.info(
            f"[S1Parser] {company_name} ({cik}): "
            f"price={result['ipo_price']}, shares={result['shares_offered']}, "
            f"lockup={result['lockup_days']}d"
        )
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = S1Parser()
    # Test with Airbnb S-1 (CIK: 1559720, filed 2020)
    result = parser.parse("1559720", "0001559720-20-000007", "Airbnb Inc")
    print(json.dumps(result, indent=2, default=str))
