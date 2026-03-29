"""
SEC EDGAR Downloader
Downloads company submissions, S-1 filings index, and 13F filing lists
from real SEC EDGAR endpoints.

Rate limit: 10 requests/second max (we use 0.15s delay = ~6.5/sec)
"""

import time
import logging
import requests
import json
import gzip
import csv
import io
from pathlib import Path
from typing import Optional, Dict, List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import (
    SEC_BASE_URL, SEC_EDGAR_FULL_INDEX, SEC_SUBMISSIONS_URL,
    SEC_USER_AGENT, SEC_REQUEST_DELAY, RAW_DIR
)

logger = logging.getLogger(__name__)


class SECDownloader:
    """
    Downloads real SEC EDGAR data.
    Respects SEC rate limits and user-agent requirements.
    """

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": SEC_USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
            "Host": "data.sec.gov",
        })
        self.raw_dir = RAW_DIR / "sec"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._last_request = 0.0

    def _get(self, url: str, timeout: int = 30) -> Optional[requests.Response]:
        """Rate-limited GET with retry logic."""
        elapsed = time.time() - self._last_request
        if elapsed < SEC_REQUEST_DELAY:
            time.sleep(SEC_REQUEST_DELAY - elapsed)

        for attempt in range(3):
            try:
                resp = self.session.get(url, timeout=timeout)
                self._last_request = time.time()
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                wait = 2 ** attempt
                logger.warning(f"[SEC] Attempt {attempt+1} failed for {url}: {e}. Retrying in {wait}s")
                time.sleep(wait)
        logger.error(f"[SEC] All retries exhausted for {url}")
        return None

    # ── Company Submissions ─────────────────────────────────────────────────

    def fetch_company_submissions(self, cik: str) -> Optional[Dict]:
        """
        Fetch all filings for a company by CIK.
        Returns parsed JSON from https://data.sec.gov/submissions/CIK{cik}.json
        """
        cik_padded = str(cik).zfill(10)
        url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
        cache_path = self.raw_dir / f"submissions_{cik_padded}.json"

        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)

        resp = self._get(url)
        if resp is None:
            return None

        data = resp.json()
        with open(cache_path, "w") as f:
            json.dump(data, f)
        logger.info(f"[SEC] Downloaded submissions for CIK {cik}: {data.get('name', 'Unknown')}")
        return data

    def extract_s1_filings(self, submissions: Dict) -> List[Dict]:
        """
        Extract S-1 and S-1/A filings from company submissions JSON.
        """
        filings = []
        recent = submissions.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        for i, form in enumerate(forms):
            if form in ("S-1", "S-1/A", "F-1", "F-1/A"):
                filings.append({
                    "form_type": form,
                    "filing_date": dates[i] if i < len(dates) else None,
                    "accession": accessions[i] if i < len(accessions) else None,
                    "primary_doc": primary_docs[i] if i < len(primary_docs) else None,
                    "cik": submissions.get("cik"),
                    "company": submissions.get("name"),
                })
        return filings

    # ── Full-Index (bulk discovery) ─────────────────────────────────────────

    def download_full_index(self, year: int, quarter: int) -> Optional[Path]:
        """
        Download company.gz index for a quarter — lists ALL filers.
        URL: https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/company.gz
        """
        url = f"{SEC_EDGAR_FULL_INDEX}/{year}/QTR{quarter}/company.gz"
        out_path = self.raw_dir / f"index_{year}_Q{quarter}.csv"

        if out_path.exists():
            logger.info(f"[SEC] Index {year}/Q{quarter} already cached.")
            return out_path

        # Use edgar-specific headers
        headers = {"User-Agent": SEC_USER_AGENT, "Host": "www.sec.gov"}
        for attempt in range(3):
            try:
                elapsed = time.time() - self._last_request
                if elapsed < SEC_REQUEST_DELAY:
                    time.sleep(SEC_REQUEST_DELAY - elapsed)
                resp = requests.get(url, headers=headers, timeout=60)
                self._last_request = time.time()
                resp.raise_for_status()
                break
            except requests.RequestException as e:
                time.sleep(2 ** attempt)
                if attempt == 2:
                    logger.error(f"[SEC] Failed to download index {year}/Q{quarter}: {e}")
                    return None

        try:
            content = gzip.decompress(resp.content).decode("latin-1")
        except Exception:
            content = resp.text

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"[SEC] Downloaded index {year}/Q{quarter} → {out_path}")
        return out_path

    def parse_index_for_form(self, index_path: Path, form_type: str) -> List[Dict]:
        """
        Parse a full-index company.gz file and extract rows for a specific form type.
        """
        results = []
        with open(index_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) >= 5 and parts[2].strip() == form_type:
                    results.append({
                        "company_name": parts[0].strip(),
                        "cik": parts[1].strip(),
                        "form_type": parts[2].strip(),
                        "date_filed": parts[3].strip(),
                        "filename": parts[4].strip(),
                    })
        return results

    def get_all_s1_filers(self, start_year: int = 2010, end_year: int = 2024) -> List[Dict]:
        """
        Download all quarterly indices and extract S-1/F-1 filers.
        Returns a deduplicated list of IPO candidates.
        """
        all_filers = {}
        for year in range(start_year, end_year + 1):
            for q in range(1, 5):
                idx_path = self.download_full_index(year, q)
                if idx_path is None:
                    continue
                for form in ("S-1", "F-1"):
                    rows = self.parse_index_for_form(idx_path, form)
                    for r in rows:
                        cik = r["cik"]
                        if cik not in all_filers:
                            all_filers[cik] = r
                logger.info(f"[SEC] {year}/Q{q}: {len(all_filers)} unique S-1/F-1 filers so far")
        return list(all_filers.values())

    # ── 13F Holdings ───────────────────────────────────────────────────────

    def get_13f_filers(self, year: int, quarter: int) -> List[Dict]:
        """Download and parse 13F filers from quarterly index."""
        idx_path = self.download_full_index(year, quarter)
        if idx_path is None:
            return []
        return self.parse_index_for_form(idx_path, "13F-HR")

    def fetch_13f_filing(self, cik: str, accession: str) -> Optional[str]:
        """
        Fetch raw 13F-HR filing XML/text from EDGAR.
        Returns the filing text content.
        """
        acc_clean = accession.replace("-", "")
        cik_padded = str(cik).zfill(10)
        url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/"
            f"{acc_clean}/{accession}-index.htm"
        )
        cache_path = self.raw_dir / f"13f_{cik_padded}_{acc_clean}.txt"
        if cache_path.exists():
            return cache_path.read_text(errors="replace")

        resp = self._get(url)
        if resp is None:
            return None
        cache_path.write_text(resp.text)
        return resp.text

    # ── Company Facts (XBRL) ────────────────────────────────────────────────

    def fetch_company_facts(self, cik: str) -> Optional[Dict]:
        """
        Fetch structured financial data from XBRL company facts API.
        Contains shares outstanding, revenue, etc.
        """
        cik_padded = str(cik).zfill(10)
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json"
        cache_path = self.raw_dir / f"facts_{cik_padded}.json"

        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)

        resp = self._get(url)
        if resp is None:
            return None

        data = resp.json()
        with open(cache_path, "w") as f:
            json.dump(data, f)
        return data

    def extract_shares_outstanding(self, facts: Dict) -> Optional[int]:
        """Extract common shares outstanding from XBRL facts."""
        try:
            us_gaap = facts.get("facts", {}).get("us-gaap", {})
            shares_keys = [
                "CommonStockSharesOutstanding",
                "CommonStockSharesIssued",
                "EntityCommonStockSharesOutstanding",
            ]
            for key in shares_keys:
                if key in us_gaap:
                    units = us_gaap[key].get("units", {})
                    shares_data = units.get("shares", [])
                    if shares_data:
                        latest = sorted(shares_data, key=lambda x: x.get("end", ""), reverse=True)
                        return latest[0].get("val")
        except Exception:
            pass
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    dl = SECDownloader()

    # Test: fetch a known IPO company (e.g., Rivian, CIK 1874178)
    print("Testing SEC downloader with Rivian (CIK 1874178)...")
    subs = dl.fetch_company_submissions("1874178")
    if subs:
        print(f"Company: {subs.get('name')}")
        s1s = dl.extract_s1_filings(subs)
        print(f"S-1 filings found: {len(s1s)}")
        for s in s1s[:3]:
            print(f"  {s['form_type']} | {s['filing_date']} | {s['accession']}")
