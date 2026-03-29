"""
SEC Form 13F Parser
Parses institutional investment manager quarterly holdings disclosures.
13F-HR filings report holdings of $100M+ managers.

Each filing contains:
- Manager CIK and identity
- Holdings table: CUSIP, shares, value, investment discretion
"""

import re
import xml.etree.ElementTree as ET
import logging
import time
import requests
from pathlib import Path
from typing import Optional, Dict, List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.settings import SEC_USER_AGENT, SEC_REQUEST_DELAY, RAW_DIR

logger = logging.getLogger(__name__)


class Form13FParser:
    """
    Downloads and parses SEC 13F-HR filings to extract institutional holdings.
    """

    CUSIP_PATTERN = re.compile(r'\b([A-Z0-9]{9})\b')
    VALUE_PATTERN = re.compile(r'<value>([\d]+)</value>', re.IGNORECASE)
    SHARES_PATTERN = re.compile(r'<sshPrnamt>([\d]+)</sshPrnamt>', re.IGNORECASE)
    ISSUER_PATTERN = re.compile(r'<nameOfIssuer>(.*?)</nameOfIssuer>', re.IGNORECASE)

    # 13F XML namespaces
    NS = {
        'ns': 'http://www.sec.gov/edgar/document/thirteenf/informationtable',
        'xbrli': 'http://www.xbrl.org/2003/instance',
    }

    def __init__(self):
        self.raw_dir = RAW_DIR / "sec" / "13f_filings"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": SEC_USER_AGENT})
        self._last_request = 0.0

    def _get(self, url: str, timeout: int = 30) -> Optional[requests.Response]:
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
                time.sleep(2 ** attempt)
                if attempt == 2:
                    logger.error(f"[13F] Failed {url}: {e}")
                    return None

    def get_filing_documents(self, cik: str, accession: str) -> List[Dict]:
        """
        Get list of documents in a 13F filing from the index page.
        """
        cik_padded = str(cik).zfill(10)
        acc_clean = accession.replace("-", "")
        idx_url = (
            f"https://www.sec.gov/cgi-bin/browse-edgar"
            f"?action=getcompany&CIK={cik_padded}&type=13F-HR&dateb=&owner=include&count=40&search_text="
        )

        docs_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/{acc_clean}/"
        )
        resp = self._get(docs_url)
        if resp is None:
            return []

        # Find XML information table
        xml_pattern = re.compile(r'href="(/Archives/edgar/data/[\w/]+\.xml)"', re.IGNORECASE)
        matches = xml_pattern.findall(resp.text)
        return [{"url": f"https://www.sec.gov{m}", "type": "xml"} for m in matches]

    def fetch_info_table_xml(self, cik: str, accession: str) -> Optional[str]:
        """
        Fetch the information table XML from a 13F filing.
        This is the main holdings data.
        """
        cik_padded = str(cik).zfill(10)
        acc_clean = accession.replace("-", "")
        cache_path = self.raw_dir / f"13f_{cik_padded}_{acc_clean}_table.xml"

        if cache_path.exists():
            return cache_path.read_text(errors="replace")

        # Build the info table URL (standard EDGAR naming convention)
        base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/{acc_clean}/"
        resp = self._get(base_url)
        if resp is None:
            return None

        # Find the information table file
        xml_links = re.findall(r'href="([^"]*infotable[^"]*\.xml)"', resp.text, re.IGNORECASE)
        if not xml_links:
            xml_links = re.findall(r'href="([^"]*\.xml)"', resp.text, re.IGNORECASE)

        for link in xml_links[:3]:
            full_url = f"https://www.sec.gov{link}" if link.startswith("/") else link
            xml_resp = self._get(full_url)
            if xml_resp and len(xml_resp.text) > 1000:
                cache_path.write_text(xml_resp.text)
                return xml_resp.text

        return None

    def parse_holdings_xml(self, xml_text: str, cik: str, filing_date: str) -> List[Dict]:
        """
        Parse 13F information table XML into structured holdings records.
        """
        holdings = []

        try:
            # Handle namespaces gracefully
            clean_xml = re.sub(r'\sxmlns[^"]*"[^"]*"', '', xml_text)
            root = ET.fromstring(clean_xml)
        except ET.ParseError:
            # Fall back to regex parsing
            return self._regex_parse_holdings(xml_text, cik, filing_date)

        for info_entry in root.iter():
            tag = info_entry.tag.split("}")[-1].lower()
            if tag == "infotable":
                holding = self._parse_infotable_element(info_entry, cik, filing_date)
                if holding:
                    holdings.append(holding)

        if not holdings:
            holdings = self._regex_parse_holdings(xml_text, cik, filing_date)

        return holdings

    def _parse_infotable_element(self, element: ET.Element, cik: str, filing_date: str) -> Optional[Dict]:
        """Extract fields from a single infotable XML element."""
        def find_val(tag: str) -> Optional[str]:
            for child in element.iter():
                if child.tag.split("}")[-1].lower() == tag.lower():
                    return (child.text or "").strip()
            return None

        try:
            name = find_val("nameOfIssuer") or ""
            cusip = find_val("cusip") or ""
            value_str = find_val("value") or "0"
            shares_str = find_val("sshPrnamt") or "0"
            put_call = find_val("putCall") or ""
            discretion = find_val("investmentDiscretion") or ""

            value = int(value_str.replace(",", "")) * 1000  # 13F values in thousands
            shares = int(shares_str.replace(",", ""))

            if not name and not cusip:
                return None

            return {
                "holder_cik": cik,
                "issuer_name": name,
                "cusip": cusip,
                "value_usd": value,
                "shares": shares,
                "put_call": put_call,
                "investment_discretion": discretion,
                "filing_date": filing_date,
            }
        except (ValueError, TypeError):
            return None

    def _regex_parse_holdings(self, xml_text: str, cik: str, filing_date: str) -> List[Dict]:
        """Fallback regex-based parser for non-standard XML."""
        holdings = []
        # Split by common info table delimiters
        entries = re.split(r'</?infoTable>', xml_text, flags=re.IGNORECASE)

        for entry in entries:
            if not entry.strip():
                continue

            def extract(tag: str) -> str:
                m = re.search(rf'<{tag}[^>]*>(.*?)</{tag}>', entry, re.IGNORECASE | re.DOTALL)
                return m.group(1).strip() if m else ""

            name = extract("nameOfIssuer")
            cusip = extract("cusip")
            value_str = extract("value")
            shares_str = extract("sshPrnamt")

            if not (name or cusip):
                continue

            try:
                value = int(re.sub(r'[^\d]', '', value_str)) * 1000 if value_str else 0
                shares = int(re.sub(r'[^\d]', '', shares_str)) if shares_str else 0
            except ValueError:
                continue

            holdings.append({
                "holder_cik": cik,
                "issuer_name": name,
                "cusip": cusip,
                "value_usd": value,
                "shares": shares,
                "put_call": extract("putCall"),
                "investment_discretion": extract("investmentDiscretion"),
                "filing_date": filing_date,
            })

        return holdings

    def parse_manager_info(self, cik: str, accession: str) -> Dict:
        """
        Extract filer (manager) metadata from 13F primary document.
        """
        cik_padded = str(cik).zfill(10)
        acc_clean = accession.replace("-", "")
        primary_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/{acc_clean}/"
        )
        resp = self._get(primary_url)
        if resp is None:
            return {"cik": cik}

        aum_pattern = re.compile(r'total value.*?\$([\d,\.]+)\s*(million|billion|thousand)', re.IGNORECASE)
        name_pattern = re.compile(r'<registrantName>(.*?)</registrantName>', re.IGNORECASE)

        name_m = name_pattern.search(resp.text)
        aum_m = aum_pattern.search(resp.text)

        info = {"cik": cik, "name": None, "aum_usd": None}
        if name_m:
            info["name"] = name_m.group(1).strip()
        if aum_m:
            try:
                val = float(aum_m.group(1).replace(",", ""))
                mult = {"million": 1e6, "billion": 1e9, "thousand": 1e3}[aum_m.group(2).lower()]
                info["aum_usd"] = val * mult
            except (ValueError, KeyError):
                pass

        return info

    def batch_parse_13f(self, filings: List[Dict]) -> List[Dict]:
        """
        Parse multiple 13F filings.
        Input: list of {"cik": ..., "accession": ..., "date_filed": ...}
        Returns: flat list of all holdings records.
        """
        all_holdings = []
        for i, filing in enumerate(filings):
            logger.info(f"[13F] Parsing {i+1}/{len(filings)}: CIK {filing['cik']}")
            xml = self.fetch_info_table_xml(filing["cik"], filing["accession"])
            if xml:
                holdings = self.parse_holdings_xml(xml, filing["cik"], filing["date_filed"])
                all_holdings.extend(holdings)
            time.sleep(SEC_REQUEST_DELAY)

        logger.info(f"[13F] Total holdings parsed: {len(all_holdings)}")
        return all_holdings


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = Form13FParser()
    print("13F Parser initialized. Use batch_parse_13f() with filing list.")
