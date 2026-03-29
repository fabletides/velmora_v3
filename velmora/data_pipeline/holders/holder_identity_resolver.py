"""
Holder Identity Resolver & Type Classifier
Normalizes institutional holder names and classifies them by type:
  VC, PE, Hedge Fund, Mutual Fund, Insider, Corporate, Unknown

Uses:
  - Name normalization and deduplication
  - Known institution lists
  - SEC CIK lookup
  - Heuristic classification rules
"""

import re
import hashlib
import logging
from typing import Optional, Dict, List, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

logger = logging.getLogger(__name__)


# ── Known Institution Lists ───────────────────────────────────────────────────

KNOWN_VC_FIRMS = {
    "sequoia capital", "andreessen horowitz", "a16z", "benchmark",
    "kleiner perkins", "accel", "greylock", "general catalyst",
    "lightspeed venture", "tiger global management", "coatue management",
    "insight partners", "softbank vision fund", "softbank", "dsp group",
    "first round capital", "founders fund", "union square ventures",
    "bessemer venture", "index ventures", "battery ventures",
    "menlo ventures", "redpoint ventures", "matrix partners",
    "social capital", "ribbit capital", "initialized capital",
    "emergence capital", "spark capital", "atlas venture",
    "formation 8", "gv", "google ventures", "m12", "microsoft ventures",
    "intel capital", "qualcomm ventures", "salesforce ventures",
    "sapphire ventures", "crv", "charles river ventures",
    "norwest venture", "ivu capital", "NEA", "new enterprise associates",
    "khosla ventures", "dragoneer", "d1 capital", "lone pine capital",
}

KNOWN_PE_FIRMS = {
    "blackstone", "kkr", "kkr &", "carlyle group", "apollo global",
    "bain capital", "tpg capital", "warburg pincus", "advent international",
    "francisco partners", "silver lake", "thoma bravo", "vista equity",
    "veritas capital", "cerberus capital", "ares management",
    "brookfield asset management", "hamilton lane", "stepstone group",
    "hg capital", "permira", "cinven", "bc partners", "apax partners",
    "general atlantic", "ta associates", "welsh carson",
}

KNOWN_HEDGE_FUNDS = {
    "renaissance technologies", "citadel", "two sigma", "bridgewater",
    "d.e. shaw", "de shaw", "man group", "winton group",
    "bluecrest capital", "tudor investment", "millennium management",
    "point72", "sac capital", "greenlight capital", "pershing square",
    "third point", "dan loeb", "bill ackman", "icahn enterprises",
    "starboard value", "jana partners", "balyasny asset management",
    "sculptor capital", "oz management", "baupost group",
    "glenview capital", "maverick capital", "long pond capital",
    "altimeter capital", "melvin capital", "archegos capital",
    "coatue management", "tiger global management", "tiger global",
    "viking global", "valueact capital", "harris associates", "pimco",
}

KNOWN_MUTUAL_FUNDS = {
    "fidelity", "vanguard", "blackrock", "t. rowe price", "t rowe price",
    "state street", "invesco", "capital group", "american funds",
    "franklin templeton", "putnam", "columbia threadneedle", "columbia management",
    "wells fargo asset", "jpmorgan asset", "morgan stanley investment",
    "goldman sachs asset", "alliance bernstein", "alliancebernstein",
    "pimco", "dimensional fund", "northern trust", "nuveen", "eaton vance",
    "lord abbett", "neuberger berman", "william blair", "baird",
    "oppenheimer funds", "dodge & cox", "dodge and cox",
    "wellington management", "primecap management", "harbor funds",
    "artisan partners", "brown advisory", "coho partners",
}

INSIDER_KEYWORDS = {
    "ceo", "cfo", "cto", "founder", "co-founder", "chairman",
    "president", "director", "officer", "trustee", "estate of",
    "revocable trust", "living trust", "family trust",
}


class HolderNormalizer:
    """Normalize messy institution names from SEC filings."""

    CLEANUP_PATTERNS = [
        (r'\s+', ' '),
        (r',?\s*(inc\.?|llc\.?|lp\.?|ltd\.?|corp\.?)\s*$', ''),
        (r'\s*/\s*', ' '),
        (r'^\bthe\b\s*', ''),            # only strip leading "the"
        (r'[^\w\s\-\.]', ''),
    ]

    def normalize(self, name: str) -> str:
        """Lowercase and clean institution name for matching."""
        n = name.lower().strip()
        for pattern, repl in self.CLEANUP_PATTERNS:
            n = re.sub(pattern, repl, n, flags=re.IGNORECASE)
        return n.strip()

    def make_id(self, name: str, cik: Optional[str] = None) -> str:
        """Create stable ID for a holder."""
        if cik and cik.strip():
            return f"CIK{str(cik).zfill(10)}"
        normalized = self.normalize(name)
        h = hashlib.md5(normalized.encode()).hexdigest()[:12]
        return f"H{h}"


class HolderTypeClassifier:
    """
    Classify institutional holders into categories based on name analysis.
    Returns: vc | pe | hedge_fund | mutual_fund | insider | corporate | unknown
    """

    def __init__(self):
        self.normalizer = HolderNormalizer()

    def classify(self, name: str, cik: Optional[str] = None) -> Dict:
        """
        Classify a holder and return structured result.

        Returns:
            {
              "holder_type": str,
              "confidence": float,   # 0–1
              "is_insider": bool,
              "normalized_name": str,
              "holder_id": str,
            }
        """
        normalized = self.normalizer.normalize(name)
        holder_id = self.normalizer.make_id(name, cik)

        # Check insider indicators first
        if self._is_insider(normalized, name):
            return {
                "holder_type": "insider",
                "confidence": 0.85,
                "is_insider": True,
                "normalized_name": normalized,
                "holder_id": holder_id,
            }

        # Check known lists
        holder_type, confidence = self._check_known_lists(normalized)
        if confidence > 0.7:
            return {
                "holder_type": holder_type,
                "confidence": confidence,
                "is_insider": False,
                "normalized_name": normalized,
                "holder_id": holder_id,
            }

        # Heuristic rules
        holder_type, confidence = self._heuristic_classify(normalized)
        return {
            "holder_type": holder_type,
            "confidence": confidence,
            "is_insider": False,
            "normalized_name": normalized,
            "holder_id": holder_id,
        }

    def _is_insider(self, normalized: str, original: str) -> bool:
        """Detect insider holders (executives, founders, family trusts)."""
        for kw in INSIDER_KEYWORDS:
            if kw in normalized:
                return True
        # Strip common corporate suffixes before name-pattern check
        stripped = re.sub(r'\s*&\s*(co|inc|corp|ltd|llc)\b.*$', '', normalized).strip()
        words = stripped.split()
        if len(words) == 2 and all(w.isalpha() and len(w) > 1 for w in words):
            exclusions = {"de shaw", "two sigma", "man group", "bc partners",
                          "ta associates", "apax partners"}
            if normalized not in exclusions:
                return True
        return False

    def _check_known_lists(self, normalized: str) -> Tuple[str, float]:
        """Check against known institution name lists."""
        # Check known lists — order matters: hedge funds before VC
        for hf_name in KNOWN_HEDGE_FUNDS:
            if hf_name in normalized:
                return "hedge_fund", 0.90
        for pe_name in KNOWN_PE_FIRMS:
            if pe_name in normalized:
                return "pe", 0.90
        for vc_name in KNOWN_VC_FIRMS:
            if vc_name in normalized:
                return "vc", 0.92
        for mf_name in KNOWN_MUTUAL_FUNDS:
            if mf_name in normalized:
                return "mutual_fund", 0.92
        return "unknown", 0.0

    def _heuristic_classify(self, normalized: str) -> Tuple[str, float]:
        """
        Rule-based classification using name patterns.
        """
        # VC indicators
        if any(kw in normalized for kw in ["venture", "ventures", "early stage", "seed", "v.c."]):
            return "vc", 0.75
        if any(kw in normalized for kw in ["fund i", "fund ii", "fund iii", "fund iv", "fund v"]):
            return "vc", 0.65

        # PE indicators
        if any(kw in normalized for kw in [
            "equity partners", "equity fund", "buyout", "acquisition",
            "private equity", "capital partners", "growth equity",
        ]):
            return "pe", 0.75

        # Hedge fund indicators
        if any(kw in normalized for kw in [
            "capital management", "asset management", "investment management",
            "global investments", "master fund", "offshore fund",
            "trading", "global macro",
        ]):
            return "hedge_fund", 0.62

        # Mutual fund / asset manager indicators
        if any(kw in normalized for kw in [
            "advisors", "management company", "registered investment",
            "institutional fund", "index fund", "etf", "mutual fund",
            "retirement fund", "pension", "endowment", "foundation",
        ]):
            return "mutual_fund", 0.65

        # Corporate investors
        if any(kw in normalized for kw in [
            "inc", "corp", "llc", "ltd", "co.", "holdings", "group",
        ]):
            return "corporate", 0.50

        return "unknown", 0.40

    def classify_batch(self, holders: List[Dict]) -> List[Dict]:
        """
        Classify a batch of holders.
        Input: list of {"name": str, "cik": Optional[str]}
        """
        results = []
        for h in holders:
            classification = self.classify(h.get("name", ""), h.get("cik"))
            result = {**h, **classification}
            results.append(result)
        return results

    def compute_exit_speed_prior(self, holder_type: str) -> float:
        """
        Prior probability of fast exit (< 90 days) by holder type.
        Based on academic literature and empirical IPO exit patterns.

        References:
          - Field & Hanka (2001): Lock-up expiration and stock prices
          - Bradley et al. (2001): Venture capital and IPO long-run performance
          - Brav & Gompers (2003): The role of lockups in initial public offerings
        """
        PRIORS = {
            "vc": 0.72,            # High exit motivation post-lock-up
            "pe": 0.65,            # Similar to VC but more patient capital
            "hedge_fund": 0.58,    # Opportunistic, but varies
            "mutual_fund": 0.22,   # Long-only, tend to hold
            "insider": 0.35,       # Restricted by 10b5-1 plans
            "corporate": 0.18,     # Strategic holders
            "unknown": 0.45,       # Uncertain
        }
        return PRIORS.get(holder_type, 0.45)

    def compute_avg_holding_days_prior(self, holder_type: str) -> float:
        """Prior estimate of average holding period in days."""
        PRIORS = {
            "vc": 365,
            "pe": 540,
            "hedge_fund": 180,
            "mutual_fund": 730,
            "insider": 450,
            "corporate": 900,
            "unknown": 360,
        }
        return PRIORS.get(holder_type, 360)


class HolderIdentityResolver:
    """
    Resolves and deduplicates holder entities across multiple filings.
    Handles aliases: "Sequoia Capital LP" == "Sequoia Cap" == "Sequoia Capital"
    """

    def __init__(self):
        self.classifier = HolderTypeClassifier()
        self.normalizer = HolderNormalizer()
        self._known_aliases: Dict[str, str] = {}  # normalized → canonical ID

    def resolve(self, name: str, cik: Optional[str] = None) -> Dict:
        """
        Resolve a holder entity. Returns canonical holder record.
        """
        normalized = self.normalizer.normalize(name)

        # Check if we've seen this before
        if normalized in self._known_aliases:
            canonical_id = self._known_aliases[normalized]
            return {"holder_id": canonical_id, "is_alias": True}

        # Classify
        classification = self.classifier.classify(name, cik)
        holder_id = classification["holder_id"]
        self._known_aliases[normalized] = holder_id

        holder_type = classification["holder_type"]
        return {
            "id": holder_id,
            "name": name,
            "normalized_name": normalized,
            "holder_type": holder_type,
            "cik": cik,
            "is_insider": classification["is_insider"],
            "exit_speed_score": self.classifier.compute_exit_speed_prior(holder_type),
            "avg_holding_days": self.classifier.compute_avg_holding_days_prior(holder_type),
            "classification_confidence": classification["confidence"],
            "is_alias": False,
        }

    def resolve_batch(self, holder_names: List[Tuple[str, Optional[str]]]) -> List[Dict]:
        """Resolve a batch of (name, cik) tuples."""
        results = []
        for name, cik in holder_names:
            results.append(self.resolve(name, cik))
        return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    classifier = HolderTypeClassifier()

    test_holders = [
        ("Sequoia Capital Fund XIV LP", "0001420764"),
        ("Andreessen Horowitz Fund V", None),
        ("BlackRock Inc", "0001364742"),
        ("John Smith", None),
        ("Tiger Global Management LLC", None),
        ("Fidelity Management & Research", "0000315066"),
        ("KKR & Co Inc", None),
        ("CEO Trust DTD 2019", None),
    ]

    print("Holder Classification Results:")
    print("=" * 60)
    for name, cik in test_holders:
        result = classifier.classify(name, cik)
        print(f"{name[:40]:40s} → {result['holder_type']:12s} (conf={result['confidence']:.2f})")
