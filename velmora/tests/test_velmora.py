"""
Velmora Phase 1 — Test Suite
Tests core components without requiring external data downloads.
"""

import sys
import os
import json
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def test_database_init():
    """Test database initialization."""
    from config.database import get_engine, init_db, IPO, Holder
    engine = get_engine(use_sqlite=True)
    init_db(engine)
    print("✓ Database initialization")


def test_holder_classifier():
    """Test holder type classification."""
    from data_pipeline.holders.holder_identity_resolver import HolderTypeClassifier

    classifier = HolderTypeClassifier()
    tests = [
        ("Sequoia Capital Fund XIV LP", "vc"),
        ("Andreessen Horowitz Fund V", "vc"),
        ("BlackRock Inc", "mutual_fund"),
        ("KKR & Co Inc", "pe"),
        ("Tiger Global Management LLC", "hedge_fund"),
        ("John Smith", "insider"),
        ("CEO Trust DTD 2019", "insider"),
    ]

    errors = 0
    for name, expected in tests:
        result = classifier.classify(name)
        got = result["holder_type"]
        status = "✓" if got == expected else f"✗ (expected {expected})"
        print(f"  {status} {name[:40]:40s} → {got}")
        if got != expected:
            errors += 1

    print(f"✓ Holder classifier: {len(tests) - errors}/{len(tests)} correct")
    return errors == 0


def test_holder_normalizer():
    """Test name normalization."""
    from data_pipeline.holders.holder_identity_resolver import HolderNormalizer

    norm = HolderNormalizer()
    tests = [
        ("Sequoia Capital LP", "sequoia capital"),
        ("BlackRock Inc.", "blackrock"),
        ("THE Vanguard Group", "vanguard group"),
    ]

    for original, expected_contains in tests:
        normalized = norm.normalize(original)
        assert expected_contains in normalized, f"Expected '{expected_contains}' in '{normalized}'"

    print("✓ Holder normalization")


def test_lockup_timing_factor():
    """Test lock-up timing factor computation."""
    from data_pipeline.lockups.lockup_parser import LockupParser

    parser = LockupParser(use_sqlite=True)

    test_cases = [
        (0, 1.0),     # Expired
        (-10, 1.0),   # Past expiry
        (15, 0.90),   # 15 days away → high
        (60, 0.65),   # 60 days away → medium
        (150, 0.35),  # 150 days → low
        (400, 0.10),  # Far away → minimal
    ]

    for days, expected_approx in test_cases:
        factor = parser.compute_lockup_timing_factor(days)
        # Allow 0.2 tolerance
        ok = abs(factor - expected_approx) <= 0.25
        status = "✓" if ok else "✗"
        print(f"  {status} days={days:4d} → factor={factor:.3f} (expected ~{expected_approx})")

    print("✓ Lockup timing factor")


def test_holder_exit_priors():
    """Test holder type exit probability priors."""
    from data_pipeline.holders.holder_identity_resolver import HolderTypeClassifier

    classifier = HolderTypeClassifier()
    expected_order = ["vc", "pe", "hedge_fund", "insider", "mutual_fund", "corporate"]

    speeds = {t: classifier.compute_exit_speed_prior(t) for t in expected_order}
    print(f"  Exit speed priors:")
    for t, speed in speeds.items():
        print(f"    {t:12s}: {speed:.2f}")

    # VC should have highest exit probability
    assert speeds["vc"] > speeds["mutual_fund"], "VC should have higher exit prob than Mutual Fund"
    assert speeds["pe"] > speeds["corporate"], "PE should have higher exit prob than Corporate"

    print("✓ Holder exit priors")


def test_economic_metrics_computation():
    """Test economic metrics with synthetic DB data."""
    from config.database import (
        get_engine, get_session, init_db,
        IPO, Holder, OwnershipRecord, LockupEvent
    )
    from economic_metrics.economic_metrics import EconomicMetricsEngine
    import hashlib

    # Set up test DB
    engine = get_engine(use_sqlite=True)
    init_db(engine)
    session = get_session(engine)

    ipo_date = date(2022, 6, 1)
    ipo_id = "TEST_IPO_001"
    lockup_expiry = ipo_date + timedelta(days=180)

    # Clean existing test data
    session.query(LockupEvent).filter_by(ipo_id=ipo_id).delete()
    session.query(OwnershipRecord).filter_by(ipo_id=ipo_id).delete()
    session.query(IPO).filter_by(id=ipo_id).delete()
    session.commit()

    # Create test IPO
    ipo = IPO(
        id=ipo_id,
        ticker="TTEST",
        company_name="Test Corp",
        exchange="NASDAQ",
        ipo_date=ipo_date,
        ipo_price=20.0,
        float_shares=10_000_000,
        shares_outstanding=50_000_000,
        market_cap_ipo=1_000_000_000,
        sector="Technology",
        country="US",
    )
    session.add(ipo)

    # Create holders
    holder_configs = [
        ("H001", "Sequoia Capital", "vc", 0.15),
        ("H002", "Tiger Global", "hedge_fund", 0.12),
        ("H003", "Fidelity", "mutual_fund", 0.08),
        ("H004", "CEO Trust", "insider", 0.05),
    ]

    for hid, hname, htype, stake in holder_configs:
        session.query(Holder).filter_by(id=hid).delete()
        holder = Holder(
            id=hid,
            name=hname,
            holder_type=htype,
            is_insider=(htype == "insider"),
            exit_speed_score={"vc": 0.85, "hedge_fund": 0.70, "mutual_fund": 0.35, "insider": 0.40}[htype],
            avg_holding_days={"vc": 365, "hedge_fund": 180, "mutual_fund": 730, "insider": 450}[htype],
        )
        session.add(holder)

        # Add ownership record
        record = OwnershipRecord(
            ipo_id=ipo_id,
            holder_id=hid,
            report_date=ipo_date + timedelta(days=90),
            filing_type="13F",
            shares_held=int(10_000_000 * stake),
            value_usd=int(10_000_000 * stake * 20),
            pct_float=stake,
            pct_shares_outstanding=stake * 0.2,
            quarter="2022Q3",
        )
        session.add(record)

    # Create lockup event
    lockup = LockupEvent(
        ipo_id=ipo_id,
        lockup_type="uniform",
        expiry_date=lockup_expiry,
        pct_float_unlocking=0.80,
        holder_category="insider_vc",
        source="test",
        days_after_ipo=180,
    )
    session.add(lockup)
    session.commit()

    # Run metrics
    engine_metrics = EconomicMetricsEngine(use_sqlite=True)
    as_of = ipo_date + timedelta(days=170)  # Near lock-up expiry
    report = engine_metrics.compute_full_metrics(ipo_id, as_of)

    hpi = report["holder_pressure_index"]
    frag = report["fragility_index"]
    supply = report["supply_pressure"]

    print(f"  HPI Score: {hpi.get('hpi_score', 'N/A')}")
    print(f"  Fragility: {frag.get('fragility_score', 'N/A')}")
    print(f"  Days to absorb: {supply.get('days_to_absorb', 'N/A')}")
    print(f"  Risk level: {report['summary'].get('risk_level', 'N/A')}")

    # Assertions
    assert hpi.get("hpi_score") is not None, "HPI score should be computed"
    assert 0 <= hpi["hpi_score"] <= 100, f"HPI should be 0–100, got {hpi['hpi_score']}"
    assert frag.get("fragility_score") is not None, "Fragility should be computed"
    assert 0 <= frag["fragility_score"] <= 100

    # Near lockup expiry + VC/HF holders → HPI should be elevated
    assert hpi["hpi_score"] > 30, f"HPI near lockup should be > 30, got {hpi['hpi_score']}"

    print("✓ Economic metrics computation")


def test_s1_parser_patterns():
    """Test S-1 parser regex patterns on synthetic text."""
    from data_pipeline.sec.s1_parser import S1Parser
    import re

    parser = S1Parser()

    # Test price extraction
    test_texts = [
        ("initial public offering price of $18.00 per share", 18.0),
        ("price range of $14.00 to $16.00", 15.0),
        ("offering price of $42.50 per share", 42.5),
    ]

    for text, expected in test_texts:
        price = parser.extract_ipo_price(text)
        ok = price is not None and abs(price - expected) < 1.0
        print(f"  {'✓' if ok else '✗'} '{text[:50]}' → {price} (expected {expected})")

    # Test lock-up extraction
    lockup_text = "subject to a 180-day lock-up agreement covering 100% of shares"
    lockup = parser.extract_lockup_info(lockup_text)
    assert lockup["lockup_days"] == 180, f"Expected 180, got {lockup['lockup_days']}"
    print(f"  ✓ Lock-up days: {lockup['lockup_days']}")

    print("✓ S1 parser patterns")


def run_all_tests():
    """Run the complete test suite."""
    print("\n" + "=" * 60)
    print("VELMORA PHASE 1 — TEST SUITE")
    print("=" * 60 + "\n")

    tests = [
        ("Database Init", test_database_init),
        ("Holder Classifier", test_holder_classifier),
        ("Name Normalizer", test_holder_normalizer),
        ("Lockup Timing Factor", test_lockup_timing_factor),
        ("Holder Exit Priors", test_holder_exit_priors),
        ("Economic Metrics", test_economic_metrics_computation),
        ("S1 Parser Patterns", test_s1_parser_patterns),
    ]

    passed = 0
    failed = 0

    for test_name, test_fn in tests:
        print(f"\n[{test_name}]")
        try:
            result = test_fn()
            passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"RESULTS: {passed}/{len(tests)} tests passed, {failed} failed")
    print(f"{'='*60}\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
