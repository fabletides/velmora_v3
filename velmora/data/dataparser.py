"""
Velmora IPO — Synthetic Institutional Holder Simulation  v4
============================================================
Critical fix over v3: removed all leakage sources.

ROOT CAUSE (v3 bug):
  exit_flag = (total_pressure > threshold)
  AND total_pressure, avg_exit_probability, pressure_* were in features
  → model learned identity function → AUC 1.000

FIXES APPLIED:
  [I]  Target redefined: future_return simulation
       total_pressure → selling_volume → price_impact → future_return
       exit_flag = (future_return < -threshold)
       Now total_pressure is PREDICTIVE but not EQUAL to the label.

  [J]  Partial observability: all pressure_* and avg_exit_probability
       are DROPPED from output. Only noisy macro proxies are kept.
       Model must infer hidden structure from observable IPO fundamentals
       and macro conditions — like a real alpha signal.

  [K]  total_pressure and exit_intensity moved to _hidden_ namespace,
       still used in target generation but never written to CSV.

  [L]  Observable feature set is clean:
       original IPO fundamentals + macro + noisy proxies + num_holders
       (num_holders is observable; concentration_index is borderline but kept
        as it reflects publicly disclosed 13F-like data)

Author : Velmora Quant Lab
Python : 3.9+
Deps   : pandas, numpy, scipy
"""

import numpy as np
import pandas as pd
from scipy.special import expit
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# 0.  GLOBAL CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
SEED = 42
rng  = np.random.default_rng(SEED)

INPUT_PATH  = r"C:\Users\iblam\Downloads\velmora_v3\velmora\data\Velmora.csv"
OUTPUT_PATH = r"C:\Users\iblam\Downloads\velmora_v3\velmora\data\Velmora_Synthetic_Dataset.csv"

HOLDER_TYPE_WEIGHTS = {
    "hedge_fund":  0.25,
    "mutual_fund": 0.25,
    "long_only":   0.20,
    "insider":     0.15,
    "vc_pe":       0.15,
}
HOLDER_TYPES = list(HOLDER_TYPE_WEIGHTS.keys())
HOLDER_PROBS = list(HOLDER_TYPE_WEIGHTS.values())

N_HOLDERS_LAMBDA  = 10
N_MIN, N_MAX      = 5, 20
LOCKUP_PROXY_DAYS = 180
TARGET_CLASS1_FRAC = 0.40   # realistic minority class

# ── Market impact model parameters ────────────────────────────────────────────
# Kyle lambda proxy: selling pressure → price impact
KYLE_LAMBDA_MEAN  = 0.30    # mean price impact per unit of normalised pressure
KYLE_LAMBDA_STD   = 0.10    # cross-IPO heterogeneity in liquidity
# Future return drift (unrelated to selling) — idiosyncratic alpha/beta
RETURN_NOISE_STD  = 0.15    # idiosyncratic return vol over 90 days
# Exit flag threshold: stock dropped more than X% in 90 days
RETURN_THRESHOLD  = -0.10   # -10%

# ──────────────────────────────────────────────────────────────────────────────
# [F]  MACRO REGIME
# ──────────────────────────────────────────────────────────────────────────────
REGIMES = {
    "bull":   {"p": 0.60, "macro_scale": 0.6, "latent_scale": 1.3},
    "bear":   {"p": 0.30, "macro_scale": 1.0, "latent_scale": 1.0},
    "crisis": {"p": 0.10, "macro_scale": 1.6, "latent_scale": 0.7},
}
REGIME_NAMES = list(REGIMES.keys())
REGIME_PROBS = [REGIMES[r]["p"] for r in REGIME_NAMES]

# ──────────────────────────────────────────────────────────────────────────────
# [E]  STOCHASTIC COEFFICIENT PRIORS
# ──────────────────────────────────────────────────────────────────────────────
BETA_PRIORS = {
    #              sp_draw       vix          yld_crv      cr_sprd      fed_r        infl         unemp        vix_tr       yld_dlt      lockup       intercept
    "hedge_fund":  [(2.0,1.2), (0.04,0.02), (-0.6,0.4), (0.4,0.3),  (0.2,0.2),  (0.5,0.5),  (0.1,0.2),  (0.3,0.2),  (0.1,0.1),  (0.0,0.0),  (-0.4,0.4)],
    "mutual_fund": [(0.5,0.4), (0.01,0.01), (-0.5,0.3), (0.2,0.2),  (0.8,0.4),  (1.5,0.7),  (0.6,0.3),  (0.1,0.1),  (0.2,0.1),  (0.0,0.0),  (-1.0,0.4)],
    "long_only":   [(0.3,0.3), (0.01,0.01), (-0.1,0.2), (0.1,0.1),  (0.1,0.1),  (0.2,0.2),  (0.1,0.1),  (0.0,0.1),  (0.0,0.1),  (0.0,0.0),  (-2.2,0.4)],
    "insider":     [(0.3,0.3), (0.01,0.01), (-0.1,0.1), (0.1,0.1),  (0.1,0.1),  (0.1,0.1),  (0.1,0.1),  (0.0,0.1),  (0.0,0.1),  (1.8,0.6),  (-1.5,0.4)],
    "vc_pe":       [(0.2,0.3), (0.01,0.01), (-0.1,0.1), (0.5,0.3),  (0.3,0.2),  (0.2,0.2),  (0.1,0.1),  (0.0,0.1),  (0.0,0.1),  (2.2,0.7),  (-1.2,0.4)],
}

def draw_betas(holder_type: str, regime: str) -> np.ndarray:
    priors = BETA_PRIORS[holder_type]
    betas  = np.array([rng.normal(mu, sigma) for mu, sigma in priors])
    betas[:9] *= REGIMES[regime]["macro_scale"]
    return betas

def build_feature_vector(
    sp500_return_30d: float, vix: float, yield_curve: float,
    credit_spread: float, fed_rate: float, inflation_yoy: float,
    unemployment_rate: float, vix_trend: float, yield_curve_delta: float,
    lockup_factor: float,
) -> np.ndarray:
    return np.array([
        max(-sp500_return_30d, 0), vix, yield_curve, credit_spread,
        fed_rate, inflation_yoy, unemployment_rate, vix_trend,
        yield_curve_delta, lockup_factor, 1.0,
    ])


# ──────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────
def load_and_validate(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["ipo_date"] = pd.to_datetime(df["ipo_date"], errors="coerce")
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    if "yield_curve" not in df.columns:
        df["yield_curve"] = df["treasury_10y"] - df["treasury_2y"]
    if "credit_spread" not in df.columns:
        df["credit_spread"] = 1.5
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  LATENT FACTORS  (hidden — never written to CSV)
# ──────────────────────────────────────────────────────────────────────────────
def generate_ipo_latent_factors(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "_latent_quality":          rng.normal(0.0, 1.0, size=n),
        "_market_sentiment_hidden": rng.normal(0.0, 1.0, size=n),
        "_flow_pressure_hidden":    rng.normal(0.0, 0.8, size=n),
    })


# ──────────────────────────────────────────────────────────────────────────────
# 3.  HOLDER GENERATION
# ──────────────────────────────────────────────────────────────────────────────
def generate_holders_for_ipo(ipo_row: pd.Series, ipo_idx: int) -> pd.DataFrame:
    n_holders    = int(np.clip(rng.poisson(N_HOLDERS_LAMBDA), N_MIN, N_MAX))
    holder_types = rng.choice(HOLDER_TYPES, size=n_holders, p=HOLDER_PROBS)
    so           = max(float(ipo_row.get("shares_outstanding", 1e6)), 1.0)
    fractions    = rng.dirichlet(np.ones(n_holders))
    shares_raw   = fractions * so * rng.uniform(0.30, 0.80)

    delay_means = {"hedge_fund": 10, "mutual_fund": 25,
                   "long_only":  20, "insider":     60, "vc_pe": 45}
    entry_delays = np.array([
        int(rng.exponential(delay_means[t])) for t in holder_types
    ]).clip(0, 90)
    regimes = rng.choice(REGIME_NAMES, size=n_holders, p=REGIME_PROBS)

    return pd.DataFrame({
        "ipo_idx":     ipo_idx,
        "cik":         ipo_row["cik"],
        "holder_id":   [f"{ipo_idx}_H{i:03d}" for i in range(n_holders)],
        "holder_type": holder_types,
        "shares_held": shares_raw.round(0).astype(int),
        "entry_delay": entry_delays,
        "regime":      regimes,
    })


# ──────────────────────────────────────────────────────────────────────────────
# 4.  EXIT PROBABILITY MODEL
# ──────────────────────────────────────────────────────────────────────────────
def compute_exit_probability(
    holder_type: str, regime: str, time_since_ipo: float,
    sp500_return_30d: float, vix: float, yield_curve: float,
    credit_spread: float, fed_rate: float, inflation_yoy: float,
    unemployment_rate: float, vix_trend: float, yield_curve_delta: float,
    latent_quality: float, market_sentiment_hidden: float, flow_pressure_hidden: float,
) -> float:
    lockup_factor = max(time_since_ipo - LOCKUP_PROXY_DAYS, 0) / 90.0
    betas    = draw_betas(holder_type, regime)
    features = build_feature_vector(
        sp500_return_30d, vix, yield_curve, credit_spread, fed_rate,
        inflation_yoy, unemployment_rate, vix_trend, yield_curve_delta, lockup_factor,
    )
    macro_score  = float(np.dot(betas, features)) * 0.35
    latent_scale = REGIMES[regime]["latent_scale"]
    latent_score = latent_scale * (
        -0.55 * latent_quality
        + 0.50 * market_sentiment_hidden
        + 0.35 * flow_pressure_hidden
    )
    holder_noise = rng.normal(0.0, 0.55)
    score = macro_score + latent_score + holder_noise
    return float(expit(float(np.clip(score, -8.0, 8.0))))


# ──────────────────────────────────────────────────────────────────────────────
# 5.  PRESSURE AGGREGATION  (internal — not written to output)
# ──────────────────────────────────────────────────────────────────────────────
def herfindahl_index(shares_array: np.ndarray) -> float:
    total = shares_array.sum()
    if total <= 0:
        return 0.0
    fracs = shares_array / total
    n = len(fracs)
    hhi = float((fracs ** 2).sum())
    return (hhi - 1 / n) / (1 - 1 / n) if n > 1 else 1.0


def compute_ipo_pressure(holders_df: pd.DataFrame, so: float, ipo_noise: float) -> dict:
    """
    Returns aggregated pressure metrics.
    ⚠️  Only num_holders and concentration_index go to output CSV.
        total_pressure and avg_exit_probability are used internally for
        target generation only (Option B fix).
    """
    h = holders_df.copy()
    h["expected_sell"] = h["shares_held"] * h["p_exit"]
    raw_pressure = h["expected_sell"].sum() / max(so, 1.0)
    total_pressure = float(np.clip(raw_pressure * (1.0 + ipo_noise), 0.0, 1.0))
    return {
        "_total_pressure":      total_pressure,                          # HIDDEN
        "_avg_exit_prob":       float(h["p_exit"].mean()),               # HIDDEN
        "num_holders":          len(h),                                  # observable (13F proxy)
        "concentration_index":  herfindahl_index(h["shares_held"].values),  # observable
    }


# ──────────────────────────────────────────────────────────────────────────────
# [I]  FUTURE RETURN SIMULATION  (Option B)
#
#  Chain:  total_pressure  →  selling_volume  →  price_impact  →  future_return
#
#  Intuition:
#    - High selling pressure increases realised volume
#    - Market absorbs that volume at a cost (Kyle lambda / Amihud illiquidity)
#    - Price impact is uncertain: same pressure → different outcomes depending
#      on liquidity, market regime, and random demand-side flow
#    - future_return also has an idiosyncratic alpha component (unrelated to pressure)
#
#  This means total_pressure is SIGNAL but not LABEL:
#    high pressure → likely negative return, but not guaranteed
#    AUC ceiling for a perfect pressure model ≈ 0.75–0.82 (realistic)
# ──────────────────────────────────────────────────────────────────────────────
def simulate_future_return(
    total_pressure:    float,
    sp500_return_30d:  float,   # market beta component
    log_assets:        float,   # liquidity proxy (larger firms → less impact)
    latent_quality:    float,   # firm quality alpha (hidden from model)
) -> float:
    """
    future_return_90d = market_component
                      + price_impact_component   (driven by pressure)
                      + idiosyncratic_alpha       (partially hidden)
                      + random_noise

    The model observes macro and some IPO fundamentals.
    It does NOT observe latent_quality → imperfect prediction is structurally enforced.
    """
    # Market beta: IPO stocks have high beta to broad market
    market_component = rng.normal(1.4, 0.3) * sp500_return_30d

    # Price impact: Kyle lambda drawn per-IPO, modulated by firm size
    # Larger firms (high log_assets) are more liquid → lower impact
    size_discount = np.clip((log_assets - 15.0) / 10.0, 0.0, 1.0)  # normalise
    kyle_lambda   = max(rng.normal(KYLE_LAMBDA_MEAN, KYLE_LAMBDA_STD), 0.0)
    kyle_lambda  *= (1.0 - 0.5 * size_discount)                      # illiquidity penalty
    price_impact  = -kyle_lambda * total_pressure                     # selling → negative

    # Idiosyncratic alpha: firm quality matters, but model can't see it
    alpha = 0.4 * latent_quality + rng.normal(0.0, RETURN_NOISE_STD)

    return market_component + price_impact + alpha


# ──────────────────────────────────────────────────────────────────────────────
# [H]  MEASUREMENT NOISE (observable, written to CSV)
# ──────────────────────────────────────────────────────────────────────────────
def add_measurement_noise(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    df["vix_noisy"]          = df["vix"]              + rng.normal(0.0, 0.5,   size=n)
    df["sp500_return_noisy"] = df["sp500_return_30d"]  + rng.normal(0.0, 0.003, size=n)
    df["inflation_noisy"]    = df["inflation_yoy"]     + rng.normal(0.0, 0.002, size=n)
    df["unemployment_noisy"] = df["unemployment_rate"] + rng.normal(0.0, 0.1,   size=n)
    df["yield_curve_noisy"]  = df["yield_curve"]       + rng.normal(0.0, 0.02,  size=n)
    df["fed_rate_noisy"]     = df["fed_rate"]           + rng.normal(0.0, 0.01,  size=n)
    # 5% stale feed on VIX
    df.loc[rng.random(size=n) < 0.05, "vix_noisy"] = np.nan
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 7.  MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────
def run_pipeline(input_path: str, output_path: str) -> pd.DataFrame:

    print("[1/7]  Loading dataset …")
    df = load_and_validate(input_path)
    print(f"       {len(df):,} IPOs loaded.")

    reference_date       = df["ipo_date"].max()
    df["time_since_ipo"] = (reference_date - df["ipo_date"]).dt.days.clip(lower=0)

    print("[2/7]  Generating hidden latent factors …")
    latent_df = generate_ipo_latent_factors(len(df))
    for col in latent_df.columns:
        df[col] = latent_df[col].values

    print("[3/7]  Generating synthetic holders …")
    all_holders = [generate_holders_for_ipo(row, idx) for idx, row in df.iterrows()]
    holders_df  = pd.concat(all_holders, ignore_index=True)
    print(f"       {len(holders_df):,} holders across {len(df):,} IPOs.")

    print("[4/7]  Merging macro + latent onto holders …")
    macro_cols = [
        "sp500_return_30d", "vix", "yield_curve", "credit_spread",
        "fed_rate", "inflation_yoy", "unemployment_rate",
        "vix_trend", "yield_curve_delta", "time_since_ipo",
        "_latent_quality", "_market_sentiment_hidden", "_flow_pressure_hidden",
    ]
    holders_rich = holders_df.merge(
        df[["cik"] + macro_cols].drop_duplicates("cik"),
        on="cik", how="left"
    ).fillna(0)

    print("[5/7]  Computing stochastic exit probabilities …")
    def _exit_prob(r: pd.Series) -> float:
        return compute_exit_probability(
            holder_type=r["holder_type"], regime=r["regime"],
            time_since_ipo=float(r["time_since_ipo"]),
            sp500_return_30d=float(r["sp500_return_30d"]),
            vix=float(r["vix"]), yield_curve=float(r["yield_curve"]),
            credit_spread=float(r["credit_spread"]), fed_rate=float(r["fed_rate"]),
            inflation_yoy=float(r["inflation_yoy"]),
            unemployment_rate=float(r["unemployment_rate"]),
            vix_trend=float(r["vix_trend"]),
            yield_curve_delta=float(r["yield_curve_delta"]),
            latent_quality=float(r["_latent_quality"]),
            market_sentiment_hidden=float(r["_market_sentiment_hidden"]),
            flow_pressure_hidden=float(r["_flow_pressure_hidden"]),
        )
    holders_rich["p_exit"] = holders_rich.apply(_exit_prob, axis=1)
    print(f"       p_exit  mean={holders_rich['p_exit'].mean():.4f}  "
          f"std={holders_rich['p_exit'].std():.4f}")

    print("[6/7]  Aggregating pressure + simulating future returns …")
    ipo_noises = rng.normal(0.0, 0.1, size=len(df))
    so_arr     = df["shares_outstanding"].values

    pressure_records   = []
    future_returns     = []

    for idx, row in df.iterrows():
        sub = holders_rich[holders_rich["ipo_idx"] == idx]
        if sub.empty:
            pressure_records.append({
                "_total_pressure": 0.0, "_avg_exit_prob": 0.5,
                "num_holders": 0, "concentration_index": 0.0,
            })
            future_returns.append(0.0)
            continue

        pr = compute_ipo_pressure(sub, float(so_arr[idx]), ipo_noises[idx])
        pressure_records.append(pr)

        # [I] Simulate future return using hidden pressure + hidden latent quality
        fr = simulate_future_return(
            total_pressure   = pr["_total_pressure"],
            sp500_return_30d = float(row["sp500_return_30d"]),
            log_assets       = float(row.get("log_assets", 18.0)),
            latent_quality   = float(row["_latent_quality"]),
        )
        future_returns.append(fr)

    pressure_df = pd.DataFrame(pressure_records)

    print("[7/7]  Building final ML-ready dataset …")

    # Drop all hidden columns from df before assembling output
    hidden_cols = [c for c in df.columns if c.startswith("_")]
    df_clean    = df.drop(columns=hidden_cols)

    df_out = pd.concat([df_clean.reset_index(drop=True), pressure_df], axis=1)

    # Compute target arrays independently — never added to df_out as features
    future_return_arr  = np.array(future_returns)
    exit_flag_arr      = (future_return_arr < RETURN_THRESHOLD).astype(int)
    exit_intensity_arr = np.clip(-future_return_arr, 0, None)

    # Drop all hidden _ columns from feature frame
    hidden_out = [c for c in df_out.columns if c.startswith("_")]
    df_out = df_out.drop(columns=hidden_out)

    # [H] Add measurement noise — these are observable, safe as features
    df_out = add_measurement_noise(df_out)

    # ── Hard leakage guard: targets must NOT exist as features ───────────────
    BANNED = [
        "future_return_90d", "exit_intensity",
        "total_pressure", "_total_pressure",
        "avg_exit_probability", "_avg_exit_prob",
        "pressure_hedge_fund", "pressure_vc_pe",
        "pressure_mutual_fund", "pressure_long_only", "pressure_insider",
    ]
    leaked = [c for c in BANNED if c in df_out.columns]
    assert not leaked, f"Leaked columns still in feature frame: {leaked}"

    # ── Append targets as LAST columns (features | targets convention) ────────
    df_out["future_return_90d"]   = future_return_arr    # regression
    df_out["exit_intensity"]      = exit_intensity_arr   # regression (loss magnitude)
    df_out["exit_flag_synthetic"] = exit_flag_arr        # classification

    df_out.to_csv(output_path, index=False)

    # ── Diagnostics ───────────────────────────────────────────────────────────
    # Identify feature columns = everything before the 3 target columns
    target_cols   = ["future_return_90d", "exit_intensity", "exit_flag_synthetic"]
    feature_cols  = [c for c in df_out.columns if c not in target_cols]

    print(f"\n✅  Saved → {output_path}")
    print(f"   Shape: {df_out.shape[0]:,} rows × {df_out.shape[1]} columns")
    print(f"   Feature columns : {len(feature_cols)}")
    print(f"   Target  columns : {len(target_cols)}")

    print(f"\n── Target distribution ──────────────────────────────────────────")
    vc  = df_out["exit_flag_synthetic"].value_counts()
    pct = df_out["exit_flag_synthetic"].value_counts(normalize=True).mul(100).round(1)
    print(pd.concat([vc, pct.rename("pct%")], axis=1).to_string())

    print(f"\n── future_return_90d stats ──────────────────────────────────────")
    print(df_out["future_return_90d"].describe().round(4).to_string())

    print(f"\n── Output columns ───────────────────────────────────────────────")
    print("  Features (observable):")
    non_target = [c for c in df_out.columns
                  if c not in ("exit_flag_synthetic", "exit_intensity",
                               "future_return_90d")]
    for c in non_target:
        print(f"    {c}")
    print("  Targets:")
    for c in ("exit_flag_synthetic", "exit_intensity", "future_return_90d"):
        print(f"    {c}")

    print(f"\n── Leakage check ────────────────────────────────────────────────")
    banned = ["total_pressure", "avg_exit_probability", "_total_pressure",
              "_avg_exit_prob", "pressure_hedge_fund", "pressure_vc_pe",
              "pressure_mutual_fund", "pressure_long_only", "pressure_insider"]
    leaked_found = [c for c in banned if c in df_out.columns]
    if leaked_found:
        print(f"  ❌ LEAKED columns found: {leaked_found}")
    else:
        print(f"  ✅ No leaked columns in output.")

    return df_out


# ──────────────────────────────────────────────────────────────────────────────
# 8.  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run_pipeline(INPUT_PATH, OUTPUT_PATH)