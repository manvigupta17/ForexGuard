"""
ForexGuard — shared helpers used by BOTH train_models.py (Phase 3) and main.py (Phase 4).

Keeping these in one module guarantees that training-time and serving-time
behaviour cannot drift apart:

  * add_derived_features()   — the 7 derived statistical features appended to the
                               scaled feature matrix before IF / LOF see it.
  * compute_tier_thresholds() — calibrated-probability alert tier thresholds
                               (+ IQR distribution diagnostics).
  * assign_tier()             — score → CRITICAL / HIGH / MEDIUM / LOW.
  * rule_based_summary()      — deterministic compliance narrative used when the
                               Groq LLM is unavailable.
  * is_valid_summary()        — filters out cached LLM error strings.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# DERIVED FEATURES
# ══════════════════════════════════════════════════════════════════════════════

DERIVED_FEATURE_NAMES = [
    "moving_avg_volume_7d", "moving_avg_volume_30d", "std_volume_7d",
    "ratio_short_long", "z_score_volume", "rolling_std_login", "delta_volume",
]


def add_derived_features(X: np.ndarray, feat_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Append 7 derived statistical features to an already-scaled feature matrix.

    Inputs are RobustScaler-scaled values (median 0, IQR 1), so denominators use
    |x| + 1.0 — one IQR unit — instead of a tiny epsilon. The previous epsilon
    (1e-9) made ratio/delta features explode to ~1e9 whenever the 30-day z-score
    was at the population median, which dominated IF splits and SHAP output.
    """
    col = {name: i for i, name in enumerate(feat_names)}

    def get(name: str) -> np.ndarray:
        return X[:, col[name]] if name in col else np.zeros(X.shape[0])

    vol_7d  = get("rolling_7d_volume_zscore")
    vol_30d = get("rolling_30d_volume_zscore")
    vol_pop = get("volume_pop_zscore")
    login_z = get("rolling_7d_login_count_zscore")

    denom = np.abs(vol_30d) + 1.0
    derived = np.column_stack([
        vol_7d,                         # moving_avg_volume_7d  (z-normalised proxy)
        vol_30d,                        # moving_avg_volume_30d
        np.abs(vol_7d - vol_30d),       # std_volume_7d         (short/long spread)
        (vol_7d + 1.0) / denom,         # ratio_short_long
        vol_pop,                        # z_score_volume
        np.abs(login_z),                # rolling_std_login
        (vol_7d - vol_30d) / denom,     # delta_volume          (rate of change)
    ])
    return np.hstack([X, derived]), list(feat_names) + DERIVED_FEATURE_NAMES


# ══════════════════════════════════════════════════════════════════════════════
# ALERT TIERS — calibrated probability
# ══════════════════════════════════════════════════════════════════════════════

# Calibrated-probability tiers. calibrated_score is a Platt-calibrated
# probability that the user is anomalous, so the tiers read directly as
# "the model estimates ≥ 70% / 50% / 30% probability of anomalous behaviour".
TIER_PROBABILITIES = {"CRITICAL": 0.70, "HIGH": 0.50, "MEDIUM": 0.30}


def compute_tier_thresholds(scores) -> Dict[str, float]:
    """
    Alert tiers on the calibrated probability:
      CRITICAL ≥ 0.70   HIGH ≥ 0.50   MEDIUM ≥ 0.30   LOW otherwise.

    Why not Tukey fences (Q75 + k·IQR)? Fences assume a concentrated bulk with
    an outlying tail. An honestly calibrated probability from a model with
    AUC ≈ 0.75 and a 27% base rate is broad, so the outer fence lands above
    1.0 and nobody is ever CRITICAL. The IQR statistics are still returned as
    distribution diagnostics.
    """
    s = np.asarray(scores, dtype=float)
    s = s[~np.isnan(s)]
    q25, q50, q75 = (float(np.percentile(s, p)) for p in (25, 50, 75))
    iqr = q75 - q25
    return {**TIER_PROBABILITIES,
            "q25": q25, "q50": q50, "q75": q75, "iqr": iqr,
            "tukey_inner_fence": q75 + 1.5 * iqr, "tukey_outer_fence": q75 + 3.0 * iqr}


def assign_tier(score: float, th: Dict[str, float]) -> str:
    if score >= th["CRITICAL"]: return "CRITICAL"
    if score >= th["HIGH"]:     return "HIGH"
    if score >= th["MEDIUM"]:   return "MEDIUM"
    return "LOW"


# ══════════════════════════════════════════════════════════════════════════════
# NARRATIVES
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_DESCRIPTIONS = {
    "login_failure_rate":          "an elevated share of failed login attempts",
    "login_failed_count":          "a high number of failed logins",
    "brute_force_max_burst":       "bursts of failed logins within 10-minute windows (possible brute-force)",
    "unique_ip_count":             "logins from an unusually large number of IP addresses",
    "ip_entropy":                  "highly dispersed IP usage (possible IP hopping)",
    "multi_ip_day_count":          "multiple IP addresses used on the same day",
    "offhours_login_ratio":        "a high proportion of off-hours (00:00–05:00) logins",
    "offhours_login_count":        "repeated off-hours logins",
    "geo_impossible_login_count":  "logins from different continents within two hours (geo-impossible travel)",
    "unique_device_count":         "an unusually large number of devices",
    "small_deposit_ratio":         "a pattern of small deposits below the structuring threshold",
    "small_deposit_count":         "many small deposits (possible structuring)",
    "deposit_amount_std":          "atypical variability in deposit amounts",
    "deposit_amount_cv":           "irregular deposit sizing",
    "total_deposits":              "deposit volume that deviates from the population",
    "total_withdrawals":           "withdrawal volume that deviates from the population",
    "deposit_withdrawal_ratio":    "an unusual balance between deposits and withdrawals",
    "dormant_withdrawal_flag":     "a large withdrawal following a dormant period",
    "deposit_to_withdrawal_min_h": "funds withdrawn very shortly after being deposited",
    "deposit_to_withdrawal_mean_h":"a short average deposit-to-withdrawal cycle",
    "has_dep_with_cycle":          "repeated deposit-then-withdraw cycles",
    "kyc_before_withdrawal_flag":  "KYC/account changes shortly before a withdrawal",
    "bonus_abuse_flag":            "deposit → minimal trading → withdrawal (bonus-abuse pattern)",
    "volume_spike_ratio":          "a trade-volume spike far above the user's own baseline",
    "max_volume":                  "an outsized single trade",
    "mean_volume":                 "trade sizes well above the population norm",
    "std_volume":                  "highly erratic trade sizes",
    "latency_arb_ratio":           "a high share of very short, profitable trades (latency-arbitrage pattern)",
    "latency_arb_trade_count":     "many sub-30-second profitable trades (latency-arbitrage pattern)",
    "min_trade_duration_s":        "extremely short trade holding times",
    "mean_trade_duration_s":       "atypical trade holding times",
    "pnl_sharpe":                  "unusually consistent profitability",
    "win_rate":                    "an abnormally high win rate",
    "pnl_std":                     "atypical PnL volatility",
    "total_pnl":                   "PnL that deviates from the population",
    "instrument_gini":             "trading concentrated in a single instrument",
    "top_instrument_ratio":        "heavy concentration in one instrument",
    "direction_imbalance":         "one-sided (buy- or sell-only) trading",
    "news_window_trade_ratio":     "trading clustered around news-event windows",
    "bot_speed_ratio":             "sub-human page-navigation speed (bot-like sessions)",
    "bot_speed_pageview_count":    "many bot-speed page views",
    "event_bigram_entropy":        "repetitive, script-like navigation sequences",
    "event_type_entropy":          "an atypical mix of portal activity",
    "mean_session_duration":       "unusual session durations",
    "min_session_duration":        "extremely short sessions",
    "rolling_7d_volume_zscore":    "a recent 7-day surge in trading volume",
    "rolling_30d_volume_zscore":   "a sustained 30-day shift in trading volume",
    "rolling_7d_deposit_zscore":   "a recent surge in deposits",
    "rolling_7d_withdrawal_zscore":"a recent surge in withdrawals",
    "rolling_7d_login_count_zscore":"a recent change in login frequency",
    "min_inter_login_sec":         "logins in very rapid succession",
    "std_inter_login_hours":       "irregular login timing",
    "mean_inter_login_hours":      "unusual login cadence",
    "fingerprint_entropy":         "inconsistent browser/OS fingerprints",
    "fingerprint_mismatch_count":  "device-fingerprint mismatches",
    "device_rotation_rate":        "frequent device switching",
    "ip_hub_score":                "sharing an IP address with many other accounts",
    "max_users_per_shared_ip":     "an IP address shared across many accounts",
    "device_sharing_score":        "devices shared across multiple accounts",
    "graph_betweenness":           "a hub position in the user–IP–device network",
    "graph_component_size":        "membership in a large linked-account cluster",
    "sync_trade_count":            "trades synchronised with other accounts (possible collusion)",
    "collusion_risk_score":        "network signals consistent with a collusion ring",
    "concept_drift_volume_ratio":  "a sudden shift in trading volume versus earlier behaviour",
    "concept_drift_trade_ratio":   "a sudden shift in trading frequency",
    "trade_hour_entropy":          "unusual trading-hour patterns",
    "portal_hour_entropy":         "unusual portal-activity hours",
    "trade_dow_gini":              "trading concentrated on specific weekdays",
    "delta_volume":                "a sharp short-term change in trading volume",
    "ratio_short_long":            "recent volume out of line with the long-term baseline",
    "z_score_volume":              "volume far from the population norm",
    "std_volume_7d":               "a widening gap between short- and long-term volume",
    "rolling_std_login":           "volatile login frequency",
}

TRANSFORMER_DESCRIPTIONS = {
    "daily_trade_count":   "daily trade count",
    "daily_volume":        "daily trading volume",
    "daily_pnl":           "daily PnL",
    "daily_deposit_amt":   "daily deposit amounts",
    "daily_withdrawal_amt":"daily withdrawal amounts",
    "daily_login_count":   "daily login count",
    "daily_failed_login_count": "daily failed logins",
    "daily_unique_ips":    "daily unique IPs",
    "daily_session_count": "daily session count",
}

TIER_ACTIONS = {
    "CRITICAL": "Recommend immediate account restriction and escalation to the compliance team for investigation.",
    "HIGH":     "Recommend escalation to a senior compliance officer for review within 24 hours.",
    "MEDIUM":   "Recommend adding the account to the enhanced-monitoring watchlist.",
    "LOW":      "No action required beyond routine passive monitoring.",
}


FEATURE_DESCRIPTIONS.update({
    "mean_margin_used":        "unusually high average margin usage",
    "max_margin_used":         "an extreme peak in margin usage",
    "mean_lot_size":           "lot sizes well above the population norm",
    "max_lot_size":            "an outsized single lot",
    "lot_pop_zscore":          "lot sizes far from the population norm",
    "duration_pop_zscore":     "trade holding times far from the population norm",
    "volume_pop_zscore":       "trading volume far from the population norm",
    "trades_per_day":          "an atypical daily trading frequency",
    "trade_count":             "an atypical number of trades",
    "mean_pnl":                "atypical average PnL per trade",
    "unique_instruments":      "an unusual spread of traded instruments",
    "password_change_count":   "repeated password changes",
    "account_modify_count":    "frequent account-detail modifications",
    "support_ticket_count":    "an unusual volume of support tickets",
    "login_count":             "an atypical login frequency",
    "deposit_count":           "an atypical number of deposits",
    "withdrawal_count":        "an atypical number of withdrawals",
    "std_session_duration":    "highly variable session lengths",
    "rolling_7d_trade_count_zscore": "a recent surge in trade count",
    "rolling_7d_pnl_zscore":   "a recent shift in PnL",
    "rolling_data_coverage_days": "an unusual activity footprint over time",
    "login_to_trade_mean_min": "an unusual delay between login and trading",
    "moving_avg_volume_7d":    "elevated recent 7-day trading volume",
    "moving_avg_volume_30d":   "elevated 30-day trading volume",
})


def describe_feature(name: str) -> str:
    if not name:
        return ""
    return FEATURE_DESCRIPTIONS.get(name, "atypical " + name.replace("_", " "))


def _clean(v) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    s = str(v).strip()
    return s if s and s.lower() not in ("nan", "none", "n/a", "unknown") else None


def rule_based_summary(user_id: str, row: dict) -> str:
    """
    Deterministic 3-sentence compliance narrative built from the alert tier,
    calibrated score, top SHAP drivers and the Transformer's highest-error
    dimension. Used whenever the Groq LLM is unavailable.
    """
    tier  = str(row.get("alert_tier") or "UNKNOWN")
    score = row.get("calibrated_score", row.get("ensemble_score", 0.0))
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0.0

    drivers = []
    for i in (1, 2, 3):
        f = _clean(row.get(f"shap_top{i}_feature"))
        if f:
            d = describe_feature(f)
            if d not in drivers:
                drivers.append(d)
    if drivers:
        sig = drivers[0] if len(drivers) == 1 else ", ".join(drivers[:-1]) + " and " + drivers[-1]
        s1 = f"User {user_id} shows {sig}."
    else:
        s1 = f"User {user_id} deviates statistically from the population behavioural baseline."

    s2 = f"The ensemble model rates this account {tier} risk (calibrated score {score:.2f})"
    tfeat = _clean(row.get("trans_top1_feature"))
    if tfeat:
        s2 += (f", and the Transformer autoencoder's largest reconstruction deviation is on "
               f"{TRANSFORMER_DESCRIPTIONS.get(tfeat, tfeat.replace('_', ' '))}, "
               f"indicating a departure from the user's own historical pattern")
    s2 += "."
    return f"{s1} {s2} {TIER_ACTIONS.get(tier, 'Continue monitoring.')}"


# ══════════════════════════════════════════════════════════════════════════════
# GROQ LLM — model resolution + call
# ══════════════════════════════════════════════════════════════════════════════

# Groq retires models regularly (llama3-8b-8192 and later llama-3.3-70b-versatile
# were both removed, which silently broke the narratives). Instead of hard-coding
# one name, pick the first preferred chat model this API key can actually use.
GROQ_MODEL_PREFERENCES = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
_NON_CHAT_HINTS = ("whisper", "guard", "orpheus", "tts", "allam")


def resolve_groq_model(client, requested: Optional[str] = None) -> Optional[str]:
    """Return a chat model id available to this key (requested one first)."""
    try:
        available = [m.id for m in client.models.list().data]
    except Exception:
        return requested or GROQ_MODEL_PREFERENCES[0]
    for m in ([requested] if requested else []) + GROQ_MODEL_PREFERENCES:
        if m in available:
            return m
    chat = [m for m in available if not any(h in m.lower() for h in _NON_CHAT_HINTS)]
    return chat[0] if chat else None


def clean_llm_text(text: str) -> str:
    """Strip markdown emphasis/headings — the dashboard renders plain text."""
    t = (text or "").replace("**", "").replace("__", "")
    lines = [ln.lstrip("#").strip() for ln in t.splitlines()]
    return " ".join(ln for ln in lines if ln).strip()


def groq_chat(client, model: str, system: str, user: str) -> Optional[str]:
    """One Groq chat completion → cleaned plain text, or None. Raises on API errors."""
    kwargs = dict(model=model, temperature=0.3, max_tokens=700,
                  messages=[{"role": "system", "content": system},
                            {"role": "user", "content": user}])
    if "gpt-oss" in model:
        kwargs["extra_body"] = {"reasoning_effort": "low"}   # keep reasoning budget small
    resp = client.chat.completions.create(**kwargs)
    text = clean_llm_text(resp.choices[0].message.content or "")
    return text if is_valid_summary(text) else None


def is_valid_summary(text) -> bool:
    """True for a usable narrative; False for empty values or cached API errors."""
    t = _clean(text)
    if not t:
        return False
    low = t.lower()
    return not (low.startswith("llm summary error") or "error code:" in low
                or "decommissioned" in low)
