"""
ForexGuard — Phase 4: Real-Time FastAPI + WebSocket Pipeline
=============================================================
Production-grade inference API exposing the trained ensemble model
with real-time event ingestion, WebSocket alert streaming, and an
interactive compliance dashboard.

Key capabilities:

  REST endpoints:
    POST /score          — full blended risk profile (60% historical + 40% live)
    POST /predict        — raw feature inference for arbitrary feature dicts
    GET  /alerts         — paginated list of flagged users with tier filtering
    POST /stream/ingest  — ingest a single real-time event
    GET  /stream/status  — pipeline metrics and recent alert list

  WebSocket endpoints:
    /ws/alerts  — real-time push channel for CRITICAL/HIGH alerts
    /ws/events  — raw event echo for monitoring and debugging

  Live scoring = the SAME chain used in training (train_models.py):
    raw features → RobustScaler → 7 derived features (fg_common) →
    Isolation Forest + LOF → population min-max normalisation →
    ensemble (Bayesian LR or Borda rank fusion, whichever training selected,
    with the user's pre-computed Transformer score) → Platt calibration →
    calibrated-probability alert tiers (CRITICAL ≥ 0.70, HIGH ≥ 0.50, MEDIUM ≥ 0.30).
    At startup the pipeline re-scores every training user and logs the
    deviation from scores.csv, proving live and batch scores share one scale.

  Feature snapshot (incremental):
    Known users start from their 90-day historical feature row; unseen users
    start from the population median (RobustScaler centre) — "assume typical
    until evidence says otherwise". Live events then update counts, totals,
    maxima and ratios incrementally.

  Instant triggers (bypass the event buffer):
      - Three or more failed logins within 10 minutes (brute-force)
      - Trade volume exceeding 5× the user's rolling mean (volume spike)
      - Withdrawal of $5,000 or more (large withdrawal)
      - A login from a different continent < 2 h after the previous one

  Blended scoring:
      final = 0.6 × historical calibrated score + 0.4 × live calibrated score
    A live score can upgrade a known user's tier but never downgrade it below
    the tier computed on their full 90-day history.

  LLM summaries:
    Groq narratives (cached from training or generated on demand) with a
    deterministic rule-based fallback. Groq calls never block the event loop.
"""


import os
import json
import math
import pickle
import asyncio
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from collections import defaultdict, deque
from typing import Optional, List, Dict, Any, Set

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from fg_common import (
    add_derived_features, compute_tier_thresholds,
    rule_based_summary, is_valid_summary,
    resolve_groq_model, groq_chat,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("forexguard")

# Requested model (optional). The model actually used is resolved at startup
# against the models this key can access — Groq retires models regularly.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "").strip() or None
try:
    from groq import Groq
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
    HAS_GROQ     = bool(GROQ_API_KEY)
    groq_client  = Groq(api_key=GROQ_API_KEY) if HAS_GROQ else None
except Exception as _e:   # ImportError or client construction error
    HAS_GROQ    = False
    groq_client = None

DATA_DIR        = "data"
MODEL_DIR       = "models"
STREAM_WINDOW   = 100          # events in a user's buffer before window-based re-scoring
HIST_WEIGHT     = 0.6          # blended score = 0.6 × historical + 0.4 × live
LIVE_WEIGHT     = 0.4

# How many minutes must pass before the same user can generate another alert
ALERT_COOLDOWN_MINUTES = 30

# Re-score on the window only after this many NEW events for that user
RESCORE_MIN_NEW_EVENTS = 50

GEO_IMPOSSIBLE_HOURS   = 2.0
BRUTE_FORCE_WINDOW_S   = 600   # 10 minutes
LARGE_WITHDRAWAL_USD   = 5000.0
VOLUME_SPIKE_MULT      = 5.0

# Background pool for Groq calls so they never block the asyncio event loop
_llm_pool = ThreadPoolExecutor(max_workers=2)


def ip_to_continent(ip: str) -> str:
    try:
        first = int(ip.split(".")[0])
    except (ValueError, IndexError, AttributeError):
        return "UNKNOWN"
    if   first < 50:  return "NA"
    elif first < 100: return "EU"
    elif first < 150: return "AS"
    elif first < 180: return "SA"
    elif first < 210: return "AF"
    else:             return "OC"


def _load_structuring_threshold() -> float:
    """Population 5th-percentile deposit (same source as feature_engineering.py)."""
    try:
        ps = pd.read_csv(f"{DATA_DIR}/population_stats.csv").set_index("metric")
        return float(ps.loc["deposit", "p05"])
    except Exception:
        return 200.0


STRUCTURING_MAX = _load_structuring_threshold()


# ── Pydantic models ────────────────────────────────────────────────────────────

class EventPayload(BaseModel):
    user_id:    str              = Field(..., example="U0042", max_length=64)
    event_type: str              = Field(..., example="login", max_length=64)
    timestamp:  str              = Field(..., example="2024-03-15T14:32:00")
    ip_address: Optional[str]   = None
    device_id:  Optional[str]   = None
    amount:     Optional[float] = None
    volume:     Optional[float] = None
    pnl:        Optional[float] = None
    instrument: Optional[str]   = None
    metadata:   Optional[Dict[str, Any]] = None

class RawFeaturePayload(BaseModel):
    user_id:  Optional[str]    = Field(None, example="UNKNOWN_001", max_length=64)
    features: Dict[str, float] = Field(..., example={"ip_entropy": 3.5, "login_failure_rate": 0.8})

class ScoreResponse(BaseModel):
    user_id:              str
    if_score:             float
    lof_score:            float
    trans_score:          float
    ensemble_score:       float
    calibrated_score:     float
    alert_tier:           str
    ensemble_flagged:     int
    window_7d_score:      float
    recent_spike_flag:    int
    shap_top1_feature:    Optional[str]
    shap_top1_value:      Optional[float]
    shap_top2_feature:    Optional[str]
    shap_top2_value:      Optional[float]
    shap_top3_feature:    Optional[str]
    shap_top3_value:      Optional[float]
    trans_top1_feature:   Optional[str]
    trans_top1_err:       Optional[float]
    llm_risk_summary:     Optional[str]
    summary_source:       Optional[str] = None   # "llm" | "rule_based"
    composite_risk_score: Optional[float]
    financial_risk_score: Optional[float]
    trading_risk_score:   Optional[float]
    network_risk_score:   Optional[float]
    scored_at:            str
    score_source:         str = "precomputed"

class PredictResponse(BaseModel):
    user_id:          str
    if_score:         float
    lof_score:        float
    ensemble_score:   float
    calibrated_score: float
    alert_tier:       str
    flagged:          bool
    top_features:     List[Dict[str, Any]]
    llm_summary:      Optional[str]
    summary_source:   Optional[str] = None
    scored_at:        str

class AlertSummary(BaseModel):
    total_users:       int
    flagged_users:     int
    critical_count:    int
    high_count:        int
    medium_count:      int
    low_count:         int
    recent_spikes:     int
    top_anomaly_types: List[Dict[str, Any]]


def safe(row, key, default=None):
    val = row.get(key, default)
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return val


# ══════════════════════════════════════════════════════════════════════════════
# MODEL REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

class ModelRegistry:
    def __init__(self):
        self.scaler_bundle    = None
        self.if_bundle        = None
        self.lof_bundle       = None
        self.scaler           = None
        self.scale_cols       = None
        self.n_features       = None
        self.platt            = None
        self.bayesian         = None
        self.ensemble_weights = None
        self.model_report     = None
        self.llm_summaries: Dict[str, Dict[str, str]] = {}   # uid → {"text", "source"}
        self.scores_df        = None
        self.scores_lookup    = {}
        self.features_df      = None
        self.loaded           = False
        self.load_errors      = []

    def load(self):
        logger.info("Loading model artifacts...")
        for name, path, attr, required in [
            ("scaler",     f"{MODEL_DIR}/scaler.pkl",              "scaler_bundle",    True),
            ("if",         f"{MODEL_DIR}/isolation_forest.pkl",    "if_bundle",        True),
            ("lof",        f"{MODEL_DIR}/lof.pkl",                 "lof_bundle",       True),
            ("platt",      f"{MODEL_DIR}/platt_scaler.pkl",        "platt",            True),
            ("bayesian",   f"{MODEL_DIR}/bayesian_ensemble.pkl",   "bayesian",         False),
            ("ensemble_w", f"{MODEL_DIR}/ensemble_weights.json",   "ensemble_weights", True),
            ("report",     f"{MODEL_DIR}/model_report.json",       "model_report",     True),
            ("llm_sum",    f"{MODEL_DIR}/llm_risk_summaries.json", "_raw_llm",         False),
        ]:
            try:
                with open(path, "rb" if path.endswith(".pkl") else "r", encoding=None if path.endswith(".pkl") else "utf-8") as f:
                    obj = pickle.load(f) if path.endswith(".pkl") else json.load(f)
                setattr(self, attr, obj)
                logger.info(f"  ✓ {name}")
            except Exception as e:
                if required:
                    self.load_errors.append(f"{name}: {e}")
                logger.warning(f"  ✗ {name}: {e}")

        if self.scaler_bundle:
            self.scaler     = self.scaler_bundle.get("scaler")
            self.scale_cols = list(self.scaler_bundle.get("scale_cols", []))
        if self.if_bundle and "model" in self.if_bundle:
            self.n_features = int(self.if_bundle["model"].n_features_in_)
            logger.info(f"  IF expects {self.n_features} features")

        try:
            self.scores_df = pd.read_csv(f"{DATA_DIR}/scores.csv")
            self.scores_df["user_id"] = self.scores_df["user_id"].astype(str)
            self.scores_lookup = {r["user_id"]: r for r in self.scores_df.to_dict("records")}
            logger.info(f"  ✓ scores.csv ({len(self.scores_df)} rows)")
        except Exception as e:
            self.load_errors.append(f"scores.csv: {e}")

        try:
            self.features_df = pd.read_csv(f"{DATA_DIR}/features.csv")
            self.features_df["user_id"] = self.features_df["user_id"].astype(str)
            logger.info(f"  ✓ features.csv ({len(self.features_df)} rows)")
        except Exception as e:
            self.load_errors.append(f"features.csv: {e}")

        # LLM summaries: accept {uid: {"text","source"}} (current) or {uid: "text"}
        # (legacy). Cached API error strings are discarded. Fall back to the
        # llm_risk_summary column of scores.csv.
        raw = getattr(self, "_raw_llm", None) or {}
        for uid, v in raw.items():
            text, src = (v.get("text"), v.get("source", "llm")) if isinstance(v, dict) else (v, "llm")
            if is_valid_summary(text):
                self.llm_summaries[str(uid)] = {"text": str(text), "source": src}
        if self.scores_df is not None and "llm_risk_summary" in self.scores_df.columns:
            for uid, text in zip(self.scores_df["user_id"], self.scores_df["llm_risk_summary"]):
                if uid not in self.llm_summaries and is_valid_summary(text):
                    self.llm_summaries[uid] = {"text": str(text), "source": "llm"}
        logger.info(f"  {len(self.llm_summaries)} valid cached narratives "
                    f"({len(raw) - sum(1 for u in raw if u in self.llm_summaries)} invalid discarded)")

        self.loaded = True
        logger.info(f"Registry ready | LLM: {'Groq ' + GROQ_MODEL if HAS_GROQ else 'rule-based'} | "
                    f"Users: {len(self.scores_lookup)}")


registry = ModelRegistry()

THRESH_CRITICAL = 0.70   # fallbacks — overwritten at startup
THRESH_HIGH     = 0.50
THRESH_MEDIUM   = 0.30
TIER_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def compute_thresholds_from_scores(scores_df: pd.DataFrame) -> dict:
    """Calibrated-probability tier thresholds (fg_common) + distribution diagnostics."""
    try:
        col = "calibrated_score" if "calibrated_score" in scores_df.columns else "ensemble_score"
        scores = scores_df[col].dropna().values.astype(float)
        if len(scores) < 10:
            raise ValueError("Too few scores")
        th  = compute_tier_thresholds(scores)
        mu  = float(scores.mean())
        std = float(scores.std()) or 1e-6
        t_c, t_h, t_m = th["CRITICAL"], th["HIGH"], th["MEDIUM"]
        out = {
            "CRITICAL": round(t_c, 4), "HIGH": round(t_h, 4), "MEDIUM": round(t_m, 4),
            "method": "calibrated_probability", "basis": col,
            "q25": round(th["q25"], 4), "q50": round(th["q50"], 4),
            "q75": round(th["q75"], 4), "iqr": round(th["iqr"], 4),
            "tukey_inner_fence": round(th["tukey_inner_fence"], 4),
            "tukey_outer_fence": round(th["tukey_outer_fence"], 4),
            "z_critical": round((t_c - mu) / std, 2), "z_high": round((t_h - mu) / std, 2),
            "score_mean": round(mu, 4), "score_std": round(std, 4),
            "n_scores":   int(len(scores)),
            "n_critical": int((scores >= t_c).sum()),
            "n_high":     int(((scores >= t_h) & (scores < t_c)).sum()),
            "n_medium":   int(((scores >= t_m) & (scores < t_h)).sum()),
            "n_low":      int((scores < t_m).sum()),
        }
        return out
    except Exception as e:
        logger.warning(f"Threshold computation failed: {e} — using fallbacks")
        return {"CRITICAL": 0.70, "HIGH": 0.50, "MEDIUM": 0.30, "method": "fallback", "n_scores": 0}


def tier_from_score(score: float) -> str:
    if score >= THRESH_CRITICAL: return "CRITICAL"
    if score >= THRESH_HIGH:     return "HIGH"
    if score >= THRESH_MEDIUM:   return "MEDIUM"
    return "LOW"


# ══════════════════════════════════════════════════════════════════════════════
# LIVE SCORER — reproduces the Phase 3 scoring chain for a single user
# ══════════════════════════════════════════════════════════════════════════════

class LiveScorer:
    def __init__(self):
        self.ready       = False
        self.median_raw  = None     # population median raw feature vector
        self.hist_raw    = {}       # uid → historical raw feature vector
        self.col_idx     = {}
        self.pop         = {}       # population arrays for normalisation / ranking
        self.trans_hist  = {}
        self.trans_med   = 0.0
        self.use_bayes   = False
        self.validation  = {}

    # -- vector helpers --------------------------------------------------------
    def _transform(self, X_raw: np.ndarray) -> np.ndarray:
        Xs = registry.scaler.transform(X_raw)
        Xa, _ = add_derived_features(Xs, registry.scale_cols)
        n = registry.n_features or Xa.shape[1]
        if Xa.shape[1] < n:
            Xa = np.hstack([Xa, np.zeros((Xa.shape[0], n - Xa.shape[1]))])
        return Xa[:, :n]

    def _model_raw(self, Xa: np.ndarray):
        if_raw = -registry.if_bundle["model"].decision_function(Xa)
        lof_m  = registry.lof_bundle["model"]
        lof_raw = -lof_m.decision_function(Xa[:, :lof_m.n_features_in_])
        return if_raw, lof_raw

    @staticmethod
    def _minmax(x, lo, hi):
        return np.clip((x - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    def _ensemble(self, if_n, lof_n, tr_n):
        if self.use_bayes:
            X = np.column_stack([if_n, lof_n, tr_n])
            return registry.bayesian.predict_proba(X)[:, 1]
        # Borda rank fusion relative to the training population
        P = self.pop
        ranks = np.column_stack([
            (P["if_n"][None, :]  > np.atleast_1d(if_n)[:, None]).sum(1),
            (P["lof_n"][None, :] > np.atleast_1d(lof_n)[:, None]).sum(1),
            (P["tr_n"][None, :]  > np.atleast_1d(tr_n)[:, None]).sum(1),
        ]).mean(1)
        return self._minmax(-ranks, P["neg_fused_min"], P["neg_fused_max"])

    def _calibrate(self, ens):
        """Platt-calibrated probability of anomalous behaviour (same as training)."""
        ens = np.asarray(ens, dtype=float)
        if registry.platt is None:
            return ens
        return registry.platt.predict_proba(ens.reshape(-1, 1))[:, 1]

    # -- fit at startup --------------------------------------------------------
    def fit(self):
        fd, sd = registry.features_df, registry.scores_df
        if fd is None or sd is None or registry.scaler is None or registry.if_bundle is None:
            logger.warning("LiveScorer not ready — missing features/scores/models")
            return
        cols = registry.scale_cols
        self.col_idx    = {c: i for i, c in enumerate(cols)}
        self.median_raw = np.asarray(getattr(registry.scaler, "center_", np.zeros(len(cols))), dtype=float)
        X_raw = fd.reindex(columns=cols).fillna(0).values.astype(float)
        uids  = fd["user_id"].tolist()
        self.hist_raw = {u: X_raw[i] for i, u in enumerate(uids)}

        Xa = self._transform(X_raw)
        if_raw, lof_raw = self._model_raw(Xa)
        P = self.pop
        P["if_lo"], P["if_hi"]   = float(if_raw.min()),  float(if_raw.max())
        P["lof_lo"], P["lof_hi"] = float(lof_raw.min()), float(lof_raw.max())
        P["if_n"]  = self._minmax(if_raw,  P["if_lo"],  P["if_hi"])
        P["lof_n"] = self._minmax(lof_raw, P["lof_lo"], P["lof_hi"])

        trans = sd.set_index("user_id")["trans_score"] if "trans_score" in sd.columns else pd.Series(dtype=float)
        self.trans_hist = trans.to_dict()
        self.trans_med  = float(trans.median()) if len(trans) else 0.0
        P["tr_n"] = np.array([float(self.trans_hist.get(u, self.trans_med)) for u in uids])

        self.use_bayes = bool((registry.ensemble_weights or {}).get("bayesian_used")) and registry.bayesian is not None
        if not self.use_bayes:
            n = len(uids)
            fused = np.column_stack([np.argsort(np.argsort(-a)) for a in (P["if_n"], P["lof_n"], P["tr_n"])]).mean(1)
            P["neg_fused_min"], P["neg_fused_max"] = float((-fused).min()), float((-fused).max())
        ens = self._ensemble(P["if_n"], P["lof_n"], P["tr_n"])
        cal = self._calibrate(ens)

        # Self-check: live chain vs stored batch scores
        stored = sd.set_index("user_id").reindex(uids)
        diffs = {k: float(np.nanmax(np.abs(v - stored[k].values)))
                 for k, v in (("if_score", P["if_n"]), ("lof_score", P["lof_n"]),
                              ("ensemble_score", ens), ("calibrated_score", cal))
                 if k in stored.columns}
        self.validation = {"max_abs_diff_vs_scores_csv": {k: round(v, 5) for k, v in diffs.items()},
                           "ensemble_method": "bayesian_logistic" if self.use_bayes else "borda_rank_fusion"}
        logger.info(f"LiveScorer ready — reproduction check vs scores.csv: {self.validation}")
        self.ready = True

    # -- scoring ---------------------------------------------------------------
    def base_vector(self, uid: Optional[str]) -> np.ndarray:
        if uid is not None and uid in self.hist_raw:
            return self.hist_raw[uid].copy()
        return self.median_raw.copy()

    def score_raw(self, x_raw: np.ndarray, uid: Optional[str]) -> dict:
        Xa = self._transform(x_raw.reshape(1, -1))
        if_raw, lof_raw = self._model_raw(Xa)
        P = self.pop
        if_n  = self._minmax(if_raw,  P["if_lo"],  P["if_hi"])
        lof_n = self._minmax(lof_raw, P["lof_lo"], P["lof_hi"])
        tr_n  = np.array([float(self.trans_hist.get(uid, self.trans_med))])
        ens   = self._ensemble(if_n, lof_n, tr_n)
        cal   = self._calibrate(ens)
        scaled = registry.scaler.transform(x_raw.reshape(1, -1))[0]
        return {"if_score": float(if_n[0]), "lof_score": float(lof_n[0]),
                "trans_score": float(tr_n[0]), "ensemble_score": float(ens[0]),
                "calibrated_score": float(cal[0]), "scaled": scaled}


scorer = LiveScorer()


# ══════════════════════════════════════════════════════════════════════════════
# LLM HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _groq_summary(user_id: str, row: dict) -> Optional[str]:
    """Blocking Groq call. Returns None on any failure (never error text)."""
    if not HAS_GROQ or groq_client is None:
        return None
    score = float(row.get("calibrated_score", row.get("ensemble_score", 0)) or 0)
    sig = []
    for i in (1, 2, 3):
        f = row.get(f"shap_top{i}_feature")
        if f and str(f) != "nan":
            sig.append(f"{f} ({float(row.get(f'shap_top{i}_value', 0) or 0):+.3f})")
    prompt = (
        "You are a compliance analyst at a forex brokerage.\n"
        "Write a concise 3-sentence risk alert for this flagged user.\n\n"
        f"User: {user_id} | Tier: {row.get('alert_tier')} | Calibrated score: {score:.3f} (0=normal, 1=highly suspicious)\n"
        f"Top anomaly drivers (SHAP, positive = pushes toward anomalous): {', '.join(sig) or 'n/a'}\n"
        f"Transformer highest-error daily dimension: {row.get('trans_top1_feature') or 'n/a'}\n"
        "Write 3 sentences: what the signals mean behaviourally, the risk level, and the "
        "recommended compliance action. Do not repeat raw numbers verbatim."
    )
    try:
        return groq_chat(groq_client, GROQ_MODEL,
                         "You are a forex compliance analyst. Be concise and professional. "
                         "Reply in plain text without markdown or headings.",
                         prompt)
    except Exception as e:
        logger.warning(f"Groq error for {user_id} (model={GROQ_MODEL}): {e}")
        return None


def get_summary(user_id: str, row: dict) -> Dict[str, str]:
    """Cached narrative if available, else an instant rule-based one."""
    cached = registry.llm_summaries.get(str(user_id))
    if cached:
        return cached
    return {"text": rule_based_summary(user_id, row), "source": "rule_based"}


def _cache_llm_in_background(user_id: str, row: dict):
    """Fire-and-forget Groq generation; result lands in the cache for later views."""
    if not HAS_GROQ or registry.llm_summaries.get(user_id, {}).get("source") == "llm":
        return
    def job():
        text = _groq_summary(user_id, row)
        if text:
            registry.llm_summaries[user_id] = {"text": text, "source": "llm"}
    _llm_pool.submit(job)


# ══════════════════════════════════════════════════════════════════════════════
# WEBSOCKET CONNECTION MANAGER
# ══════════════════════════════════════════════════════════════════════════════

class ConnectionManager:
    def __init__(self):
        self.alert_connections: Set[WebSocket] = set()
        self.event_connections: Set[WebSocket] = set()

    async def connect_alerts(self, ws: WebSocket):
        await ws.accept()
        self.alert_connections.add(ws)
        logger.info(f"WS alert client connected. Total: {len(self.alert_connections)}")

    async def connect_events(self, ws: WebSocket):
        await ws.accept()
        self.event_connections.add(ws)

    def disconnect(self, ws: WebSocket):
        self.alert_connections.discard(ws)
        self.event_connections.discard(ws)

    async def _broadcast(self, conns: Set[WebSocket], payload: dict):
        if not conns:
            return
        msg = json.dumps(payload, default=str)
        dead = set()
        for ws in list(conns):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.add(ws)
        conns -= dead

    async def broadcast_alert(self, payload: dict):
        await self._broadcast(self.alert_connections, payload)

    async def broadcast_event(self, payload: dict):
        await self._broadcast(self.event_connections, payload)


ws_manager = ConnectionManager()
_main_loop: Optional[asyncio.AbstractEventLoop] = None


def _schedule(coro):
    if _main_loop and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(coro, _main_loop)
    else:
        coro.close()


# ══════════════════════════════════════════════════════════════════════════════
# REAL-TIME STREAMING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def _new_snapshot() -> dict:
    return {
        "login_count": 0, "login_failed_count": 0, "deposit_count": 0,
        "withdrawal_count": 0, "total_deposits": 0.0, "total_withdrawals": 0.0,
        "trade_count": 0, "total_volume": 0.0, "max_volume": 0.0, "total_pnl": 0.0,
        "unique_ips": set(), "unique_devices": set(),
        "volume_history": deque(maxlen=100), "pnl_history": deque(maxlen=100),
        "off_hours_logins": 0, "small_deposits": 0,
        "failed_ts": deque(maxlen=50), "brute_force_max_burst": 0,
        "geo_impossible_count": 0, "last_login_geo_impossible": False,
    }


class StreamingPipeline:
    """
    Per-user event buffer with incremental feature tracking.
    On each event: update the running snapshot → check instant triggers →
    re-score if triggered or the buffer window is reached → push alerts via WS.
    """

    def __init__(self):
        self.user_buffers:  Dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
        self.user_features: Dict[str, dict]  = {}
        self.user_scores:   Dict[str, dict]  = {}
        self.user_last_ip:  Dict[str, tuple] = {}
        self.event_count    = 0
        self.alert_queue: deque = deque(maxlen=1000)
        self.last_processed: Optional[str] = None
        self.user_last_alerted: Dict[str, datetime] = {}
        self.initial_alert_fired: set = set()
        self.user_events_at_last_score: Dict[str, int] = {}
        self.user_event_counts: Dict[str, int] = defaultdict(int)

    # ── Public entry point ─────────────────────────────────────────────────────
    def ingest(self, event: EventPayload) -> dict:
        uid = event.user_id
        try:
            ts = datetime.fromisoformat(event.timestamp.replace("Z", "+00:00")).replace(tzinfo=None)
        except Exception:
            ts = datetime.utcnow()

        raw_ev = {
            "event_type": event.event_type, "timestamp": ts,
            "ip_address": event.ip_address, "device_id": event.device_id,
            "amount": event.amount, "volume": event.volume, "pnl": event.pnl,
            "instrument": event.instrument,
        }
        self.user_buffers[uid].append(raw_ev)
        self.event_count += 1
        self.user_event_counts[uid] += 1
        self.last_processed = datetime.utcnow().isoformat()

        self._update_features(uid, raw_ev, ts)
        trigger_reason = self._check_instant_triggers(uid, raw_ev)
        instant   = trigger_reason is not None
        triggered = instant

        # Known CRITICAL/HIGH users alert once on their first event this session
        if not triggered and uid in registry.scores_lookup and uid not in self.initial_alert_fired:
            if str(registry.scores_lookup[uid].get("alert_tier", "LOW")) in ("CRITICAL", "HIGH"):
                triggered, instant, trigger_reason = True, True, "known_high_risk"

        # Window-based re-scoring once enough NEW events have arrived for this user
        if not triggered and len(self.user_buffers[uid]) >= STREAM_WINDOW:
            since = self.user_event_counts[uid] - self.user_events_at_last_score.get(uid, 0)
            if since >= RESCORE_MIN_NEW_EVENTS:
                triggered, trigger_reason = True, "window"

        if triggered:
            self.user_events_at_last_score[uid] = self.user_event_counts[uid]
            result = self._score_user(uid)
            if result:
                result["trigger_reason"] = trigger_reason
                self.user_scores[uid] = result
                if uid in registry.scores_lookup:
                    self.initial_alert_fired.add(uid)
                self._maybe_alert(uid, result, instant, trigger_reason)

        _schedule(ws_manager.broadcast_event({
            "type": "event", "user_id": uid, "event_type": event.event_type,
            "timestamp": event.timestamp, "buffer_size": len(self.user_buffers[uid]),
        }))

        cur = self.user_scores.get(uid)
        if cur:
            tier, score = cur["alert_tier"], cur["calibrated_score"]
        elif uid in registry.scores_lookup:
            row = registry.scores_lookup[uid]
            tier, score = str(row.get("alert_tier", "UNKNOWN")), float(safe(row, "calibrated_score", 0.0))
        else:
            tier, score = "UNSCORED", 0.0
        return {
            "user_id": uid, "buffer_size": len(self.user_buffers[uid]),
            "total_events": self.event_count, "re_scored": triggered,
            "instant_trigger": instant, "trigger_reason": trigger_reason,
            "current_tier": tier, "current_score": round(score, 4),
        }

    def _maybe_alert(self, uid: str, result: dict, instant: bool, reason: Optional[str]):
        if result["alert_tier"] not in ("CRITICAL", "HIGH"):
            return
        now = datetime.utcnow()
        last = self.user_last_alerted.get(uid)
        if last is not None and (now - last).total_seconds() <= ALERT_COOLDOWN_MINUTES * 60:
            return
        self.user_last_alerted[uid] = now
        entry = {
            "user_id": uid, "tier": result["alert_tier"],
            "score": result["calibrated_score"], "source": result["source"],
            "trigger": "instant" if instant else "window", "trigger_reason": reason,
            "timestamp": self.last_processed, "top_feature": result.get("top_feature", ""),
            "llm_summary": result.get("llm_summary", ""),
            "summary_source": result.get("summary_source", ""),
        }
        self.alert_queue.append(entry)
        _schedule(ws_manager.broadcast_alert(entry))

    # ── Incremental feature updates ────────────────────────────────────────────
    def _update_features(self, uid: str, ev: dict, ts: datetime):
        f = self.user_features.setdefault(uid, _new_snapshot())
        etype = ev["event_type"]
        ip    = ev.get("ip_address")

        if etype == "login":
            f["login_count"] += 1
            if 0 <= ts.hour < 5:
                f["off_hours_logins"] += 1
            f["last_login_geo_impossible"] = False
            if ip:
                f["unique_ips"].add(ip)
                cont = ip_to_continent(ip)
                last = self.user_last_ip.get(uid)
                if last:
                    _, last_cont, last_ts = last
                    hours = abs((ts - last_ts).total_seconds()) / 3600
                    if cont != last_cont and 0 < hours < GEO_IMPOSSIBLE_HOURS:
                        f["geo_impossible_count"] += 1
                        f["last_login_geo_impossible"] = True
                self.user_last_ip[uid] = (ip, cont, ts)

        elif etype == "login_failed":
            f["login_failed_count"] += 1
            f["failed_ts"].append(ts)
            # Max failed logins inside any 10-minute window (same as feature_engineering.py)
            burst = sum(1 for t in f["failed_ts"] if 0 <= (ts - t).total_seconds() <= BRUTE_FORCE_WINDOW_S)
            f["brute_force_max_burst"] = max(f["brute_force_max_burst"], burst)

        elif etype == "deposit":
            amt = float(ev.get("amount") or 0.0)
            f["deposit_count"] += 1
            f["total_deposits"] += amt
            if amt < STRUCTURING_MAX:
                f["small_deposits"] += 1

        elif etype == "withdrawal":
            f["withdrawal_count"] += 1
            f["total_withdrawals"] += float(ev.get("amount") or 0.0)

        elif etype == "trade":
            vol = float(ev.get("volume") or 0.0)
            f["trade_count"] += 1
            f["total_volume"] += vol
            f["max_volume"] = max(f["max_volume"], vol)
            f["volume_history"].append(vol)
            f["pnl_history"].append(float(ev.get("pnl") or 0.0))
            f["total_pnl"] += float(ev.get("pnl") or 0.0)

        if ev.get("device_id"):
            f["unique_devices"].add(ev["device_id"])

    # ── Instant trigger conditions ──────────────────────────────────────────────
    def _check_instant_triggers(self, uid: str, ev: dict) -> Optional[str]:
        f = self.user_features.get(uid, {})
        etype = ev["event_type"]

        if etype == "login_failed":
            burst = list(f.get("failed_ts", []))
            if len(burst) >= 3 and (burst[-1] - burst[-3]).total_seconds() < BRUTE_FORCE_WINDOW_S:
                return "brute_force"

        if etype == "trade":
            hist = list(f.get("volume_history", []))
            if len(hist) >= 5:
                mean_prev = float(np.mean(hist[:-1]))
                if mean_prev > 0 and (ev.get("volume") or 0.0) / mean_prev > VOLUME_SPIKE_MULT:
                    return "volume_spike"

        if etype == "withdrawal" and (ev.get("amount") or 0.0) >= LARGE_WITHDRAWAL_USD:
            return "large_withdrawal"

        # Only THIS login being geo-impossible triggers (not every later login)
        if etype == "login" and f.get("last_login_geo_impossible"):
            return "geo_impossible"

        return None

    # ── Build live raw feature vector ───────────────────────────────────────────
    def _live_raw_vector(self, uid: str) -> np.ndarray:
        """
        Historical feature row (known user) or population median (new user),
        updated incrementally with the live session's events.
        """
        x = scorer.base_vector(uid)
        ci = scorer.col_idx
        f = self.user_features.get(uid) or _new_snapshot()

        def g(name, default=0.0):
            return float(x[ci[name]]) if name in ci else default

        def s(name, val):
            if name in ci and val is not None and np.isfinite(val):
                x[ci[name]] = float(val)

        logins = g("login_count") + f["login_count"]
        failed = g("login_failed_count") + f["login_failed_count"]
        s("login_count", logins)
        s("login_failed_count", failed)
        if f["login_count"] or f["login_failed_count"]:
            s("login_failure_rate", failed / max(logins + failed, 1.0))
        s("unique_ip_count",     max(g("unique_ip_count"), len(f["unique_ips"])))
        s("unique_device_count", max(g("unique_device_count"), len(f["unique_devices"])))
        offh = g("offhours_login_count") + f["off_hours_logins"]
        s("offhours_login_count", offh)
        if f["login_count"]:
            s("offhours_login_ratio", offh / max(logins, 1.0))
        s("brute_force_max_burst", max(g("brute_force_max_burst"), f["brute_force_max_burst"]))
        s("geo_impossible_login_count", g("geo_impossible_login_count") + f["geo_impossible_count"])

        dep_n  = g("deposit_count") + f["deposit_count"]
        dep_t  = g("total_deposits") + f["total_deposits"]
        wd_n   = g("withdrawal_count") + f["withdrawal_count"]
        wd_t   = g("total_withdrawals") + f["total_withdrawals"]
        small  = g("small_deposit_count") + f["small_deposits"]
        s("deposit_count", dep_n); s("total_deposits", dep_t)
        s("withdrawal_count", wd_n); s("total_withdrawals", wd_t)
        s("small_deposit_count", small)
        if f["deposit_count"]:
            s("small_deposit_ratio", small / max(dep_n, 1.0))
        if f["deposit_count"] or f["withdrawal_count"]:
            s("deposit_withdrawal_ratio", dep_t / wd_t if wd_t > 1e-6 else (dep_t if dep_t > 0 else 0.0))

        if f["trade_count"]:
            base_n, base_mean = g("trade_count"), g("mean_volume")
            n_tot = base_n + f["trade_count"]
            mean_v = (base_mean * base_n + f["total_volume"]) / max(n_tot, 1.0)
            max_v  = max(g("max_volume"), f["max_volume"])
            s("trade_count", n_tot)
            s("mean_volume", mean_v)
            s("max_volume",  max_v)
            s("volume_spike_ratio", max(g("volume_spike_ratio"), max_v / max(mean_v, 1.0)))
            s("total_pnl", g("total_pnl") + f["total_pnl"])
        return x

    # ── Scoring engine ──────────────────────────────────────────────────────────
    def _score_user(self, uid: str) -> Optional[dict]:
        if not scorer.ready:
            return None
        live = scorer.score_raw(self._live_raw_vector(uid), uid)
        live_cal = live["calibrated_score"]

        row = registry.scores_lookup.get(uid)
        if row is not None:
            hist_cal = float(safe(row, "calibrated_score", 0.0))
            final    = HIST_WEIGHT * hist_cal + LIVE_WEIGHT * live_cal
            pre_tier = str(row.get("alert_tier", "LOW"))
            tier     = tier_from_score(final)
            if TIER_ORDER.get(pre_tier, 0) > TIER_ORDER.get(tier, 0):
                tier = pre_tier                     # live data can upgrade, never downgrade
            source   = "blended"
            summary_row = dict(row)
            summary_row.update({"alert_tier": tier, "calibrated_score": final})
            top_feature = str(safe(row, "shap_top1_feature", "") or "")
        else:
            final, tier, source = live_cal, tier_from_score(live_cal), "live_inference"
            scaled = live["scaled"]
            order  = np.argsort(-np.abs(scaled))[:3]
            summary_row = {"alert_tier": tier, "calibrated_score": final}
            for r, j in enumerate(order, 1):
                summary_row[f"shap_top{r}_feature"] = registry.scale_cols[j]
                summary_row[f"shap_top{r}_value"]   = float(scaled[j])
            top_feature = registry.scale_cols[order[0]]

        summ = get_summary(uid, summary_row) if tier in ("CRITICAL", "HIGH") else {"text": "", "source": ""}
        if tier in ("CRITICAL", "HIGH"):
            _cache_llm_in_background(uid, summary_row)

        return {
            "user_id": uid,
            "if_score": round(live["if_score"], 4), "lof_score": round(live["lof_score"], 4),
            "trans_score": round(live["trans_score"], 4),
            "live_score": round(live_cal, 4),
            "ensemble_score": round(final, 4), "calibrated_score": round(final, 4),
            "alert_tier": tier, "source": source, "top_feature": top_feature,
            "llm_summary": summ["text"], "summary_source": summ["source"],
            "scored_at": datetime.utcnow().isoformat(),
        }

    def get_status(self) -> dict:
        return {
            "active": True, "total_events": self.event_count,
            "active_users": len(self.user_buffers), "scored_users": len(self.user_scores),
            "alert_queue_size": len(self.alert_queue),
            "ws_alert_clients": len(ws_manager.alert_connections),
            "ws_event_clients": len(ws_manager.event_connections),
            "last_processed": self.last_processed,
            "recent_alerts": list(self.alert_queue)[-10:],
        }


stream = StreamingPipeline()


# ══════════════════════════════════════════════════════════════════════════════
# SCORING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def score_user_by_id(user_id: str, generate_llm: bool = False) -> ScoreResponse:
    if not registry.scores_lookup:
        raise HTTPException(status_code=503, detail="scores.csv not loaded")
    row = registry.scores_lookup.get(str(user_id))
    if row is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    live   = stream.user_scores.get(user_id, {})
    source = live.get("source", "precomputed") if live else "precomputed"
    tier   = str(live.get("alert_tier", safe(row, "alert_tier", "UNKNOWN")))
    cal    = float(live.get("calibrated_score", safe(row, "calibrated_score", 0.0)))
    summary_row = dict(row); summary_row.update({"alert_tier": tier, "calibrated_score": cal})

    summ = None
    if generate_llm:
        text = _groq_summary(user_id, summary_row)
        if text:
            summ = {"text": text, "source": "llm"}
            registry.llm_summaries[user_id] = summ
    if summ is None:
        summ = get_summary(user_id, summary_row)

    return ScoreResponse(
        user_id              = user_id,
        if_score             = float(live.get("if_score", safe(row, "if_score", 0.0))),
        lof_score            = float(live.get("lof_score", safe(row, "lof_score", 0.0))),
        trans_score          = float(safe(row, "trans_score", 0.0)),
        ensemble_score       = float(safe(row, "ensemble_score", 0.0)),
        calibrated_score     = cal,
        alert_tier           = tier,
        ensemble_flagged     = int(safe(row, "ensemble_flagged", 0)),
        window_7d_score      = float(safe(row, "window_7d_anomaly_score", 0.0)),
        recent_spike_flag    = int(safe(row, "recent_spike_flag", 0)),
        shap_top1_feature    = safe(row, "shap_top1_feature"),
        shap_top1_value      = safe(row, "shap_top1_value"),
        shap_top2_feature    = safe(row, "shap_top2_feature"),
        shap_top2_value      = safe(row, "shap_top2_value"),
        shap_top3_feature    = safe(row, "shap_top3_feature"),
        shap_top3_value      = safe(row, "shap_top3_value"),
        trans_top1_feature   = safe(row, "trans_top1_feature"),
        trans_top1_err       = safe(row, "trans_top1_err"),
        llm_risk_summary     = summ["text"],
        summary_source       = summ["source"],
        composite_risk_score = safe(row, "composite_risk_score"),
        financial_risk_score = safe(row, "financial_risk_score"),
        trading_risk_score   = safe(row, "trading_risk_score"),
        network_risk_score   = safe(row, "network_risk_score"),
        scored_at            = datetime.utcnow().isoformat(),
        score_source         = source,
    )


def score_raw_features(payload: RawFeaturePayload) -> PredictResponse:
    if not scorer.ready:
        raise HTTPException(status_code=503, detail="Models not loaded")
    uid = payload.user_id or f"LIVE_{datetime.utcnow().strftime('%H%M%S')}"

    # Unspecified features default to the population MEDIAN (not 0): a zero in
    # e.g. an entropy feature is itself an extreme value and used to make every
    # request look anomalous.
    x = scorer.median_raw.copy()
    matched = []
    for fname, fval in payload.features.items():
        if fname in scorer.col_idx:
            x[scorer.col_idx[fname]] = float(fval)
            matched.append(fname)
    if not matched:
        raise HTTPException(status_code=422,
            detail=f"No features matched. Known (first 10): {registry.scale_cols[:10]}")

    r = scorer.score_raw(x, None)
    cal  = r["calibrated_score"]
    tier = tier_from_score(cal)
    scaled = r["scaled"]
    order  = np.argsort(-np.abs(scaled))[:5]
    top_feats = [{"feature": registry.scale_cols[i],
                  "scaled_value": round(float(scaled[i]), 4),
                  "raw_value": round(float(x[i]), 4),
                  "population_median": round(float(scorer.median_raw[i]), 4)}
                 for i in order if abs(scaled[i]) > 1e-9]

    summ = {"text": None, "source": None}
    if tier in ("CRITICAL", "HIGH"):
        row = {"alert_tier": tier, "calibrated_score": cal}
        for k, tf in enumerate(top_feats[:3], 1):
            row[f"shap_top{k}_feature"] = tf["feature"]
            row[f"shap_top{k}_value"]   = tf["scaled_value"]
        summ = {"text": rule_based_summary(uid, row), "source": "rule_based"}

    return PredictResponse(
        user_id=uid, if_score=round(r["if_score"], 4), lof_score=round(r["lof_score"], 4),
        ensemble_score=round(r["ensemble_score"], 4), calibrated_score=round(cal, 4),
        alert_tier=tier, flagged=tier in ("CRITICAL", "HIGH"), top_features=top_feats,
        llm_summary=summ["text"], summary_source=summ["source"],
        scored_at=datetime.utcnow().isoformat(),
    )


def current_scores_df() -> pd.DataFrame:
    """scores.csv with any live (blended) scores/tiers merged on top."""
    df = registry.scores_df.copy()
    if stream.user_scores:
        live = {u: s for u, s in stream.user_scores.items() if u in registry.scores_lookup}
        if live:
            m = df["user_id"].map(lambda u: live.get(u))
            has = m.notna()
            df.loc[has, "calibrated_score"] = [v["calibrated_score"] for v in m[has]]
            df.loc[has, "alert_tier"]       = [v["alert_tier"] for v in m[has]]
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title       = "ForexGuard — Real-Time Anomaly Detection API",
    description = (
        "Real-time forex trader anomaly detection.\n\n"
        "**WebSocket Channels:**\n"
        "- `ws://host/ws/alerts` — push alerts to dashboard instantly\n"
        "- `ws://host/ws/events` — raw event echo for monitoring\n\n"
        "**Alert tiers:** calibrated probability of anomalous behaviour — "
        "CRITICAL ≥ 0.70, HIGH ≥ 0.50, MEDIUM ≥ 0.30\n\n"
        "**Models:** Isolation Forest + LOF + Staged Sliding-Window Transformer Autoencoder "
        "(Bao et al. 2025), Bayesian/Borda ensemble with Platt calibration\n\n"
        "**LLM:** Groq (model auto-selected at startup, see `/models/info`) with rule-based fallback"
    ),
    version     = "4.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/dashboard", tags=["Dashboard"])
async def dashboard():
    return FileResponse("dashboard.html")


@app.on_event("startup")
async def startup():
    global _main_loop, THRESH_CRITICAL, THRESH_HIGH, THRESH_MEDIUM, GROQ_MODEL, HAS_GROQ
    _main_loop = asyncio.get_running_loop()
    if HAS_GROQ:
        GROQ_MODEL = await asyncio.to_thread(resolve_groq_model, groq_client, GROQ_MODEL)
        if GROQ_MODEL is None:
            HAS_GROQ = False
            logger.warning("No usable Groq chat model for this key — rule-based narratives only")
        else:
            logger.info(f"Groq model resolved: {GROQ_MODEL}")
    registry.load()
    if registry.scores_df is not None:
        th = compute_thresholds_from_scores(registry.scores_df)
        THRESH_CRITICAL, THRESH_HIGH, THRESH_MEDIUM = th["CRITICAL"], th["HIGH"], th["MEDIUM"]
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            with open(os.path.join(MODEL_DIR, "alert_thresholds.json"), "w") as f:
                json.dump(th, f, indent=2)
        except Exception:
            pass   # read-only filesystem is fine — /alerts/thresholds serves runtime values
        registry.thresholds = th
        logger.info(f"Thresholds (calibrated probability): CRITICAL>={THRESH_CRITICAL:.4f} "
                    f"HIGH>={THRESH_HIGH:.4f} MEDIUM>={THRESH_MEDIUM:.4f} "
                    f"[{th.get('n_critical',0)} CRIT, {th.get('n_high',0)} HIGH, "
                    f"{th.get('n_medium',0)} MED, {th.get('n_low',0)} LOW]")
    try:
        scorer.fit()
    except Exception as e:
        registry.load_errors.append(f"live_scorer: {e}")
        logger.exception("LiveScorer failed to initialise")
    logger.info("ForexGuard API ready.")


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "service":       "ForexGuard Real-Time Anomaly Detection API",
        "version":       "4.2.0",
        "status":        "ready" if registry.loaded and scorer.ready else "loading",
        "llm_backend":   f"Groq ({GROQ_MODEL})" if HAS_GROQ else "rule-based",
        "users_loaded":  len(registry.scores_lookup),
        "ws_endpoints":  ["/ws/alerts", "/ws/events"],
        "docs":          "/docs",
        "dashboard":     "/dashboard",
    }

@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "models_ready": scorer.ready, "timestamp": datetime.utcnow().isoformat()}

@app.get("/alerts/thresholds", tags=["Alerts"])
async def get_thresholds():
    return getattr(registry, "thresholds", None) or {
        "CRITICAL": THRESH_CRITICAL, "HIGH": THRESH_HIGH, "MEDIUM": THRESH_MEDIUM, "basis": "runtime"}


# ── WebSocket endpoints ────────────────────────────────────────────────────────

@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    """
    Real-time alert channel. Server pushes a JSON alert the moment any user is
    scored CRITICAL or HIGH:
    {"user_id","tier","score","trigger","trigger_reason","top_feature","llm_summary","timestamp"}
    """
    await ws_manager.connect_alerts(websocket)
    try:
        backlog = list(stream.alert_queue)[-20:]
        if backlog:
            await websocket.send_text(json.dumps({"type": "backlog", "alerts": backlog}, default=str))
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                if msg == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "heartbeat", "ts": datetime.utcnow().isoformat()}))
    except (WebSocketDisconnect, RuntimeError, ConnectionError):
        pass
    finally:
        ws_manager.disconnect(websocket)
        logger.info(f"WS alert client disconnected. Remaining: {len(ws_manager.alert_connections)}")


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    """Raw event echo channel for monitoring/debug. Sends heartbeats while idle."""
    await ws_manager.connect_events(websocket)
    try:
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "heartbeat", "ts": datetime.utcnow().isoformat()}))
    except (WebSocketDisconnect, RuntimeError, ConnectionError):
        pass
    finally:
        ws_manager.disconnect(websocket)


# ── Scoring ────────────────────────────────────────────────────────────────────

@app.post("/score", response_model=ScoreResponse, tags=["Scoring"])
async def score_user(
    user_id:      str  = Query(..., example="U0042"),
    generate_llm: bool = Query(False, description="Generate a fresh Groq LLM risk summary"),
):
    """
    Full risk profile for a known user. If the user has been seen in the live
    stream, returns the blended (60% historical + 40% live) score.
    """
    return await asyncio.to_thread(score_user_by_id, user_id, generate_llm)


@app.post("/predict", response_model=PredictResponse, tags=["Scoring"])
async def predict(payload: RawFeaturePayload):
    """
    Score an arbitrary user from raw feature values. Features not supplied are
    set to the population median. Returns the calibrated score, tier and the
    features deviating most from the population.
    """
    return score_raw_features(payload)


# ── Alerts ─────────────────────────────────────────────────────────────────────

@app.get("/alerts", tags=["Alerts"])
async def list_alerts(
    tier:     Optional[str] = Query(None, description="CRITICAL/HIGH/MEDIUM/LOW"),
    sort_by:  str           = Query("calibrated_score"),
    page:     int           = Query(1, ge=1),
    per_page: int           = Query(20, ge=1, le=100),
):
    if registry.scores_df is None:
        raise HTTPException(status_code=503, detail="Scores not loaded")
    df = current_scores_df()
    if tier:
        df = df[df["alert_tier"] == tier.upper()]
    else:
        df = df[(df["ensemble_flagged"] == 1) | df["alert_tier"].isin(["CRITICAL", "HIGH"])]
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)

    total   = len(df)
    page_df = df.iloc[(page - 1) * per_page: page * per_page]
    results = []
    for row in page_df.to_dict("records"):
        uid = str(row["user_id"])
        s1f, s1v = safe(row, "shap_top1_feature"), safe(row, "shap_top1_value", 0.0)
        results.append({
            "user_id":          uid,
            "alert_tier":       row.get("alert_tier", "?"),
            "ensemble_score":   round(float(safe(row, "ensemble_score", 0.0)), 4),
            "calibrated_score": round(float(safe(row, "calibrated_score", 0.0)), 4),
            "if_score":         round(float(safe(row, "if_score", 0.0)), 4),
            "lof_score":        round(float(safe(row, "lof_score", 0.0)), 4),
            "shap_top1":        f"{s1f} ({float(s1v):+.3f})" if s1f else "—",
            "llm_summary":      registry.llm_summaries.get(uid, {}).get("text", ""),
            "has_live_score":   uid in stream.user_scores,
        })
    return {"total": total, "page": page, "per_page": per_page,
            "pages": max(1, math.ceil(total / per_page)), "results": results}


@app.get("/alerts/summary/stats", response_model=AlertSummary, tags=["Alerts"])
async def alert_summary():
    if registry.scores_df is None:
        raise HTTPException(status_code=503, detail="Scores not loaded")
    df = current_scores_df()
    tier_counts = df["alert_tier"].value_counts().to_dict()
    flagged_mask = (df["ensemble_flagged"] == 1) | df["alert_tier"].isin(["CRITICAL", "HIGH"])
    top_types = []
    try:
        labels_df = pd.read_csv(f"{DATA_DIR}/labels_eval.csv")
        flagged   = set(df.loc[flagged_mask, "user_id"].astype(str))
        fl        = labels_df[labels_df["user_id"].astype(str).isin(flagged)]
        tc = {}
        for t_str in fl["anomaly_types"].dropna():
            for t in str(t_str).split("|"):
                if t: tc[t] = tc.get(t, 0) + 1
        top_types = [{"type": k, "count": v} for k, v in sorted(tc.items(), key=lambda x: -x[1])[:10]]
    except Exception:
        pass
    return AlertSummary(
        total_users      = len(df),
        flagged_users    = int(flagged_mask.sum()),
        critical_count   = int(tier_counts.get("CRITICAL", 0)),
        high_count       = int(tier_counts.get("HIGH", 0)),
        medium_count     = int(tier_counts.get("MEDIUM", 0)),
        low_count        = int(tier_counts.get("LOW", 0)),
        recent_spikes    = len(stream.alert_queue),
        top_anomaly_types= top_types,
    )


@app.get("/alerts/summary/distribution", tags=["Alerts"])
async def score_distribution(bins: int = Query(20, ge=5, le=100)):
    """Histogram of calibrated scores for ALL users, plus the tier thresholds."""
    if registry.scores_df is None:
        raise HTTPException(status_code=503, detail="Scores not loaded")
    s = current_scores_df()["calibrated_score"].astype(float).clip(0, 1).values
    counts, edges = np.histogram(s, bins=bins, range=(0.0, 1.0))
    return {"bin_edges": [round(float(e), 4) for e in edges], "counts": counts.tolist(),
            "n_users": int(len(s)),
            "thresholds": {"CRITICAL": THRESH_CRITICAL, "HIGH": THRESH_HIGH, "MEDIUM": THRESH_MEDIUM}}


@app.get("/alerts/{user_id}", tags=["Alerts"])
async def get_alert_detail(user_id: str, generate_llm: bool = Query(False)):
    return await asyncio.to_thread(score_user_by_id, user_id, generate_llm)


# ── Streaming ──────────────────────────────────────────────────────────────────

@app.post("/stream/ingest", tags=["Streaming"])
async def ingest_event(event: EventPayload):
    """Ingest a single real-time event. Scoring is synchronous; WS push is non-blocking."""
    result = stream.ingest(event)
    return {"status": "accepted", "detail": result, "timestamp": datetime.utcnow().isoformat()}


@app.post("/stream/ingest/batch", tags=["Streaming"])
async def ingest_batch(events: List[EventPayload]):
    """Ingest a list of events in one call."""
    results = [stream.ingest(ev) for ev in events]
    return {"accepted": len(results), "results": results}


@app.get("/stream/status", tags=["Streaming"])
async def stream_status():
    return stream.get_status()


@app.post("/stream/simulate", tags=["Streaming"])
async def simulate_stream(
    n_events: int = Query(100, ge=1, le=5000),
    n_users:  int = Query(10,  ge=1, le=100),
):
    """
    Replay a random sample of REAL historical events (portal + trade logs) for
    n_users random known users, timestamped now. Known CRITICAL/HIGH users raise
    alerts; normal users stay quiet — unlike synthetic uniform-random noise.
    """
    import random
    ev_df = _load_replay_events()
    if ev_df is None or ev_df.empty:
        raise HTTPException(status_code=503, detail="Event logs not available for replay")
    users = random.sample(sorted(ev_df["user_id"].unique()), k=min(n_users, ev_df["user_id"].nunique()))
    sample = ev_df[ev_df["user_id"].isin(users)]
    sample = sample.sample(n=min(n_events, len(sample)), random_state=random.randint(0, 10**6)).sort_values("timestamp")
    now = datetime.utcnow().isoformat()
    for r in sample.to_dict("records"):
        stream.ingest(EventPayload(
            user_id=str(r["user_id"]), event_type=str(r["event_type"]), timestamp=now,
            ip_address=r.get("ip_address") if isinstance(r.get("ip_address"), str) else None,
            device_id=r.get("device_id") if isinstance(r.get("device_id"), str) else None,
            amount=_num(r.get("amount")), volume=_num(r.get("volume")), pnl=_num(r.get("pnl")),
            instrument=r.get("instrument") if isinstance(r.get("instrument"), str) else None,
        ))
    return {"simulated_events": len(sample), "users": users, "pipeline_status": stream.get_status()}


def _num(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


_replay_cache: Optional[pd.DataFrame] = None

def _load_replay_events() -> Optional[pd.DataFrame]:
    global _replay_cache
    if _replay_cache is not None:
        return _replay_cache
    parts = []
    try:
        p = pd.read_csv(f"{DATA_DIR}/portal_events.csv",
                        usecols=["user_id", "timestamp", "event_type", "ip_address", "device_id", "amount"])
        parts.append(p[p["event_type"].isin(["login", "login_failed", "deposit", "withdrawal", "page_view"])])
    except Exception as e:
        logger.warning(f"portal_events.csv unavailable for replay: {e}")
    try:
        t = pd.read_csv(f"{DATA_DIR}/trade_events.csv")
        t = t.rename(columns={"trade_volume": "volume"}) if "volume" not in t.columns else t
        t["event_type"] = "trade"
        keep = [c for c in ["user_id", "timestamp", "event_type", "ip_address", "volume", "pnl", "instrument"] if c in t.columns]
        parts.append(t[keep])
    except Exception as e:
        logger.warning(f"trade_events.csv unavailable for replay: {e}")
    _replay_cache = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _replay_cache


# ── Models ─────────────────────────────────────────────────────────────────────

@app.get("/models/info", tags=["Models"])
async def model_info():
    return {
        "models_loaded": {
            "isolation_forest": registry.if_bundle is not None,
            "lof":              registry.lof_bundle is not None,
            "platt":            registry.platt is not None,
            "bayesian_ensemble":registry.bayesian is not None,
        },
        "llm_backend":      f"Groq ({GROQ_MODEL})" if HAS_GROQ else "rule-based",
        "n_features_if":    registry.n_features,
        "n_base_features":  len(registry.scale_cols) if registry.scale_cols else 0,
        "ensemble_weights": registry.ensemble_weights,
        "live_scorer":      scorer.validation,
        "model_report":     registry.model_report,
        "load_errors":      registry.load_errors,
    }


@app.get("/features/list", tags=["Models"])
async def feature_list():
    if registry.scale_cols is None:
        raise HTTPException(status_code=503, detail="Scaler not loaded")
    return {"feature_count": len(registry.scale_cols), "features": registry.scale_cols}
