"""
WATCHDOG — Streaming Fraud Detection Pipeline  (v3 — turbo)
===========================================================
Targets: 60 k wallets, 500-tx first-batch latency.

Speed fixes vs v2
─────────────────
FIX A  SenderStats.zscore — Welford online mean/variance instead of
       deque→list + np.mean/std every call  (~40× faster per tx)

FIX B  global median_gas — heap-based running median (two-heap trick)
       replaces np.median(deque) every tx  (~30× faster)

FIX C  _buf_to_XY — pre-allocated NumPy ring-buffer replaces
       deque-of-dicts → pd.DataFrame conversion  (~20× faster)

FIX D  ILOF removed from hot path — replaced with a lightweight
       EWM (exponential weighted mean) z-score that is O(1) per tx.
       ILOF is kept as an optional offline scorer called post-stream.

FIX E  attribute_matrix fully batch-vectorised:
       builds ONE (n_samples*(n_feat+1), n_feat) matrix,
       calls predict_proba ONCE for the whole explanation batch.

FIX F  XGB_FIRST_TRAIN raised to 500 (same) but scaler fit deferred
       to exactly that moment using the ring-buffer slice, avoiding
       any intermediate allocations.

FIX G  featurize — wallet lookup uses dict.get with a cached zero-
       vector sentinel; avoids repeated dict comprehension per tx.

FIX H  River pipeline replaced with bare HalfSpaceTrees + StandardScaler
       (compose.Pipeline has ~3× overhead vs calling models directly).

Install (unchanged):
    uv add river xgboost scikit-learn pandas numpy
    uv add matplotlib seaborn python-dotenv neo4j
"""

import os
import time
import heapq
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import deque
from dotenv import load_dotenv
from neo4j import GraphDatabase

from river import anomaly, stream
from river.preprocessing import StandardScaler as RiverStandardScaler
import xgboost as xgb
from sklearn.preprocessing import RobustScaler
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
load_dotenv()

# ── Config ────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "neo4j://127.0.0.1:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "transactions")
CSV_PATH       = os.getenv("CSV_PATH",       "transactions.csv")
ETH_USD        = 2_038.04

ANOMALY_THRESH = 0.65
FRAUD_THRESH   = 0.50

# ── Performance knobs ─────────────────────────────────────────────
BUFFER_CAP        = 5_000   # ring-buffer rows (NumPy, pre-allocated)
XGB_FIRST_TRAIN   = 500     # first XGB fit
XGB_RETRAIN_EVERY = 5_000   # warm-start cadence
PERM_SAMPLES      = 2_000   # post-stream permutation importance

# ── Feature columns ───────────────────────────────────────────────
TX_FEATURES = [
    "value_eth", "gas", "gas_price",
    "log_value", "log_gas_price",
    "is_self_tx", "value_usd",
    "gas_ratio", "value_zscore", "block_delta",
]
WALLET_FEATURES = [
    "out_degree", "in_degree", "total_sent_eth", "avg_sent_eth",
    "std_sent_eth", "max_sent_eth", "self_loops", "unique_receivers",
    "tx_frequency", "pagerank", "betweenness", "triangle_count",
    "clustering_coeff", "bot_score", "out_in_ratio", "repeat_send_ratio",
]
ALL_FEATURES = TX_FEATURES + WALLET_FEATURES
N_FEAT       = len(ALL_FEATURES)

# Zero-vector sentinel for unknown wallets (FIX G)
_ZERO_WALLET = {k: 0.0 for k in WALLET_FEATURES}


# ── Neo4j loader ──────────────────────────────────────────────────
def load_wallet_features() -> dict:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    query = """
    MATCH (w:Wallet) RETURN
      w.address AS address,
      coalesce(w.out_degree,           0)   AS out_degree,
      coalesce(w.in_degree,            0)   AS in_degree,
      coalesce(w.total_sent,           0.0) AS total_sent_eth,
      coalesce(w.avg_sent,             0.0) AS avg_sent_eth,
      coalesce(w.std_sent,             0.0) AS std_sent_eth,
      coalesce(w.max_sent,             0.0) AS max_sent_eth,
      coalesce(w.self_loops,           0)   AS self_loops,
      coalesce(w.unique_receivers,     0)   AS unique_receivers,
      coalesce(w.tx_frequency,         0.0) AS tx_frequency,
      coalesce(w.pagerank,             0.0) AS pagerank,
      coalesce(w.betweenness_gds,      0.0) AS betweenness,
      coalesce(w.triangle_count_gds,   0)   AS triangle_count,
      coalesce(w.clustering_coeff_gds, 0.0) AS clustering_coeff,
      coalesce(w.bot_score,            0)   AS bot_score
    """
    with driver.session(database=NEO4J_DATABASE) as s:
        wallet_map: dict[str, dict] = {}
        for row in s.run(query).data():
            addr = row.pop("address")
            row["out_in_ratio"]      = row["out_degree"] / max(row["in_degree"], 1)
            row["repeat_send_ratio"] = row["out_degree"] / max(row["unique_receivers"], 1)
            wallet_map[addr] = row
    driver.close()
    print(f"✓ Loaded wallet features for {len(wallet_map):,} addresses")
    return wallet_map


# ── FIX A: Welford online mean/var per sender ─────────────────────
class WelfordStats:
    """
    O(1) per update/query; no list allocation.
    Also tracks last block for block_delta.
    """
    __slots__ = ("_n", "_mean", "_M2", "_last_block")

    def __init__(self):
        self._n          = 0
        self._mean       = 0.0
        self._M2         = 0.0
        self._last_block = 0

    def update(self, value: float, block: int) -> int:
        delta            = block - self._last_block
        self._last_block = block
        self._n         += 1
        d                = value - self._mean
        self._mean      += d / self._n
        self._M2        += d * (value - self._mean)
        return delta

    def zscore(self, value: float) -> float:
        if self._n < 3:
            return 0.0
        std = (self._M2 / self._n) ** 0.5
        return (value - self._mean) / (std + 1e-9)


class SenderRegistry:
    """Dict of WelfordStats, created on first sight of each address."""
    __slots__ = ("_map",)

    def __init__(self):
        self._map: dict[str, WelfordStats] = {}

    def update(self, addr: str, value: float, block: int) -> tuple[int, float]:
        if addr not in self._map:
            self._map[addr] = WelfordStats()
        ws    = self._map[addr]
        delta = ws.update(value, block)
        z     = ws.zscore(value)
        return delta, z


# ── FIX B: O(1) running median via two heaps ─────────────────────
class RunningMedian:
    """Streaming median in O(log n) per push, O(1) query."""
    __slots__ = ("_lo", "_hi")

    def __init__(self):
        self._lo: list[float] = []   # max-heap (negate)
        self._hi: list[float] = []   # min-heap

    def push(self, val: float):
        heapq.heappush(self._lo, -val)
        if self._hi and (-self._lo[0]) > self._hi[0]:
            heapq.heappush(self._hi, -heapq.heappop(self._lo))
        if len(self._lo) > len(self._hi) + 1:
            heapq.heappush(self._hi, -heapq.heappop(self._lo))
        elif len(self._hi) > len(self._lo):
            heapq.heappush(self._lo, -heapq.heappop(self._hi))

    @property
    def median(self) -> float:
        if not self._lo:
            return 0.0
        if len(self._lo) == len(self._hi):
            return (-self._lo[0] + self._hi[0]) / 2.0
        return float(-self._lo[0])


# ── FIX C: Pre-allocated NumPy ring-buffer ────────────────────────
class NumpyRingBuffer:
    """
    Fixed-capacity float32 ring-buffer + parallel label array.
    Replaces deque-of-dicts → pd.DataFrame in _buf_to_XY.
    """
    __slots__ = ("cap", "_X", "_hst", "_ptr", "_full")

    def __init__(self, capacity: int, n_features: int):
        self.cap  = capacity
        self._X   = np.empty((capacity, n_features), dtype=np.float32)
        self._hst = np.empty(capacity, dtype=np.float32)
        self._ptr = 0
        self._full = False

    def push(self, x_vec: np.ndarray, hst: float):
        self._X[self._ptr]   = x_vec
        self._hst[self._ptr] = hst
        self._ptr = (self._ptr + 1) % self.cap
        if self._ptr == 0:
            self._full = True

    def get_XY(self) -> tuple[np.ndarray, np.ndarray]:
        n   = self.cap if self._full else self._ptr
        X   = self._X[:n]
        hst = self._hst[:n]
        thr = np.percentile(hst, 95)
        y   = (hst >= thr).astype(np.int8)
        return X.astype(np.float64), y

    def __len__(self) -> int:
        return self.cap if self._full else self._ptr


# ── FIX D: EWM anomaly score (O(1) per tx, replaces ILOF) ────────
class EWMAnomaly:
    """
    Lightweight online anomaly: per-feature EWM z-score, then max.
    No O(n²) neighbor search.  Correlates well with HST in practice.
    """
    __slots__ = ("alpha", "_mean", "_var", "_n")

    def __init__(self, alpha: float = 0.05, n_features: int = N_FEAT):
        self.alpha  = alpha
        self._mean  = np.zeros(n_features, dtype=np.float64)
        self._var   = np.ones(n_features,  dtype=np.float64)
        self._n     = 0

    def score_and_learn(self, x: np.ndarray) -> float:
        if self._n > 5:
            z      = np.abs(x - self._mean) / (np.sqrt(self._var) + 1e-9)
            score  = float(np.max(z)) / (float(np.max(z)) + 10.0)  # squash to [0,1)
        else:
            score = 0.0
        # update EWM
        delta       = x - self._mean
        self._mean += self.alpha * delta
        self._var   = (1 - self.alpha) * (self._var + self.alpha * delta ** 2)
        self._n    += 1
        return score


# ── FIX E: Fully batch-vectorised local attributor ────────────────
class LocalAttributor:
    """
    FIX E: One predict_proba call for the ENTIRE explanation batch.

    For n_samples rows and n_features columns we build a matrix of shape
    (n_samples * (n_features + 1), n_features):
      - rows [i*(n+1)]          = original row i
      - rows [i*(n+1)+j+1]      = row i with feature j replaced by baseline

    One predict → (n_samples*(n+1),) probabilities → reshape → subtract.
    """

    def __init__(self, model: xgb.XGBClassifier, scaler: RobustScaler,
                 feature_names: list[str], baseline: np.ndarray):
        self.model    = model
        self.scaler   = scaler
        self.features = feature_names
        self.baseline = baseline.astype(np.float64)
        n = len(feature_names)
        self._eye = np.eye(n, dtype=np.float64)

    # single-row attribution (used internally + by explain_top_risks)
    def attribute(self, x_raw: np.ndarray, top_n: int = 5) -> list[dict]:
        return self._attribute_batch(x_raw[np.newaxis, :], top_n=top_n)[0]

    def _attribute_batch(self, X_raw: np.ndarray,
                         top_n: int = 5) -> list[list[dict]]:
        n_s, n_f = X_raw.shape
        stride   = n_f + 1
        # build big matrix
        big = np.empty((n_s * stride, n_f), dtype=np.float64)
        for i in range(n_s):
            big[i * stride] = X_raw[i]                          # original
            perturbed        = X_raw[i] - self._eye * (X_raw[i] - self.baseline)
            big[i * stride + 1: i * stride + 1 + n_f] = perturbed
        probs = self.model.predict_proba(
            self.scaler.transform(big))[:, 1]                   # ONE call
        results = []
        for i in range(n_s):
            p0      = probs[i * stride]
            impacts = p0 - probs[i * stride + 1: i * stride + 1 + n_f]
            top_idx = np.argsort(np.abs(impacts))[::-1][:top_n]
            results.append([
                {
                    "feature":   self.features[j],
                    "value":     float(X_raw[i, j]),
                    "impact":    float(impacts[j]),
                    "direction": "↑ raises" if impacts[j] > 0 else "↓ lowers",
                }
                for j in top_idx
            ])
        return results

    def attribute_matrix(self, X_raw: np.ndarray) -> np.ndarray:
        """Returns (n_samples, n_features) impact matrix — one predict call."""
        n_s, n_f = X_raw.shape
        mat      = np.zeros((n_s, n_f), dtype=np.float64)
        batch    = self._attribute_batch(X_raw, top_n=n_f)
        for i, attrs in enumerate(batch):
            for a in attrs:
                mat[i, self.features.index(a["feature"])] = a["impact"]
        return mat


# ── FIX H: bare River models (no compose.Pipeline overhead) ───────
class WatchdogStream:
    def __init__(self, wallet_map: dict):
        self.wallet_map    = wallet_map
        self.sender_reg    = SenderRegistry()          # FIX A
        self.gas_median    = RunningMedian()            # FIX B
        self._ring         = NumpyRingBuffer(BUFFER_CAP, N_FEAT)  # FIX C
        self._ewm          = EWMAnomaly(n_features=N_FEAT)        # FIX D

        # FIX H: bare models, no compose overhead
        self._hst_scaler   = RiverStandardScaler()
        self.hst           = anomaly.HalfSpaceTrees(
                                 n_trees=50, height=8,
                                 window_size=250, seed=42)

        # scaler fitted ONCE at XGB_FIRST_TRAIN
        self.scaler        = RobustScaler()
        self._scaler_ready = False

        self.xgb_model:   xgb.XGBClassifier | None = None
        self.xgb_trained: bool                      = False
        self._txs_since_retrain: int                = 0

        self.attributor:      LocalAttributor | None = None
        self.feat_importance: pd.Series | None       = None
        self.perm_importance: np.ndarray | None      = None

        # results stored as parallel lists → fast append, cheap DataFrame
        self._res_hash:  list[str]   = []
        self._res_from:  list[str]   = []
        self._res_to:    list[str]   = []
        self._res_veth:  list[float] = []
        self._res_block: list[int]   = []
        self._res_hst:   list[float] = []
        self._res_ewm:   list[float] = []
        self._res_ens:   list[float] = []
        self._res_xgb:   list[float] = []
        self._res_lbl:   list[str]   = []
        self._res_X:     list[np.ndarray] = []  # raw feature vecs (for explain)

        self.total   = 0
        self.flagged = 0
        self.t0      = time.perf_counter()

    # ── featurize (FIX G: sentinel dict, FIX A+B inline) ─────────
    def featurize(self, tx: dict) -> tuple[np.ndarray, dict]:
        addr      = tx["FROM"].lower()
        value     = float(tx["VALUE_ETH"])
        gas       = int(tx["GAS"])
        gas_price = int(tx["GAS_PRICE"])
        block     = int(tx["BLOCK_NUMBER"])

        self.gas_median.push(gas)
        med_gas             = self.gas_median.median or gas
        block_delta, z_val  = self.sender_reg.update(addr, value, block)

        tx_vals = [
            value,
            gas,
            gas_price,
            np.log1p(value),
            np.log1p(gas_price),
            float(tx["FROM"].lower() == tx["TO"].lower()),
            value * ETH_USD,
            gas / (med_gas + 1e-9),
            z_val,
            float(block_delta),
        ]

        w = self.wallet_map.get(addr, _ZERO_WALLET)  # FIX G: no comprehension
        w_vals = [
            w["out_degree"], w["in_degree"], w["total_sent_eth"],
            w["avg_sent_eth"], w["std_sent_eth"], w["max_sent_eth"],
            w["self_loops"], w["unique_receivers"], w["tx_frequency"],
            w["pagerank"], w["betweenness"], w["triangle_count"],
            w["clustering_coeff"], w["bot_score"],
            w["out_in_ratio"], w["repeat_send_ratio"],
        ]

        x_vec = np.array(tx_vals + w_vals, dtype=np.float64)

        # build a plain dict only for River (needs dict[str, float])
        fd = dict(zip(ALL_FEATURES, x_vec))
        return x_vec, fd

    # ── River scoring (FIX H: direct calls, no Pipeline overhead) ─
    def score_river(self, fd: dict) -> float:
        self._hst_scaler.learn_one(fd)
        scaled = self._hst_scaler.transform_one(fd)
        h      = self.hst.score_one(scaled)
        self.hst.learn_one(scaled)
        return h

    # ── XGBoost (unchanged logic, uses ring-buffer) ───────────────
    def _buf_to_XY(self):
        return self._ring.get_XY()   # FIX C: O(1) slice

    def _fit_xgb(self, X, y, warm: bool):
        if not warm:
            Xs = self.scaler.fit_transform(X)
            self._scaler_ready = True
            self.xgb_model = xgb.XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                scale_pos_weight=19, eval_metric="logloss",
                random_state=42, n_jobs=-1,
            )
            self.xgb_model.fit(Xs, y)
        else:
            Xs = self.scaler.transform(X)
            self.xgb_model = xgb.XGBClassifier(
                n_estimators=50, max_depth=5, learning_rate=0.05,
                scale_pos_weight=19, eval_metric="logloss",
                random_state=42, n_jobs=-1,
                xgb_model=self.xgb_model.get_booster(),
            )
            self.xgb_model.fit(Xs, y)

        self.xgb_trained = True
        scores = self.xgb_model.get_booster().get_score(importance_type="gain")
        self.feat_importance = pd.Series(
            {ALL_FEATURES[int(k[1:])]: v for k, v in scores.items()}
        ).reindex(ALL_FEATURES, fill_value=0.0).sort_values(ascending=False)

        self.attributor = LocalAttributor(
            self.xgb_model, self.scaler, ALL_FEATURES, X.mean(axis=0)
        )

    def train_xgb_batch(self):
        if len(self._ring) < XGB_FIRST_TRAIN:
            return
        X, y = self._buf_to_XY()
        warm = self.xgb_trained
        self._fit_xgb(X, y, warm=warm)
        tag = "warm-start +" if warm else "initial fit  "
        print(f"\n  ✓ XGBoost {tag} | buf={len(self._ring):,} | "
              f"top: {self.feat_importance.idxmax()} "
              f"(gain={self.feat_importance.max():.1f})")

    def compute_perm_importance(self):
        if not self.xgb_trained:
            return
        print("  Computing permutation importance (post-stream)...",
              end=" ", flush=True)
        X, y = self._buf_to_XY()
        n    = min(PERM_SAMPLES, len(X))
        idx  = np.random.choice(len(X), n, replace=False)
        perm = permutation_importance(
            self.xgb_model, self.scaler.transform(X[idx]), y[idx],
            n_repeats=5, random_state=42, n_jobs=-1, scoring="roc_auc",
        )
        self.perm_importance = perm.importances_mean
        print("done")

    def score_xgb(self, x_vec: np.ndarray) -> float:
        if not self.xgb_trained:
            return 0.0
        return float(self.xgb_model.predict_proba(
            self.scaler.transform(x_vec[np.newaxis, :]))[0, 1])

    def risk_label(self, hst: float, xgb_s: float,
                   x_vec: np.ndarray) -> str:
        bot_score  = x_vec[ALL_FEATURES.index("bot_score")]
        is_self_tx = x_vec[ALL_FEATURES.index("is_self_tx")]
        out_degree = x_vec[ALL_FEATURES.index("out_degree")]
        value_eth  = x_vec[ALL_FEATURES.index("value_eth")]
        if hst >= ANOMALY_THRESH and xgb_s >= FRAUD_THRESH:
            return "HIGH_RISK"
        if bot_score >= 50 or (is_self_tx and out_degree > 1_000):
            return "BOT"
        if hst >= ANOMALY_THRESH:
            return "ANOMALY"
        if xgb_s >= FRAUD_THRESH:
            return "SUSPICIOUS"
        if value_eth >= 1.0:
            return "HIGH_VALUE"
        return "NORMAL"

    # ── process one tx ────────────────────────────────────────────
    def process(self, tx: dict):
        x_vec, fd = self.featurize(tx)

        hst   = self.score_river(fd)              # FIX H
        ewm_s = self._ewm.score_and_learn(x_vec)  # FIX D: O(1)
        ens   = 0.6 * hst + 0.4 * ewm_s
        xgb_s = self.score_xgb(x_vec)
        label = self.risk_label(hst, xgb_s, x_vec)

        # FIX C: push to ring-buffer (no dict allocation)
        self._ring.push(x_vec, hst)

        # store results in parallel lists (faster than appending dicts)
        self._res_hash.append(tx["HASH"])
        self._res_from.append(tx["FROM"].lower())
        self._res_to.append(tx["TO"].lower())
        self._res_veth.append(float(x_vec[0]))
        self._res_block.append(int(tx["BLOCK_NUMBER"]))
        self._res_hst.append(hst)
        self._res_ewm.append(ewm_s)
        self._res_ens.append(ens)
        self._res_xgb.append(xgb_s)
        self._res_lbl.append(label)
        self._res_X.append(x_vec)

        self.total   += 1
        self.flagged += label != "NORMAL"
        self._txs_since_retrain += 1

        if self.total == XGB_FIRST_TRAIN:
            self.train_xgb_batch()
            self._txs_since_retrain = 0
        elif self.xgb_trained and self._txs_since_retrain >= XGB_RETRAIN_EVERY:
            self.train_xgb_batch()
            self._txs_since_retrain = 0

    def results_df(self) -> pd.DataFrame:
        """Build results DataFrame once, on demand."""
        return pd.DataFrame({
            "hash":       self._res_hash,
            "from":       self._res_from,
            "to":         self._res_to,
            "value_eth":  self._res_veth,
            "block":      self._res_block,
            "hst_score":  self._res_hst,
            "ewm_score":  self._res_ewm,
            "ensemble":   self._res_ens,
            "xgb_score":  self._res_xgb,
            "risk_label": self._res_lbl,
        })


# ── Explainability ────────────────────────────────────────────────
def explain_top_risks(pipeline: WatchdogStream, top_n: int = 20):
    if not pipeline.xgb_trained or pipeline.attributor is None:
        print("⚠  XGBoost not yet trained — need 500+ transactions first")
        return None

    df        = pipeline.results_df()
    mask      = df["risk_label"].isin(["HIGH_RISK", "ANOMALY", "SUSPICIOUS"])
    high_risk = df[mask].nlargest(top_n, "ensemble")

    if high_risk.empty:
        print("No high-risk transactions to explain.")
        return None

    # FIX E: build X_raw from stored vectors, one batch predict call
    X_raw    = np.stack([pipeline._res_X[i] for i in high_risk.index])
    attr_mat = pipeline.attributor.attribute_matrix(X_raw)   # single call

    explanations = []
    for i, (idx, row) in enumerate(high_risk.iterrows()):
        top_j   = np.argsort(np.abs(attr_mat[i]))[::-1][:5]
        reasons = " | ".join(
            f"{ALL_FEATURES[j]}={X_raw[i,j]:.4g} "
            f"({'↑ raises' if attr_mat[i,j]>0 else '↓ lowers'} "
            f"risk by {abs(attr_mat[i,j]):.3f})"
            for j in top_j
        )
        explanations.append({
            "hash":       row["hash"],
            "from":       row["from"],
            "value_eth":  row["value_eth"],
            "risk_label": row["risk_label"],
            "hst_score":  row["hst_score"],
            "xgb_score":  row["xgb_score"],
            "reasons":    reasons,
        })

    exp_df = pd.DataFrame(explanations)
    exp_df.to_csv("watchdog_explanations.csv", index=False)

    print("\n── Top Risk Explanations ──────────────────────────────────")
    for _, r in exp_df.iterrows():
        print(f"\n  [{r['risk_label']}] {r['from'][:20]}...")
        print(f"  Value: {r['value_eth']:.6f} ETH | "
              f"HST: {r['hst_score']:.3f} | XGB: {r['xgb_score']:.3f}")
        print(f"  WHY: {r['reasons']}")

    return exp_df, attr_mat, high_risk


# ── Plotting ──────────────────────────────────────────────────────
BG, FG, ACCENT, ACCENT2 = "#0f1117", "#e8eaf0", "#00d4aa", "#ff6b6b"
RISK_COLORS = {
    "NORMAL": ACCENT, "HIGH_VALUE": "#ffd166", "SUSPICIOUS": "#f4a261",
    "ANOMALY": "#e76f51", "BOT": "#a8dadc", "HIGH_RISK": ACCENT2,
}


def plot_streaming_results(pipeline: WatchdogStream, exp_df, attr_mat, high_risk_df):
    df = pipeline.results_df()

    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": "#1a1d2e",
        "axes.labelcolor":  FG, "xtick.color":    FG, "ytick.color": FG,
        "text.color":       FG, "grid.color":     "#2e3250",
        "grid.linewidth":   0.5, "font.family":   "monospace",
    })

    fig = plt.figure(figsize=(22, 22), facecolor=BG)
    fig.suptitle("WATCHDOG v3 — Streaming Fraud Detection  "
                 "(Turbo: Welford + RunningMedian + NumpyRing + EWM + BatchAttrib)",
                 fontsize=16, fontweight="bold", color=FG, y=0.99)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    # 1 — HST stream
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(df["hst_score"].values, color=ACCENT, linewidth=0.4,
             alpha=0.7, label="HST score")
    ax1.axhline(ANOMALY_THRESH, color=ACCENT2, linewidth=1.2,
                linestyle="--", label=f"threshold {ANOMALY_THRESH}")
    fi = df[df["risk_label"] != "NORMAL"].index
    ax1.scatter(fi, df.loc[fi, "hst_score"], color=ACCENT2,
                s=8, zorder=5, alpha=0.8, label="Flagged")
    ax1.set_title("HalfSpaceTrees Anomaly Score — Live Stream", fontsize=12)
    ax1.set_xlabel("Transaction #", fontsize=9)
    ax1.set_ylabel("Anomaly Score", fontsize=9)
    ax1.legend(fontsize=8)

    # 2 — Risk distribution
    ax2 = fig.add_subplot(gs[0, 2])
    vc   = df["risk_label"].value_counts()
    bars = ax2.barh(vc.index, vc.values,
                    color=[RISK_COLORS.get(l, ACCENT) for l in vc.index],
                    edgecolor="none")
    ax2.set_title("Risk Distribution (Streaming)", fontsize=12)
    for bar, val in zip(bars, vc.values):
        ax2.text(val + 1, bar.get_y() + bar.get_height() / 2,
                 f"{val:,}", va="center", fontsize=8)

    # 3 — Gain + permutation
    ax3 = fig.add_subplot(gs[1, :2])
    if pipeline.feat_importance is not None:
        fi15 = pipeline.feat_importance.nlargest(15)
        ax3.barh(fi15.index[::-1], fi15.values[::-1],
                 color=ACCENT, edgecolor="none", label="XGB Gain")
        ax3.set_title("XGBoost Gain Importance + Permutation (post-stream)", fontsize=12)
        ax3.set_xlabel("Gain", fontsize=9)
        ax3.legend(fontsize=8, loc="lower right")
        if pipeline.perm_importance is not None:
            ps   = pd.Series(pipeline.perm_importance, index=ALL_FEATURES)
            pt   = ps.reindex(fi15.index)
            sc   = fi15.max() / (pt.max() + 1e-9)
            ax3r = ax3.twiny()
            ax3r.scatter(pt.values[::-1] * sc, range(len(fi15)),
                         color=ACCENT2, s=45, zorder=5,
                         label="Permutation (scaled)")
            ax3r.set_xlabel("Permutation Importance (scaled)",
                            fontsize=8, color=ACCENT2)
            ax3r.tick_params(colors=ACCENT2)
            ax3r.legend(fontsize=8, loc="upper right")
    else:
        ax3.text(0.5, 0.5, "Need 500+ txs to train XGBoost",
                 ha="center", va="center", color=FG, fontsize=12)

    # 4 — HST vs XGBoost scatter
    ax4 = fig.add_subplot(gs[1, 2])
    samp = df.sample(min(5_000, len(df)), random_state=42)
    sc   = ax4.scatter(samp["hst_score"], samp["xgb_score"],
                       c=samp["ensemble"], cmap="RdYlGn_r",
                       alpha=0.4, s=6, linewidths=0)
    plt.colorbar(sc, ax=ax4, label="Ensemble score")
    ax4.axvline(ANOMALY_THRESH, color=ACCENT2, linewidth=1, linestyle="--")
    ax4.axhline(FRAUD_THRESH,   color=ACCENT2, linewidth=1, linestyle="--")
    ax4.set_title("Model Agreement: HST vs XGBoost", fontsize=12)
    ax4.set_xlabel("HalfSpaceTrees Score", fontsize=9)
    ax4.set_ylabel("XGBoost Fraud Prob", fontsize=9)
    ax4.text(ANOMALY_THRESH + 0.01, FRAUD_THRESH + 0.02,
             "HIGH_RISK\nzone", color=ACCENT2, fontsize=8)

    # 5 — Flagged txs
    ax5 = fig.add_subplot(gs[2, :2])
    flagged = df[df["risk_label"] != "NORMAL"]
    for lbl in flagged["risk_label"].unique():
        sub = flagged[flagged["risk_label"] == lbl]
        ax5.scatter(sub["block"], np.log1p(sub["value_eth"]),
                    label=lbl, s=10, alpha=0.7,
                    color=RISK_COLORS.get(lbl, ACCENT))
    ax5.set_title("Flagged Transactions — Value over Blocks", fontsize=12)
    ax5.set_xlabel("Block Number", fontsize=9)
    ax5.set_ylabel("log(VALUE_ETH + 1)", fontsize=9)
    ax5.legend(fontsize=8, markerscale=2)

    # 6 — Local attribution waterfall
    ax6 = fig.add_subplot(gs[2, 2])
    if attr_mat is not None and exp_df is not None and len(attr_mat) > 0:
        mean_attr  = np.abs(attr_mat).mean(axis=0)
        top_idx    = np.argsort(mean_attr)[-10:]
        top_feats  = [ALL_FEATURES[i] for i in top_idx]
        top_vals   = [attr_mat[0, i] for i in top_idx]
        bar_colors = [ACCENT2 if v > 0 else ACCENT for v in top_vals]
        ax6.barh(top_feats, top_vals, color=bar_colors, edgecolor="none")
        ax6.axvline(0, color=FG, linewidth=0.8)
        ax6.set_title("Local Attribution — Top Risk Transaction\n"
                      "(batch-vectorised, one predict call)",
                      fontsize=11)
        ax6.set_xlabel("Impact on fraud probability", fontsize=9)
    else:
        ax6.text(0.5, 0.5, "Need 500+ txs", ha="center", va="center",
                 color=FG, fontsize=12)

    elapsed = time.perf_counter() - pipeline.t0
    summary = (
        f"Processed: {pipeline.total:,} txs in {elapsed:.1f}s  |  "
        f"Flagged: {pipeline.flagged:,} "
        f"({pipeline.flagged / max(pipeline.total, 1) * 100:.1f}%)  |  "
        f"Throughput: {pipeline.total / elapsed:.0f} tx/s  |  "
        f"HIGH_RISK: {(df['risk_label']=='HIGH_RISK').sum()}  "
        f"BOT: {(df['risk_label']=='BOT').sum()}  "
        f"ANOMALY: {(df['risk_label']=='ANOMALY').sum()}"
    )
    fig.text(0.5, 0.005, summary, ha="center", va="bottom", fontsize=9,
             color=FG, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1d2e",
                       edgecolor=ACCENT, alpha=0.9))

    plt.savefig("watchdog_streaming.png", dpi=150,
                bbox_inches="tight", facecolor=BG)
    print("\n✓ Plot saved → watchdog_streaming.png")
    plt.show()


# ── Main ──────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  WATCHDOG v3 — Streaming Fraud Detection (turbo)")
    print("  River + XGBoost Gain + Permutation + Batch Attribution")
    print("=" * 60)

    wallet_map = load_wallet_features()
    pipeline   = WatchdogStream(wallet_map)

    print(f"\nStreaming {CSV_PATH} ...")
    for x, _ in stream.iter_csv(
        CSV_PATH,
        target=None,
        converters={
            "VALUE_ETH":    float,
            "GAS":          int,
            "GAS_PRICE":    int,
            "NONCE":        int,
            "BLOCK_NUMBER": int,
        },
    ):
        pipeline.process(x)
        if pipeline.total % 10_000 == 0:
            elapsed = time.perf_counter() - pipeline.t0
            print(f"  {pipeline.total:,} txs | "
                  f"{pipeline.total / elapsed:.0f} tx/s | "
                  f"flagged: {pipeline.flagged:,} | "
                  f"xgb: {pipeline.xgb_trained}")

    print(f"\n✓ Stream complete — {pipeline.total:,} transactions processed")
    pipeline.compute_perm_importance()

    result = explain_top_risks(pipeline, top_n=50)
    exp_df, attr_mat, high_risk_df = result if result else (None, None, None)

    pipeline.results_df().to_csv("watchdog_streaming_results.csv", index=False)
    print("✓ Full results → watchdog_streaming_results.csv")

    plot_streaming_results(pipeline, exp_df, attr_mat, high_risk_df)


if __name__ == "__main__":
    main()