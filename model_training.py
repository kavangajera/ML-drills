"""
WATCHDOG — Fraud & Bot Detection ML Pipeline
=============================================
1. Pulls enriched features from Neo4j (post-GDS)
2. Engineers additional features
3. Trains Isolation Forest (unsupervised anomaly)
4. Trains XGBoost (semi-supervised high-value fraud)
5. Trains HDBSCAN (bot cluster detection)
6. Writes predictions back to Neo4j
7. Plots results
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from dotenv import load_dotenv
from neo4j import GraphDatabase

# ML
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
import xgboost as xgb

try:
    import hdbscan
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False
    print("⚠  hdbscan not installed — bot clustering will use KMeans fallback")
    from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
load_dotenv()

# ── Config ────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "neo4j://127.0.0.1:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "transactions")
ETH_USD        = 2038.04
HIGH_VALUE_ETH = 1.0        # threshold for "high-value" label
BOT_NONCE_MIN  = 10000      # nonce proxy via out_degree

# ── Cypher to pull features ───────────────────────────────────────
FEATURE_QUERY = """
MATCH (w:Wallet)
RETURN
  w.address            AS address,
  coalesce(w.out_degree,        0)   AS out_degree,
  coalesce(w.in_degree,         0)   AS in_degree,
  coalesce(w.total_sent,        0.0) AS total_sent_eth,
  coalesce(w.total_received,    0.0) AS total_received_eth,
  coalesce(w.avg_sent,          0.0) AS avg_sent_eth,
  coalesce(w.std_sent,          0.0) AS std_sent_eth,
  coalesce(w.max_sent,          0.0) AS max_sent_eth,
  coalesce(w.avg_received,      0.0) AS avg_received_eth,
  coalesce(w.max_received,      0.0) AS max_received_eth,
  coalesce(w.self_loops,        0)   AS self_loops,
  coalesce(w.unique_receivers,  0)   AS unique_receivers,
  coalesce(w.unique_senders,    0)   AS unique_senders,
  coalesce(w.block_span,        0)   AS block_span,
  coalesce(w.tx_frequency,      0.0) AS tx_frequency,
  coalesce(w.avg_gas_price,     0.0) AS avg_gas_price,
  coalesce(w.pagerank,          0.0) AS pagerank,
  coalesce(w.degree_centrality, 0.0) AS degree_centrality,
  coalesce(w.betweenness,       0.0) AS betweenness,
  coalesce(w.triangle_count,    0)   AS triangle_count,
  coalesce(w.clustering_coeff,  0.0) AS clustering_coeff,
  coalesce(w.community_louvain, -1)  AS community_louvain
"""

WRITE_PREDICTIONS = """
UNWIND $rows AS row
MATCH (w:Wallet {address: row.address})
SET   w.anomaly_score      = row.anomaly_score,
      w.is_anomaly          = row.is_anomaly,
      w.bot_cluster         = row.bot_cluster,
      w.fraud_score         = row.fraud_score,
      w.risk_label          = row.risk_label
"""

# ── Load data ─────────────────────────────────────────────────────
def load_features() -> pd.DataFrame:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session(database=NEO4J_DATABASE) as s:
        result = s.run(FEATURE_QUERY)
        df = pd.DataFrame(result.data())
    driver.close()
    print(f"✓ Loaded {len(df):,} wallets from Neo4j")
    return df


# ── Feature engineering ───────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    eps = 1e-9

    df["out_in_ratio"]       = df["out_degree"]  / (df["in_degree"] + eps)
    df["recv_send_ratio"]    = df["total_received_eth"] / (df["total_sent_eth"] + eps)
    df["repeat_send_ratio"]  = df["out_degree"]  / (df["unique_receivers"] + eps)
    df["value_concentration"]= df["max_sent_eth"] / (df["total_sent_eth"] + eps)
    df["gas_anomaly"]        = df["avg_gas_price"] / (df["avg_gas_price"].median() + eps)
    df["log_total_sent"]     = np.log1p(df["total_sent_eth"])
    df["log_tx_frequency"]   = np.log1p(df["tx_frequency"])
    df["log_pagerank"]       = np.log1p(df["pagerank"])
    df["log_betweenness"]    = np.log1p(df["betweenness"])
    df["self_loop_ratio"]    = df["self_loops"] / (df["out_degree"] + eps)
    df["total_volume_usd"]   = df["total_sent_eth"] * ETH_USD

    # Heuristic labels (for XGBoost semi-supervision)
    df["is_high_value"] = (df["max_sent_eth"] >= HIGH_VALUE_ETH).astype(int)
    df["is_bot_heuristic"] = (
        (df["self_loops"] > 0) |
        (df["out_degree"] > BOT_NONCE_MIN) |
        (df["tx_frequency"] > df["tx_frequency"].quantile(0.99))
    ).astype(int)

    return df


FEATURE_COLS = [
    "out_degree", "in_degree", "total_sent_eth", "total_received_eth",
    "avg_sent_eth", "std_sent_eth", "max_sent_eth", "self_loops",
    "unique_receivers", "unique_senders", "block_span", "tx_frequency",
    "avg_gas_price", "pagerank", "degree_centrality", "betweenness",
    "triangle_count", "clustering_coeff",
    "out_in_ratio", "recv_send_ratio", "repeat_send_ratio",
    "value_concentration", "gas_anomaly", "log_total_sent",
    "log_tx_frequency", "log_pagerank", "log_betweenness", "self_loop_ratio"
]


# ── Model 1: Isolation Forest — anomaly detection ─────────────────
def run_isolation_forest(X_scaled: np.ndarray) -> tuple:
    print("\n[1/3] Isolation Forest — anomaly detection ...")
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,   # expect ~5% anomalies
        random_state=42,
        n_jobs=-1
    )
    preds  = iso.fit_predict(X_scaled)          # -1 = anomaly, 1 = normal
    scores = iso.decision_function(X_scaled)    # lower = more anomalous
    print(f"   Anomalies detected: {(preds == -1).sum():,} / {len(preds):,}")
    return preds, scores


# ── Model 2: XGBoost — high-value fraud scoring ───────────────────
def run_xgboost(X_scaled: np.ndarray, y: np.ndarray) -> np.ndarray:
    print("\n[2/3] XGBoost — high-value / fraud scoring ...")
    scale_pos = max(1, (y == 0).sum() / (y == 1).sum() + 1)
    clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_scaled, y)
    fraud_prob = clf.predict_proba(X_scaled)[:, 1]
    print(f"   Mean fraud score: {fraud_prob.mean():.4f}  |  Max: {fraud_prob.max():.4f}")
    return fraud_prob, clf


# ── Model 3: HDBSCAN / KMeans — bot cluster detection ────────────
def run_clustering(X_scaled: np.ndarray) -> np.ndarray:
    print("\n[3/3] Bot clustering ...")
    if HAS_HDBSCAN:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=10,
            min_samples=5,
            metric="euclidean"
        )
        labels = clusterer.fit_predict(X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"   HDBSCAN clusters: {n_clusters}  |  Noise points: {(labels==-1).sum():,}")
    else:
        km = KMeans(n_clusters=8, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        print(f"   KMeans clusters: 8")
    return labels


# ── Risk label assignment ─────────────────────────────────────────
def assign_risk(row) -> str:
    if row["is_anomaly"] == -1 and row["fraud_score"] > 0.7:
        return "HIGH_RISK"
    if row["is_bot_heuristic"] == 1:
        return "BOT"
    if row["is_anomaly"] == -1:
        return "ANOMALY"
    if row["fraud_score"] > 0.5:
        return "SUSPICIOUS"
    if row["is_high_value"] == 1:
        return "HIGH_VALUE"
    return "NORMAL"


# ── Write back to Neo4j ───────────────────────────────────────────
def write_back(df: pd.DataFrame):
    rows = df[["address", "anomaly_score", "is_anomaly",
               "bot_cluster", "fraud_score", "risk_label"]].to_dict("records")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session(database=NEO4J_DATABASE) as s:
        s.run(WRITE_PREDICTIONS, rows=rows)
    driver.close()
    print(f"\n✓ Predictions written back to Neo4j for {len(rows):,} wallets")


# ── Plotting ──────────────────────────────────────────────────────
BG, FG, ACCENT, ACCENT2 = "#0f1117", "#e8eaf0", "#00d4aa", "#ff6b6b"

def plot_results(df: pd.DataFrame, X_scaled: np.ndarray, clf):
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": "#1a1d2e",
        "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
        "text.color": FG, "grid.color": "#2e3250",
        "grid.linewidth": 0.5, "font.family": "monospace",
    })

    fig = plt.figure(figsize=(22, 20), facecolor=BG)
    fig.suptitle("WATCHDOG — Fraud & Bot Detection Results",
                 fontsize=18, fontweight="bold", color=FG, y=0.99)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    # PCA 2D projection
    pca = PCA(n_components=2, random_state=42)
    X2  = pca.fit_transform(X_scaled)

    # ── Plot 1: PCA — anomaly overlay ────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    normal  = df["is_anomaly"] == 1
    anomaly = df["is_anomaly"] == -1
    ax1.scatter(X2[normal,  0], X2[normal,  1], c=ACCENT,  alpha=0.3, s=4,  label="Normal")
    ax1.scatter(X2[anomaly, 0], X2[anomaly, 1], c=ACCENT2, alpha=0.8, s=12, label="Anomaly", zorder=5)
    ax1.set_title("PCA Projection — Anomaly Detection (Isolation Forest)", fontsize=12)
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=9)
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=9)
    ax1.legend(fontsize=9, markerscale=3)

    # ── Plot 2: Risk label distribution ──────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    vc   = df["risk_label"].value_counts()
    colors = {"NORMAL": ACCENT, "HIGH_VALUE": "#ffd166",
              "SUSPICIOUS": "#f4a261", "ANOMALY": "#e76f51",
              "BOT": "#a8dadc", "HIGH_RISK": ACCENT2}
    bars = ax2.barh(vc.index, vc.values,
                    color=[colors.get(l, ACCENT) for l in vc.index], edgecolor="none")
    ax2.set_title("Risk Label Distribution", fontsize=12)
    ax2.set_xlabel("# Wallets", fontsize=9)
    for bar, val in zip(bars, vc.values):
        ax2.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{val:,}", va="center", fontsize=8)

    # ── Plot 3: Fraud score distribution ─────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(df["fraud_score"], bins=60, color=ACCENT, edgecolor="none", alpha=0.85)
    ax3.axvline(0.5, color=ACCENT2, linestyle="--", linewidth=1.2, label="threshold 0.5")
    ax3.axvline(0.7, color="#ffd166", linestyle="--", linewidth=1.2, label="high-risk 0.7")
    ax3.set_title("Fraud Score Distribution (XGBoost)", fontsize=12)
    ax3.set_xlabel("Fraud Probability", fontsize=9)
    ax3.set_ylabel("# Wallets", fontsize=9)
    ax3.legend(fontsize=8)

    # ── Plot 4: Anomaly score distribution ───────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(df["anomaly_score"], bins=60, color="#a8dadc", edgecolor="none", alpha=0.85)
    ax4.axvline(0, color=ACCENT2, linestyle="--", linewidth=1.2, label="decision boundary")
    ax4.set_title("Isolation Forest Anomaly Score", fontsize=12)
    ax4.set_xlabel("Score (lower = more anomalous)", fontsize=9)
    ax4.set_ylabel("# Wallets", fontsize=9)
    ax4.legend(fontsize=8)

    # ── Plot 5: Feature importances ───────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    fi = pd.Series(clf.feature_importances_, index=FEATURE_COLS).nlargest(12)
    ax5.barh(fi.index[::-1], fi.values[::-1], color=ACCENT, edgecolor="none")
    ax5.set_title("Top 12 Feature Importances (XGBoost)", fontsize=12)
    ax5.set_xlabel("Importance", fontsize=9)

    # ── Plot 6: PCA — bot clusters ────────────────────────────────
    ax6 = fig.add_subplot(gs[2, :2])
    clusters = df["bot_cluster"].values
    unique_c = sorted(set(clusters))
    cmap = plt.cm.get_cmap("tab20", len(unique_c))
    for i, c in enumerate(unique_c):
        mask = clusters == c
        label = f"Noise ({mask.sum()})" if c == -1 else f"Cluster {c} ({mask.sum()})"
        ax6.scatter(X2[mask, 0], X2[mask, 1],
                    color=ACCENT2 if c == -1 else cmap(i),
                    alpha=0.4 if c == -1 else 0.7,
                    s=5 if c == -1 else 10,
                    label=label)
    ax6.set_title("Bot Cluster Detection (HDBSCAN / KMeans)", fontsize=12)
    ax6.set_xlabel(f"PC1", fontsize=9)
    ax6.set_ylabel(f"PC2", fontsize=9)
    handles, labels = ax6.get_legend_handles_labels()
    ax6.legend(handles[:12], labels[:12], fontsize=7, markerscale=2,
               loc="upper right", ncol=2)

    # ── Plot 7: High-value anomaly scatter ────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    sc = ax7.scatter(
        np.log1p(df["total_sent_eth"]),
        df["fraud_score"],
        c=df["anomaly_score"], cmap="RdYlGn",
        alpha=0.5, s=8
    )
    plt.colorbar(sc, ax=ax7, label="Anomaly score")
    ax7.axhline(0.5, color=ACCENT2, linestyle="--", linewidth=1)
    ax7.set_title("Fraud Score vs Total Sent ETH", fontsize=12)
    ax7.set_xlabel("log(Total Sent ETH + 1)", fontsize=9)
    ax7.set_ylabel("Fraud Score", fontsize=9)

    # ── Summary box ───────────────────────────────────────────────
    vc2 = df["risk_label"].value_counts()
    summary = (
        f"Total wallets    : {len(df):,}\n"
        f"HIGH_RISK        : {vc2.get('HIGH_RISK',  0):,}\n"
        f"BOT              : {vc2.get('BOT',        0):,}\n"
        f"ANOMALY          : {vc2.get('ANOMALY',    0):,}\n"
        f"SUSPICIOUS       : {vc2.get('SUSPICIOUS', 0):,}\n"
        f"HIGH_VALUE       : {vc2.get('HIGH_VALUE', 0):,}\n"
        f"NORMAL           : {vc2.get('NORMAL',     0):,}"
    )
    fig.text(0.5, 0.005, summary, ha="center", va="bottom",
             fontsize=9, color=FG, family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#1a1d2e",
                       edgecolor=ACCENT, alpha=0.9))

    plt.savefig("watchdog_ml_results.png", dpi=150, bbox_inches="tight", facecolor=BG)
    print("✓ Plot saved → watchdog_ml_results.png")
    plt.show()


# ── Main ──────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  WATCHDOG — ML Fraud & Bot Detection Pipeline")
    print("=" * 60)

    # 1. Load
    df = load_features()
    if len(df) == 0:
        raise RuntimeError("No data returned — run GDS queries first!")

    # 2. Engineer
    df = engineer_features(df)

    # 3. Scale
    X = df[FEATURE_COLS].fillna(0).values
    scaler  = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Models
    iso_preds, iso_scores          = run_isolation_forest(X_scaled)
    fraud_scores, clf              = run_xgboost(X_scaled, df["is_high_value"].values)
    bot_clusters                   = run_clustering(X_scaled)

    # 5. Attach to df
    df["is_anomaly"]    = iso_preds
    df["anomaly_score"] = iso_scores
    df["fraud_score"]   = fraud_scores
    df["bot_cluster"]   = bot_clusters
    df["risk_label"]    = df.apply(assign_risk, axis=1)

    # 6. Print top risks
    print("\n── Top 15 HIGH_RISK / BOT wallets ──────────────────────")
    top = df[df["risk_label"].isin(["HIGH_RISK", "BOT"])].nlargest(15, "fraud_score")
    print(top[["address", "risk_label", "fraud_score", "total_sent_eth",
               "out_degree", "self_loops", "tx_frequency"]].to_string(index=False))

    # 7. Write back
    write_back(df)

    # 8. Export CSV
    df.to_csv("watchdog_predictions.csv", index=False)
    print("✓ Full predictions → watchdog_predictions.csv")

    # 9. Plot
    plot_results(df, X_scaled, clf)


if __name__ == "__main__":
    main()