"""
=============================================================
  River ML — LIVE STREAMING with PRE-WARMING
  Fixes the cold start / score=0.000 problem

  HOW TO RUN (Pattern 2 - File Tail):
    Terminal 1: python river_live_stream.py --mode filetail
    Terminal 2: python simulate_new_transactions.py
=============================================================
"""

import sys
import time
import csv
import json
import random
import argparse
from datetime import datetime
from river import anomaly, preprocessing, compose, drift

# ─────────────────────────────────────────────────────────────
#
#  HalfSpaceTrees — FULL ARCHITECTURE
#  ─────────────────────────────────────────────
#
#  WHAT IT IS:
#  An ensemble of binary trees. Each tree randomly partitions
#  the feature space using axis-aligned cuts (half-spaces).
#  It counts how often data lands in each partition.
#  Dense regions = normal. Sparse regions = anomaly.
#
#  STRUCTURE OF ONE TREE:
#
#         Root Node
#         [feature=amount, cut=150.0]
#              /              \
#    amount < 150         amount >= 150
#    [count: 820]         [count: 30]   ← sparse = anomaly
#         /    \                /    \
#       ...    ...            ...    ...
#
#  Each node stores:
#    - which feature to split on  (random at build time)
#    - the cut value              (random within feature range)
#    - l_mass  = left count  in CURRENT window (Window A)
#    - r_mass  = right count in CURRENT window (Window A)
#    - ref_l_mass, ref_r_mass = counts from PREVIOUS window (Window B)
#
#  ─────────────────────────────────────────────
#  THE TWO-WINDOW MECHANISM — HOW LEARNING WORKS
#  ─────────────────────────────────────────────
#
#  Window A = currently filling up with new data
#  Window B = snapshot of the previous window (used for scoring)
#
#  Timeline:
#
#  samples:  1 ──────────── 250 | 251 ─────────── 500 | 501 ...
#            [===== Window A ===]   [==== Window A ====]
#            [                 ]→B [                   ]→B
#                               ↑                       ↑
#                            SWAP!                   SWAP!
#                        A becomes B             A becomes B
#                        A resets to 0           A resets to 0
#
#  SCORING uses Window B (ref_mass):
#    score_one_tree = ref_mass(leaf) / window_size
#    final_score    = 1 - mean(all tree scores)
#
#  WHY score with B not A?
#    Window A is always half-filled and unreliable.
#    Window B is a COMPLETE picture of the last N samples.
#    Scoring against B = scoring against a stable learned distribution.
#
#  This window swap IS the incremental learning step.
#  Every window_size samples → model updates its knowledge.
#  No manual retraining ever needed.
#
#  ─────────────────────────────────────────────
#  ANOMALY SCORE FORMULA
#  ─────────────────────────────────────────────
#
#  For input x:
#    1. Traverse each tree following x's feature values
#    2. At the leaf node → read ref_mass (Window B count)
#    3. score_tree = ref_mass / window_size
#    4. final_score = 1 - mean(score_tree across all n_trees)
#
#  Intuition:
#    Normal x → lands in a dense leaf → high ref_mass
#             → score_tree near 1.0 → final_score near 0.0
#
#    Fraud x  → lands in a sparse leaf → low ref_mass
#             → score_tree near 0.0 → final_score near 1.0
#
#  ─────────────────────────────────────────────
#  PARAMETERS EXPLAINED
#  ─────────────────────────────────────────────
#
#    n_trees     → number of trees in the ensemble
#                  More = more stable, slower
#                  Typical: 10-25
#                  Think: same as n_estimators in sklearn
#
#    height      → depth of each tree
#                  Leaf nodes = 2^height
#                  height=8 → 256 leaf partitions per tree
#                  More height = finer anomaly detection
#                  Typical: 6-12
#
#    window_size → samples per window before swap
#                  Smaller = adapts faster to change
#                  Larger  = more stable, slower to adapt
#                  Typical: 100-1000
#                  Rule of thumb: > your expected burst size
#
#  ─────────────────────────────────────────────
#  COLD START PROBLEM — WHY YOU SAW score=0.000
#  ─────────────────────────────────────────────
#
#  On startup:
#    Window A = empty (no samples yet)
#    Window B = empty (ref_mass = 0 everywhere)
#
#  Score formula: ref_mass / window_size = 0 / 250 = 0.000
#
#  This continues for ALL transactions until:
#    - Window A fills up (250 samples)
#    - First swap happens: A → B
#    - Now Window B has real counts
#    - Scores become meaningful
#
#  FIX = PRE-WARMING:
#    Feed known-normal historical data BEFORE going live.
#    After 300 samples: 1 full swap has happened.
#    Window B is populated. Scores are meaningful from tx #1.
#
#  ─────────────────────────────────────────────
#  vs ISOLATION FOREST
#  ─────────────────────────────────────────────
#
#    Isolation Forest      │  HalfSpaceTrees
#    ───────────────────── │  ──────────────────────────────
#    O(n) memory           │  O(1) memory (fixed tree size)
#    Full retrain needed   │  learn_one() per sample
#    No concept drift      │  Window swap = auto adaptation
#    Batch only            │  True online learning
#    Faster initial train  │  No initial train needed
#    Better accuracy(batch)│  Better for streaming
#
# ─────────────────────────────────────────────────────────────

THRESHOLD   = 0.80
WINDOW_SIZE = 250
N_TREES     = 15
HEIGHT      = 8

# ─────────────────────────────────────────────
# Build Model
# ─────────────────────────────────────────────

def build_model():
    return compose.Pipeline(
        preprocessing.MinMaxScaler(),
        anomaly.HalfSpaceTrees(
            n_trees=N_TREES,
            height=HEIGHT,
            window_size=WINDOW_SIZE,
            seed=42
        )
    )

model        = build_model()
drift_detect = drift.ADWIN(delta=0.002)
stats        = {"seen": 0, "flagged": 0, "drift_events": 0}


# ─────────────────────────────────────────────
# PRE-WARMING — THE FIX FOR score=0.000
# ─────────────────────────────────────────────

def prewarm_from_csv(csv_path="fraud_transactions.csv", n_samples=300):
    """
    Feed known-normal transactions into the model BEFORE
    going live. Only uses is_fraud=0 rows.

    n_samples must be > window_size to trigger at least
    one full A→B swap, making Window B populated.
    Recommended: 1.2 × window_size minimum.
    """
    print(f"\n  🔥 Pre-warming from '{csv_path}'...")

    count = 0
    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if int(row["is_fraud"]) == 1:
                    continue                    # skip fraud rows!
                model.learn_one(row_to_features(row))
                count += 1
                if count >= n_samples:
                    break

        swaps = count // WINDOW_SIZE
        print(f"     ✅ Warmed on {count} normal samples")
        print(f"     Window swaps completed : {swaps}")
        print(f"     Scores meaningful from : transaction #1\n")

    except FileNotFoundError:
        print(f"     ⚠  '{csv_path}' not found → using synthetic warmup\n")
        prewarm_synthetic(n_samples)


def prewarm_synthetic(n_samples=300):
    """
    Use when NO historical data exists.
    Generates synthetic normal-looking transactions.
    Adjust the distributions to match your real data.
    """
    print(f"  🔥 Synthetic pre-warming ({n_samples} samples)...")
    random.seed(42)
    for _ in range(n_samples):
        x = {
            "hour":                  float(random.randint(8, 20)),
            "amount":                max(5.0, random.gauss(120, 40)),
            "distance_from_home_km": max(0.1, random.gauss(5, 3)),
            "is_online":             float(random.choice([0, 0, 0, 1])),
            "prev_tx_gap_minutes":   max(1.0, random.gauss(300, 120)),
            "card_present":          1.0,
        }
        model.learn_one(x)
    print(f"     ✅ Done. Window swaps: {n_samples // WINDOW_SIZE}\n")


# ─────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────

def row_to_features(row: dict) -> dict:
    return {
        "hour":                  float(row["hour"]),
        "amount":                float(row["amount"]),
        "distance_from_home_km": float(row["distance_from_home_km"]),
        "is_online":             float(row["is_online"]),
        "prev_tx_gap_minutes":   float(row["prev_tx_gap_minutes"]),
        "card_present":          float(row["card_present"]),
    }


# ─────────────────────────────────────────────
# Core: Process ONE transaction
# ─────────────────────────────────────────────

def process_transaction(tx_id, x, y_true=None):
    """
    THE ONLINE LEARNING LOOP (one sample):

    Step 1 — score_one(x):
      Traverse all n_trees with x.
      At each leaf → read ref_mass (Window B).
      score = 1 - mean(ref_mass / window_size)

    Step 2 — classify:
      score >= THRESHOLD → fraud

    Step 3 — learn_one(x):
      Traverse all n_trees again.
      Increment l_mass or r_mass at each node.
      If Window A count == window_size:
        ref_mass = l/r_mass   (swap A → B)
        l/r_mass = 0          (reset A)
      This is the incremental learning step.

    Step 4 — drift check:
      ADWIN monitors score distribution.
      Significant shift → drift_detected = True.
    """
    score      = model.score_one(x)        # Step 1
    is_fraud   = score >= THRESHOLD         # Step 2
    model.learn_one(x)                      # Step 3

    drift_detect.update(score)              # Step 4
    if drift_detect.drift_detected:
        stats["drift_events"] += 1

    stats["seen"] += 1
    if is_fraud:
        stats["flagged"] += 1

    return {
        "tx_id":        tx_id,
        "timestamp":    datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "amount":       x.get("amount", 0),
        "score":        round(score, 4),
        "is_fraud":     is_fraud,
        "drift":        drift_detect.drift_detected,
        "ground_truth": y_true,
    }


def print_result(result):
    flag  = "🚨 FRAUD " if result["is_fraud"] else "✅ normal"
    drift = " ⚡DRIFT"  if result["drift"]    else ""
    truth = ""
    if result["ground_truth"] is not None:
        correct = (result["is_fraud"] == bool(result["ground_truth"]))
        truth = f"  actual={'FRAUD' if result['ground_truth'] else 'normal'} {'✓' if correct else '✗'}"

    print(
        f"[{result['timestamp']}] {result['tx_id']:<12} "
        f"${result['amount']:>8.2f}  "
        f"score={result['score']:.3f}  "
        f"{flag}{drift}{truth}"
    )


# ═════════════════════════════════════════════
# PATTERN 2: File Tail  ← YOUR PATTERN
# ═════════════════════════════════════════════

def run_file_tail(csv_path="live_transactions.csv",
                  warmup_csv="fraud_transactions.csv"):
    import os

    # Pre-warm FIRST before watching live data
    if os.path.exists(warmup_csv):
        prewarm_from_csv(warmup_csv, n_samples=300)
    else:
        prewarm_synthetic(n_samples=300)

    print("="*65)
    print("  PATTERN 2: File Tail Watcher (Pre-warmed ✅)")
    print(f"  Watching  : {csv_path}")
    print(f"  Threshold : {THRESHOLD}")
    print(f"\n  ▶ Terminal 2: python simulate_new_transactions.py")
    print("="*65)
    print(f"  {'Time':<12} {'TXN ID':<12} {'Amount':>9}  {'Score':>7}  {'Decision'}")
    print("-"*65)

    if not os.path.exists(csv_path):
        with open(csv_path, "w") as f:
            f.write("transaction_id,hour,amount,distance_from_home_km,"
                    "is_online,prev_tx_gap_minutes,card_present,is_fraud\n")
        print(f"  Created {csv_path} — waiting for data...\n")

    def follow(filepath):
        with open(filepath, "r") as f:
            f.readline()   # skip header
            f.seek(0, 2)   # seek to end of file
            while True:
                line = f.readline()
                if not line:
                    time.sleep(0.1)
                    continue
                yield line.strip()

    try:
        for line in follow(csv_path):
            if not line:
                continue
            try:
                parts = line.split(",")
                if len(parts) < 7:
                    continue
                tx_id = parts[0]
                x = {
                    "hour":                  float(parts[1]),
                    "amount":                float(parts[2]),
                    "distance_from_home_km": float(parts[3]),
                    "is_online":             float(parts[4]),
                    "prev_tx_gap_minutes":   float(parts[5]),
                    "card_present":          float(parts[6]),
                }
                y_true = int(parts[7]) if len(parts) > 7 else None
                result = process_transaction(tx_id, x, y_true)
                print_result(result)

            except (ValueError, IndexError):
                continue

    except KeyboardInterrupt:
        print("\n\n⏹ Watcher stopped.")
        print_final_stats()


# ═════════════════════════════════════════════
# PATTERN 1: Simulated Stream
# ═════════════════════════════════════════════

def run_simulated_stream(csv_path="fraud_transactions.csv", delay=0.3):
    prewarm_from_csv(csv_path, n_samples=300)

    print("="*65)
    print("  PATTERN 1: Simulated Stream (Pre-warmed ✅)")
    print(f"  Threshold: {THRESHOLD} | Delay: {delay}s")
    print("="*65)
    print(f"  {'Time':<12} {'TXN ID':<12} {'Amount':>9}  {'Score':>7}  {'Decision'}")
    print("-"*65)

    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                result = process_transaction(
                    row["transaction_id"],
                    row_to_features(row),
                    int(row["is_fraud"])
                )
                print_result(result)
                if stats["seen"] % 50 == 0:
                    print(f"\n  📊 seen={stats['seen']} flagged={stats['flagged']} "
                          f"drift={stats['drift_events']}\n")
                time.sleep(delay)
    except KeyboardInterrupt:
        print_final_stats()


# ═════════════════════════════════════════════
# PATTERN 3: Kafka
# ═════════════════════════════════════════════

def run_kafka_consumer(topic="transactions", servers="localhost:9092"):
    prewarm_synthetic(n_samples=300)
    try:
        from kafka import KafkaConsumer
    except ImportError:
        print("  pip install kafka-python")
        return

    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=servers,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        auto_offset_reset="latest",
        group_id="river-fraud-detector"
    )
    print(f"  Listening on topic '{topic}'...\n")
    try:
        for msg in consumer:
            d = msg.value
            x = {k: float(d.get(k, 0)) for k in
                 ["hour","amount","distance_from_home_km",
                  "is_online","prev_tx_gap_minutes","card_present"]}
            result = process_transaction(d.get("transaction_id", f"MSG-{msg.offset}"), x)
            print_result(result)
    except KeyboardInterrupt:
        consumer.close()
        print_final_stats()


# ─────────────────────────────────────────────
# Stats
# ─────────────────────────────────────────────

def print_final_stats():
    print("\n" + "="*65)
    print("  SESSION STATS")
    print("="*65)
    print(f"  Transactions scored : {stats['seen']}")
    print(f"  Flagged as fraud    : {stats['flagged']}")
    print(f"  Drift events        : {stats['drift_events']}")
    if stats["seen"] > 0:
        print(f"  Flag rate           : {stats['flagged']/stats['seen']*100:.1f}%")
    print("="*65)


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",  choices=["simulated","filetail","kafka"],
                        default="filetail")
    parser.add_argument("--delay", type=float, default=0.3)
    args = parser.parse_args()

    if args.mode == "simulated":
        run_simulated_stream(delay=args.delay)
    elif args.mode == "filetail":
        run_file_tail()
    elif args.mode == "kafka":
        run_kafka_consumer()