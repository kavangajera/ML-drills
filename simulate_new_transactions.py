"""
=============================================================
  Simulate Live Transaction Generator
  Writes new transactions to live_transactions.csv
  every second — mimicking a real payment system.

  Run this in Terminal 2 while river_live_stream.py
  runs in Terminal 1 with --mode filetail
=============================================================

Usage:
    Terminal 1: python river_live_stream.py --mode filetail
    Terminal 2: python simulate_new_transactions.py
"""

import csv
import time
import random
from datetime import datetime

OUTPUT_FILE = "live_transactions.csv"
FRAUD_RATE  = 0.10    # 10% of transactions are fraud
DELAY       = 1.0     # seconds between transactions (change to 0.2 for faster)

random.seed()   # different seed each run for variety

def generate_normal():
    return {
        "hour":                  random.randint(8, 20),
        "amount":                round(max(5.0, random.gauss(120, 40)), 2),
        "distance_from_home_km": round(max(0.1, random.gauss(5, 3)), 1),
        "is_online":             random.choice([0, 0, 0, 1]),
        "prev_tx_gap_minutes":   round(max(1.0, random.gauss(300, 120)), 1),
        "card_present":          1,
        "is_fraud":              0,
    }

def generate_fraud():
    return {
        "hour":                  random.choice([random.randint(0, 5), random.randint(22, 23)]),
        "amount":                round(max(200.0, random.gauss(950, 300)), 2),
        "distance_from_home_km": round(max(20.0, random.gauss(80, 30)), 1),
        "is_online":             random.choice([1, 1, 1, 0]),
        "prev_tx_gap_minutes":   round(max(0.5, random.gauss(5, 3)), 1),
        "card_present":          0,
        "is_fraud":              1,
    }

def main():
    print(f"✅ Writing live transactions to '{OUTPUT_FILE}'")
    print(f"   Fraud rate: {FRAUD_RATE*100:.0f}% | Delay: {DELAY}s")
    print(f"   Press Ctrl+C to stop\n")

    # Write header
    fields = ["transaction_id", "hour", "amount", "distance_from_home_km",
              "is_online", "prev_tx_gap_minutes", "card_present", "is_fraud"]

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

    # Stream rows
    counter = 1
    try:
        while True:
            is_fraud = random.random() < FRAUD_RATE
            row = generate_fraud() if is_fraud else generate_normal()
            row["transaction_id"] = f"LIVE{counter:05d}"

            # Append to CSV
            with open(OUTPUT_FILE, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writerow(row)

            label = "🚨 FRAUD" if is_fraud else "   normal"
            print(f"  [{datetime.now().strftime('%H:%M:%S')}] "
                  f"Written LIVE{counter:05d}  ${row['amount']:>8.2f}  {label}")

            counter += 1
            time.sleep(DELAY)

    except KeyboardInterrupt:
        print(f"\n⏹ Generator stopped. Wrote {counter-1} transactions.")

if __name__ == "__main__":
    main()