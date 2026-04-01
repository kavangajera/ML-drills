"""
Web3 Wallet CSV → Neo4j Graph Loader
=====================================
Nodes  : Wallet (address)
Edges  : TRANSACTION (all tx fields as properties)
DB     : transactions  |  Instance : WATCHDOG
"""

import os
import csv
import time
import logging
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase, exceptions as neo4j_exc

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("web3-neo4j")

# ── Load .env ────────────────────────────────────────────────────────────────
load_dotenv()

NEO4J_URI      = os.getenv("NEO4J_URI",      "neo4j://127.0.0.1:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "transactions")
NEO4J_INSTANCE = os.getenv("NEO4J_INSTANCE", "WATCHDOG")   # informational
CSV_PATH       = os.getenv("CSV_PATH",       "transactions.csv")
BATCH_SIZE     = int(os.getenv("BATCH_SIZE", "500"))        # rows per commit

# ── Cypher ───────────────────────────────────────────────────────────────────
CONSTRAINT_WALLET = """
CREATE CONSTRAINT wallet_address IF NOT EXISTS
FOR (w:Wallet) REQUIRE w.address IS UNIQUE
"""

UPSERT_BATCH = """
UNWIND $rows AS row

MERGE (from:Wallet {address: row.from_addr})
  ON CREATE SET from.first_seen_block = row.block_number,
                from.created_at       = timestamp()
  ON MATCH  SET from.last_seen_block  = row.block_number

MERGE (to:Wallet {address: row.to_addr})
  ON CREATE SET to.first_seen_block = row.block_number,
                to.created_at       = timestamp()
  ON MATCH  SET to.last_seen_block  = row.block_number

CREATE (from)-[tx:TRANSACTION {
    hash         : row.hash,
    value_eth    : row.value_eth,
    gas          : row.gas,
    gas_price    : row.gas_price,
    nonce        : row.nonce,
    block_number : row.block_number
}]->(to)

RETURN count(tx) AS created
"""

# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_row(raw: dict) -> dict:
    """Coerce CSV strings to proper Python types."""
    return {
        "hash":         raw["HASH"].strip(),
        "from_addr":    raw["FROM"].strip().lower(),
        "to_addr":      raw["TO"].strip().lower(),
        "value_eth":    float(raw["VALUE_ETH"]),
        "gas":          int(raw["GAS"]),
        "gas_price":    int(raw["GAS_PRICE"]),
        "nonce":        int(raw["NONCE"]),
        "block_number": int(raw["BLOCK_NUMBER"]),
    }


def chunked(iterable, size):
    """Yield successive chunks of `size` from an iterable."""
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


# ── Core loader ───────────────────────────────────────────────────────────────
def load_csv_to_neo4j(csv_path: str):
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    log.info("Instance  : %s", NEO4J_INSTANCE)
    log.info("URI       : %s", NEO4J_URI)
    log.info("Database  : %s", NEO4J_DATABASE)
    log.info("CSV       : %s  (%s)", path.name, _human_size(path.stat().st_size))
    log.info("Batch size: %d rows", BATCH_SIZE)

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        driver.verify_connectivity()
        log.info("Neo4j connection OK ✓")
    except neo4j_exc.ServiceUnavailable as exc:
        log.error("Cannot reach Neo4j: %s", exc)
        raise

    with driver.session(database=NEO4J_DATABASE) as session:
        # Create uniqueness constraint (idempotent)
        session.run(CONSTRAINT_WALLET)
        log.info("Wallet uniqueness constraint ensured ✓")

        total_rows = total_tx = skipped = 0
        t0 = time.perf_counter()

        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)

            for batch_num, batch in enumerate(chunked(reader, BATCH_SIZE), start=1):
                rows, parse_errors = [], []

                for raw in batch:
                    total_rows += 1
                    try:
                        rows.append(parse_row(raw))
                    except (ValueError, KeyError) as exc:
                        skipped += 1
                        parse_errors.append((total_rows, str(exc)))

                if parse_errors:
                    for lineno, err in parse_errors:
                        log.warning("  Row %d skipped — %s", lineno, err)

                if not rows:
                    continue

                result = session.run(UPSERT_BATCH, rows=rows)
                summary = result.consume()
                batch_tx = summary.counters.relationships_created
                total_tx += batch_tx

                elapsed = time.perf_counter() - t0
                rate = total_rows / elapsed if elapsed else 0
                log.info(
                    "Batch %4d | rows %-6d | tx created %-6d | "
                    "total rows %-8d | %.0f rows/s",
                    batch_num, len(rows), batch_tx, total_rows, rate,
                )

    elapsed = time.perf_counter() - t0
    log.info("─" * 60)
    log.info("Done in %.1f s", elapsed)
    log.info("Total rows processed : %d", total_rows)
    log.info("Total TX created     : %d", total_tx)
    log.info("Rows skipped         : %d", skipped)
    log.info("Throughput           : %.0f rows/s", total_rows / elapsed if elapsed else 0)

    driver.close()


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_csv_to_neo4j(CSV_PATH)