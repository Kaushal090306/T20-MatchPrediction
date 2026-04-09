"""One-command data refresh pipeline for PostgreSQL warehouse.

Run this after updating files under data/raw/ to reload Bronze/Silver/Gold.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable
from urllib import error, request

from dotenv import load_dotenv
from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(ROOT / ".env")

from etl.bronze_to_silver import (  # noqa: E402
    transform_deliveries,
    transform_matches,
    transform_players,
    transform_venues,
)
from etl.quality_checks import run_quality_checks  # noqa: E402
from etl.silver_to_gold import (  # noqa: E402
    load_dim_date,
    load_dim_match,
    load_dim_player,
    load_dim_team,
    load_dim_venue,
    load_fact_table,
    reset_gold_tables,
)
from ingestion.bronze_schema import create_bronze_layer  # noqa: E402
from ingestion.db_init import build_database_url, test_connection  # noqa: E402
from ingestion.gold_schema import create_gold_layer  # noqa: E402
from ingestion.load_bronze import load_all  # noqa: E402
from ingestion.silver_schema import create_silver_layer  # noqa: E402
from ingestion.verify_warehouse import verify_warehouse  # noqa: E402


def _run_step(name: str, step: Callable[[], None]) -> None:
    start = time.perf_counter()
    print(f"\n[STEP] {name}")
    step()
    elapsed = time.perf_counter() - start
    print(f"[OK] {name} ({elapsed:.1f}s)")


def _drop_warehouse_schemas() -> None:
    engine = create_engine(build_database_url(), pool_pre_ping=True)
    with engine.begin() as conn:
        for schema in ["gold", "silver", "bronze"]:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
    print("Dropped schemas: bronze, silver, gold")


def _run_bronze_to_silver() -> None:
    transform_matches()
    transform_deliveries()
    transform_players()
    transform_venues()


def _run_silver_to_gold() -> None:
    reset_gold_tables()
    load_dim_team()
    load_dim_venue()
    load_dim_player()
    load_dim_date()
    load_dim_match()
    load_fact_table()


def _refresh_api_cache() -> None:
    candidate_urls = [
        os.getenv("API_CACHE_REFRESH_URL", "http://localhost:8001/cache/refresh"),
        "http://host.docker.internal:8001/cache/refresh",
        "http://api:8000/cache/refresh",
    ]

    last_error: Exception | None = None
    for url in candidate_urls:
        try:
            req = request.Request(url, method="POST")
            with request.urlopen(req, timeout=10) as resp:  # noqa: S310
                code = int(getattr(resp, "status", 0))
                if 200 <= code < 300:
                    print(f"Cache refreshed via {url}")
                    return
                raise RuntimeError(f"HTTP {code}")
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if last_error:
        print(f"Cache refresh skipped (endpoint unavailable): {last_error}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refresh raw -> bronze -> silver -> gold in one command."
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Do not drop bronze/silver/gold schemas before reload.",
    )
    parser.add_argument(
        "--skip-quality-checks",
        action="store_true",
        help="Skip quality checks after ETL.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip final warehouse verification report.",
    )
    parser.add_argument(
        "--refresh-kb",
        action="store_true",
        help="Rebuild Chroma knowledge base for chatbot after ETL.",
    )
    parser.add_argument(
        "--refresh-api-cache",
        action="store_true",
        help="Try POST /cache/refresh after ETL.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=0,
        help="Optional cap for Cricsheet matches (debug runs). 0 = all files.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    if args.max_matches > 0:
        os.environ["CRICSHEET_MAX_MATCHES"] = str(args.max_matches)
        print(f"Using CRICSHEET_MAX_MATCHES={args.max_matches}")

    print("=" * 64)
    print("T20 DATA REFRESH PIPELINE")
    print("=" * 64)

    _run_step("Test PostgreSQL connection", test_connection)

    if not args.no_reset:
        _run_step("Drop existing warehouse schemas", _drop_warehouse_schemas)

    _run_step("Create Bronze schema/tables", create_bronze_layer)
    _run_step("Create Silver schema/tables", create_silver_layer)
    _run_step("Create Gold schema/tables", create_gold_layer)
    _run_step("Load raw dataset into Bronze", load_all)
    _run_step("Transform Bronze -> Silver", _run_bronze_to_silver)
    _run_step("Transform Silver -> Gold", _run_silver_to_gold)

    if not args.skip_quality_checks:
        _run_step("Run Silver quality checks", run_quality_checks)

    if args.refresh_kb:
        from genai.knowledge_base import index_all_documents  # noqa: E402

        _run_step("Rebuild chatbot knowledge base", index_all_documents)

    if not args.skip_verify:
        _run_step("Verify warehouse row counts", verify_warehouse)

    if args.refresh_api_cache:
        _run_step("Refresh API in-memory cache", _refresh_api_cache)

    print("\nâœ… Pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except error.URLError as exc:
        print(f"\nâŒ Network error during pipeline: {exc}")
        raise SystemExit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"\nâŒ Pipeline failed: {exc}")
        raise SystemExit(1)

