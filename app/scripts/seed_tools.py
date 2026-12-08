"""
Administrative Seeding Script for FastPrint ERP Tool Catalog (TASK-5.1).
Seeds or updates the ai_tool_catalog table in PostgreSQL with pgvector embeddings.

Usage:
    python -m app.scripts.seed_tools [--update-existing] [--domain accounting] [--dry-run]
"""
import argparse
import asyncio
import logging
import sys

from app.core.config import settings
from app.agents.fastprint_erp.tools import BUNDLED_TOOL_DEFINITIONS
from app.services.tool_registry_service import get_tool_registry_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("seed_tools")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Seed FastPrint ERP Tool Catalog to PostgreSQL PGVector.")
    parser.add_argument(
        "--update-existing",
        action="store_true",
        help="Force recomputing search_text and embeddings for all existing tools (incremental mode already auto-updates changed search_text).",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Filter tools by domain (e.g. 'accounting', 'inventory', 'sales', 'marketplace').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned seeding actions without writing to database.",
    )

    args = parser.parse_args()

    logger.info("Initializing Tool Catalog Seeding Process...")
    logger.info(f"Target Table: {settings.TOOL_CATALOG_TABLE_NAME}")
    logger.info(f"Vector DB URL configured: {bool(settings.VECTOR_DB_URL)}")
    logger.info(f"Gemini API Key configured: {bool(settings.GEMINI_API_KEY)}")
    logger.info(f"Mode: {'Dry Run' if args.dry_run else 'Live Execution'}")
    logger.info(f"Force Update: {args.update_existing}")
    if args.domain:
        logger.info(f"Domain Filter: {args.domain}")

    filtered_defs = [
        t for t in BUNDLED_TOOL_DEFINITIONS
        if not args.domain or t["domain"] == args.domain
    ]

    logger.info(f"Found {len(filtered_defs)} tools matching domain criteria.")

    if args.dry_run:
        for t in filtered_defs:
            perm = t.get("required_permission") or "public"
            sample_count = len(t.get("sample_queries") or [])
            has_neg = "yes" if (t.get("negative_hints") or "").strip() else "no"
            print(
                f" - [{t['domain']}] {t['tool_name']} "
                f"(Perm: {perm}, Samples: {sample_count}, NegHints: {has_neg}) -> {t['description'][:60]}..."
            )
        logger.info("Dry run complete. No database changes were made.")
        return 0

    if not settings.VECTOR_DB_URL:
        logger.error("VECTOR_DB_URL is not set. Cannot connect to PostgreSQL database.")
        return 1

    registry = get_tool_registry_service(tool_definitions=BUNDLED_TOOL_DEFINITIONS)
    result = await registry.initialize_catalog(
        force_update=args.update_existing,
        domain_filter=args.domain,
    )
    if result.get("error"):
        logger.error("Tool catalog seeding failed: database pool unavailable.")
        return 1

    logger.info(
        f"Seeding finished successfully: {result.get('created', 0)} created, "
        f"{result.get('updated', 0)} updated, {result.get('skipped', 0)} skipped."
    )
    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
