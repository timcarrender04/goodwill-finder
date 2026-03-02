"""
FlipOps crawler pipeline: keyword rotation → Goodwill API → dedup/upsert → price history → AI scoring → hot_items refresh.
Designed to be called by APScheduler or cron; uses app.search_goodwill and app.score_items.
"""

import asyncio
import re
from datetime import datetime, timezone
from typing import Optional

import asyncpg

# Import from app after app is loaded to avoid circular import at module level
def _get_app_imports():
    from app import search_goodwill, score_items
    return search_goodwill, score_items


def _parse_estimated_value(text: Optional[str]) -> tuple[Optional[float], Optional[float]]:
    """Parse '$50-80' or '$120' into (low, high). Returns (None, None) if unparseable."""
    if not text or not isinstance(text, str):
        return None, None
    text = text.strip()
    # Range: $50-80, $50 - $80, $120–$180
    range_m = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*[-–]\s*\$?\s*(\d+(?:\.\d+)?)", text)
    if range_m:
        return float(range_m.group(1)), float(range_m.group(2))
    # Single: $120
    single_m = re.search(r"\$?\s*(\d+(?:\.\d+)?)", text)
    if single_m:
        v = float(single_m.group(1))
        return v, v
    return None, None


async def run_sweep(
    pool: asyncpg.Pool,
    sweep_type: str,
    keywords_limit: Optional[int] = None,
    max_results_per_keyword: int = 40,
    max_price: Optional[float] = None,
    score_batch_size: int = 10,
) -> dict:
    """
    Run one crawler sweep.
    sweep_type: "full" | "ending_soon" | "new_listings" | "price_check"
    Returns counts: { fetched, upserted, price_history_added, scored, errors }.
    """
    search_goodwill, score_items_fn = _get_app_imports()
    stats = {"fetched": 0, "upserted": 0, "price_history_added": 0, "scored": 0, "errors": 0}

    # Sort column: 1=EndingSoonest, 2=Newest (assumed), 0=BestMatch
    sort_column = 1 if sweep_type == "ending_soon" else (2 if sweep_type == "new_listings" else 1)

    async with pool.acquire() as conn:
        # Get keywords (rotate by category)
        rows = await conn.fetch(
            """
            SELECT sk.keyword, sk.category_id
            FROM search_keywords sk
            ORDER BY sk.category_id, sk.id
            """
        )
        if not rows:
            return stats
        keyword_tuples = [(r["keyword"], r["category_id"]) for r in rows]
        if keywords_limit:
            keyword_tuples = keyword_tuples[:keywords_limit]

    # Fetch from Goodwill (concurrent but limited concurrency)
    sem = asyncio.Semaphore(3)
    all_items = []
    seen_ids = set()

    async def fetch_one(keyword: str, category_id: int):
        async with sem:
            items = await search_goodwill(
                keyword,
                max_results=max_results_per_keyword,
                max_price=max_price,
                sort_column=sort_column,
            )
            return [(it, category_id) for it in items]

    tasks = [fetch_one(kw, cid) for kw, cid in keyword_tuples]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception):
            stats["errors"] += 1
            continue
        for item, category_id in r:
            if item["item_id"] not in seen_ids:
                seen_ids.add(item["item_id"])
                item["category_id"] = category_id
                all_items.append(item)
    stats["fetched"] = len(all_items)

    if not all_items:
        return stats

    now = datetime.now(timezone.utc)
    upserted = 0
    price_history_added = 0

    async with pool.acquire() as conn:
        for item in all_items:
            item_id = item["item_id"]
            title = item.get("title") or ""
            url = item.get("url") or f"https://shopgoodwill.com/item/{item_id}"
            current_price = float(item.get("current_price", 0))
            num_bids = int(item.get("num_bids", 0))
            end_time_raw = item.get("end_time")
            end_time_ts = None
            if end_time_raw:
                try:
                    if "T" in str(end_time_raw):
                        end_time_ts = datetime.fromisoformat(str(end_time_raw).replace("Z", "+00:00"))
                    else:
                        end_time_ts = None
                except Exception:
                    pass
            seller_name = item.get("seller_name") or ""
            image = item.get("image") or ""
            description = item.get("description") or ""
            category_id = item.get("category_id")
            buy_now_price = item.get("buy_now_price")
            seller_id = item.get("seller_id") or ""
            store_location = item.get("store_location") or ""
            shipping_price = item.get("shipping_price")

            try:
                prev = await conn.fetchrow(
                    "SELECT current_price, num_bids, first_seen_at FROM items WHERE item_id = $1",
                    item_id,
                )
                if prev:
                    # Update
                    await conn.execute(
                        """
                        UPDATE items
                        SET title = $1, description = $2, image = $3, url = $4, current_price = $5, num_bids = $6,
                            buy_now_price = $7, end_time = $8::timestamptz, seller_name = $9, last_seen_at = $10::timestamptz, updated_at = $10::timestamptz,
                            status = CASE WHEN $8 IS NOT NULL AND ($8::timestamptz) < ($10::timestamptz) THEN 'ended' ELSE 'active' END,
                            bid_velocity = CASE
                                WHEN first_seen_at IS NOT NULL AND EXTRACT(EPOCH FROM (($10::timestamptz) - first_seen_at)) > 0
                                THEN num_bids::numeric / (EXTRACT(EPOCH FROM (($10::timestamptz) - first_seen_at)) / 3600.0)
                                ELSE NULL END
                        WHERE item_id = $11
                        """,
                        title,
                        description,
                        image,
                        url,
                        current_price,
                        num_bids,
                        buy_now_price,
                        end_time_ts,
                        seller_name,
                        now,
                        item_id,
                    )
                    if prev["current_price"] != current_price or prev["num_bids"] != num_bids:
                        await conn.execute(
                            "INSERT INTO price_history (item_id, price, num_bids) VALUES ($1, $2, $3)",
                            item_id,
                            current_price,
                            num_bids,
                        )
                        price_history_added += 1
                else:
                    # Insert
                    await conn.execute(
                        """
                        INSERT INTO items (item_id, title, description, image, url, current_price, num_bids,
                            buy_now_price, end_time, seller_name, seller_id, store_location, shipping_price,
                            category_id, first_seen_at, last_seen_at, status)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $15, 'active')
                        """,
                        item_id,
                        title,
                        description,
                        image,
                        url,
                        current_price,
                        num_bids,
                        buy_now_price,
                        end_time_ts,
                        seller_name,
                        seller_id,
                        store_location,
                        shipping_price,
                        category_id,
                        now,
                    )
                upserted += 1
            except Exception as e:
                stats["errors"] += 1
                continue

    stats["upserted"] = upserted
    stats["price_history_added"] = price_history_added

    # AI scoring: batch unscored items from this sweep, skip high-price high-bid
    from datetime import timedelta
    since = now - timedelta(minutes=5)
    async with pool.acquire() as conn:
        to_score = await conn.fetch(
            """
            SELECT item_id, title, current_price, num_bids
            FROM items
            WHERE flip_score IS NULL
              AND last_seen_at >= $1
              AND (current_price <= 200 OR num_bids <= 15)
            ORDER BY last_seen_at DESC
            LIMIT 100
            """,
            since,
        )
    if not to_score:
        await _refresh_hot_items(pool)
        return stats

    items_to_score = [
        {
            "item_id": r["item_id"],
            "title": r["title"],
            "current_price": float(r["current_price"]),
            "num_bids": int(r["num_bids"]),
        }
        for r in to_score
    ]
    scores = await score_items_fn(items_to_score, f"sweep:{sweep_type}")
    scored = 0
    async with pool.acquire() as conn:
        for s in scores:
            if "item_id" not in s:
                continue
            low, high = _parse_estimated_value(s.get("estimated_value"))
            try:
                await conn.execute(
                    """
                    UPDATE items SET flip_score = $1, estimated_value = $2, estimated_low_value = $3,
                        estimated_high_value = $4, reasoning = $5, scored_at = $6
                    WHERE item_id = $7
                    """,
                    s.get("flip_score"),
                    s.get("estimated_value"),
                    low,
                    high,
                    s.get("reasoning"),
                    now,
                    s["item_id"],
                )
                scored += 1
            except Exception:
                stats["errors"] += 1
    stats["scored"] = scored

    await _refresh_hot_items(pool)
    return stats


async def _refresh_hot_items(pool: asyncpg.Pool) -> None:
    try:
        async with pool.acquire() as conn:
            await conn.execute("REFRESH MATERIALIZED VIEW CONCURRENTLY hot_items")
    except Exception as e:
        # MV may not exist yet on first run
        if "does not exist" not in str(e).lower():
            raise


def get_db_pool():
    """Return the app's db pool when running inside the app context."""
    from app import db_pool
    return db_pool
