"""
Goodwill AI Search API
Uses Ollama for query expansion, result scoring, and flip potential analysis.
Scrapes ShopGoodwill.com via their internal API (no browser needed).
"""

import os
import json
import httpx
import asyncio
from pathlib import Path
from typing import Optional, Literal
from contextlib import asynccontextmanager
from fastapi import FastAPI, Query, HTTPException, Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import asyncpg
from apscheduler.schedulers.asyncio import AsyncIOScheduler

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "https://ollama.demodev.dev")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")  # or mistral, phi3, etc.
GOODWILL_API = "https://buyerapi.shopgoodwill.com/api"
DATABASE_URL = os.getenv("DATABASE_URL")

db_pool: Optional[asyncpg.Pool] = None

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS saved_items (
    id SERIAL PRIMARY KEY,
    item_id BIGINT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    current_price NUMERIC(12,2) NOT NULL,
    num_bids INT NOT NULL,
    end_time TEXT,
    seller_name TEXT,
    url TEXT NOT NULL,
    image TEXT,
    flip_score INT,
    estimated_value TEXT,
    reasoning TEXT,
    search_query TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_saved_items_item_id ON saved_items(item_id);
CREATE INDEX IF NOT EXISTS idx_saved_items_created_at ON saved_items(created_at DESC);
"""


async def _run_schema_sql(conn: asyncpg.Connection) -> None:
    schema_path = Path(__file__).parent / "schema.sql"
    if not schema_path.exists():
        return
    raw = schema_path.read_text()
    # Run each statement (split by ; at end of line to avoid splitting inside body)
    for stmt in raw.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith("--"):
            continue
        try:
            await conn.execute(stmt)
        except Exception as e:
            print(f"[Schema] {stmt[:60]}... -> {e}")


async def _seed_categories_keywords(conn: asyncpg.Connection) -> None:
    from seed_keywords import CATEGORIES, KEYWORDS_BY_CATEGORY
    for name in CATEGORIES:
        await conn.execute(
            "INSERT INTO categories (name) VALUES ($1) ON CONFLICT (name) DO NOTHING",
            name,
        )
    rows = await conn.fetch("SELECT id, name FROM categories")
    cat_by_name = {r["name"]: r["id"] for r in rows}
    for cat_name, keywords in KEYWORDS_BY_CATEGORY.items():
        cid = cat_by_name.get(cat_name)
        if not cid:
            continue
        for kw in keywords:
            await conn.execute(
                "INSERT INTO search_keywords (category_id, keyword) VALUES ($1, $2) ON CONFLICT (category_id, keyword) DO NOTHING",
                cid,
                kw,
            )
    print("[DB] Categories and keywords seeded")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db_pool
    scheduler = AsyncIOScheduler()
    if DATABASE_URL:
        try:
            db_pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=5, command_timeout=10)
            async with db_pool.acquire() as conn:
                await conn.execute(CREATE_TABLE_SQL)
                await _run_schema_sql(conn)
                n_cats = await conn.fetchval("SELECT COUNT(*) FROM categories")
                if n_cats == 0:
                    await _seed_categories_keywords(conn)
            print("[DB] Pool connected, schema ready")
            # Crawler schedules (Phase 1)
            from crawler import run_sweep
            async def job_full():
                if db_pool:
                    r = await run_sweep(db_pool, "full", keywords_limit=20, max_results_per_keyword=30)
                    print(f"[Crawler] full sweep: {r}")
            async def job_ending_soon():
                if db_pool:
                    r = await run_sweep(db_pool, "ending_soon", keywords_limit=15, max_results_per_keyword=25)
                    print(f"[Crawler] ending_soon: {r}")
            async def job_new():
                if db_pool:
                    r = await run_sweep(db_pool, "new_listings", keywords_limit=15, max_results_per_keyword=25)
                    print(f"[Crawler] new_listings: {r}")
            async def job_price_check():
                if db_pool:
                    r = await run_sweep(db_pool, "price_check", keywords_limit=10, max_results_per_keyword=20)
                    print(f"[Crawler] price_check: {r}")
            scheduler.add_job(job_full, "interval", minutes=30, id="full")
            scheduler.add_job(job_ending_soon, "interval", minutes=10, id="ending_soon")
            scheduler.add_job(job_new, "interval", minutes=15, id="new_listings")
            scheduler.add_job(job_price_check, "interval", minutes=20, id="price_check")
            scheduler.start()
            # Run one full sweep at startup to fill the DB immediately
            async def run_initial_sweep():
                if db_pool:
                    r = await run_sweep(db_pool, "full", keywords_limit=25, max_results_per_keyword=40)
                    print(f"[Crawler] initial sweep: {r}")
            asyncio.create_task(run_initial_sweep())
        except Exception as e:
            print(f"[DB] Pool failed: {e}")
            db_pool = None
    else:
        print("[DB] DATABASE_URL not set, save endpoint disabled")
    yield
    scheduler.shutdown(wait=False)
    if db_pool:
        await db_pool.close()


app = FastAPI(
    title="Goodwill AI Search",
    description="AI-powered ShopGoodwill scraper with Ollama flip-potential scoring",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural language search query")
    max_price: Optional[float] = Field(None, description="Max current bid price filter")
    max_results: int = Field(40, ge=1, le=120)
    score_results: bool = Field(True, description="Use Ollama to score flip potential")


class ScoredItem(BaseModel):
    item_id: int
    title: str
    current_price: float
    num_bids: int
    end_time: str
    seller_name: str
    url: str
    image: str
    # AI-generated fields
    flip_score: Optional[int] = Field(None, description="1-10 flip potential")
    estimated_value: Optional[str] = None
    reasoning: Optional[str] = None


class SaveItemsRequest(BaseModel):
    items: list[ScoredItem] = Field(..., description="List of items (e.g. from POST /search)")
    search_query: Optional[str] = Field(None, description="Optional search query that produced these results")


def item_to_prisma_shape(item: dict | ScoredItem, keyword: Optional[str] = None) -> dict:
    """Convert item to camelCase shape matching Prisma GoodwillQuickSearchItem for upsert."""
    d = item if isinstance(item, dict) else item.model_dump()
    out = {
        "itemId": d["item_id"],
        "title": d["title"],
        "currentPrice": float(d["current_price"]),
        "numBids": int(d["num_bids"]),
        "endTime": d["end_time"] or "",
        "sellerName": d.get("seller_name") or "",
        "url": d["url"],
        "image": d.get("image") or "",
        "flipScore": d.get("flip_score"),
        "estimatedValue": d.get("estimated_value"),
        "reasoning": d.get("reasoning"),
    }
    if keyword is not None:
        out["keyword"] = keyword
    return out


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
async def ollama_generate(prompt: str, system: str = "", temperature: float = 0.3) -> str:
    """Call Ollama's generate endpoint."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(
                f"{OLLAMA_BASE}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "system": system,
                    "stream": False,
                    "options": {"temperature": temperature},
                },
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except Exception as e:
            print(f"[Ollama error] {e}")
            return ""


async def expand_query(natural_query: str) -> dict:
    """
    Use Ollama to turn a natural language query into structured search params.
    Returns {"keywords": [...], "category": str|null, "max_price": float|null}
    """
    system = """You are a reselling expert who helps find profitable items on ShopGoodwill.com.
Given a natural language search request, extract structured search parameters.
Respond ONLY with a JSON object, no markdown, no explanation:
{
  "keywords": ["keyword1", "keyword2"],
  "category": null,
  "max_price": null,
  "reasoning": "brief explanation of search strategy"
}
- keywords: array of 1-4 specific search terms to try (most specific first)
- category: optional category hint
- max_price: suggested max price if the user wants deals
- reasoning: 1 sentence on strategy"""

    result = await ollama_generate(natural_query, system=system)
    try:
        # Strip markdown fences if present
        cleaned = result.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"keywords": [natural_query], "category": None, "max_price": None, "reasoning": "Fallback: using raw query"}


async def score_items(items: list[dict], original_query: str) -> list[dict]:
    """
    Use Ollama to score a batch of items for flip potential.
    Processes in chunks to stay within context limits.
    """
    if not items:
        return []

    system = """You are an expert reseller on eBay and other marketplaces with 20 years experience.
Score each item for flip potential (buying on Goodwill and reselling for profit).

Consider:
- Brand recognition and demand
- Current bid price vs likely resale value
- Condition clues from the title
- Number of bids (high bids = competitive, may not be a deal)
- Shipping feasibility

Respond ONLY with a JSON array. Each element:
{"item_id": 123, "flip_score": 7, "estimated_value": "$50-80", "reasoning": "brief reason"}

flip_score: 1-10 (10 = amazing flip opportunity)
estimated_value: rough eBay resale range
reasoning: 1 sentence max"""

    scored = []
    chunk_size = 10  # Process 10 items at a time to fit context window

    for i in range(0, len(items), chunk_size):
        chunk = items[i : i + chunk_size]
        # Build compact item summaries for the prompt
        summaries = []
        for item in chunk:
            summaries.append(
                f"- ID:{item['item_id']} | \"{item['title']}\" | ${item['current_price']:.2f} | {item['num_bids']} bids"
            )

        prompt = f"Original search: \"{original_query}\"\n\nItems to score:\n" + "\n".join(summaries)
        result = await ollama_generate(prompt, system=system, temperature=0.2)

        try:
            cleaned = result.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            chunk_scores = json.loads(cleaned)
            if isinstance(chunk_scores, list):
                scored.extend(chunk_scores)
        except json.JSONDecodeError:
            print(f"[Score parse error] chunk {i}")
            # Add unscored items
            for item in chunk:
                scored.append({"item_id": item["item_id"], "flip_score": None, "estimated_value": None, "reasoning": "scoring failed"})

    return scored


# ---------------------------------------------------------------------------
# ShopGoodwill API (no browser needed!)
# ---------------------------------------------------------------------------
GOODWILL_RATE_LIMIT_DELAY = float(os.getenv("GOODWILL_RATE_LIMIT_DELAY", "1.5"))  # seconds between pages
GOODWILL_MAX_RETRIES = 3


async def search_goodwill(
    keyword: str,
    max_results: int = 40,
    max_price: Optional[float] = None,
    sort_column: int = 1,
) -> list[dict]:
    """
    Hit ShopGoodwill's internal buyer API directly — no Puppeteer needed.
    sort_column: 1=EndingSoonest, 0=BestMatch, 2=Newest, 7=LowestPrice, 8=HighestPrice
    """
    # Strip quotes to avoid 403
    clean_keyword = keyword.replace('"', '').replace("'", '')

    payload = {
        "searchText": clean_keyword,
        "searchDescriptions": True,
        "sortColumn": sort_column,
        "sortDescending": True,
        "page": 1,
        "pageSize": min(max_results, 40),
        "categoryId": -1,
        "categoryLevel": 0,
        "categoryLevelNo": 0,
        "sellerName": "",
        "closedAuctions": False,
        "searchCanadaShippers": False,
        "selectedGroup": "All",
        "selectedCategoryIds": "",
        "selectedSellerIds": "",
        "lowPrice": 0,
        "highPrice": max_price or 999999,
        "searchBuyNowOnly": False,
        "searchPickupOnly": False,
        "searchNoPickupOnly": False,
        "searchOneCentShippingOnly": False,
        "useBuyerPrefs": False,
        "storeLocationIds": "",
        "savedSearchName": "",
        "isFollowSearch": False,
        "searchUSShippingOnly": False,
        "selectedCatIds": "",
        "shipCountry": "",
    }

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://shopgoodwill.com/search",
        "Origin": "https://shopgoodwill.com",
    }

    all_items = []
    page = 1

    async with httpx.AsyncClient(timeout=30.0) as client:
        while len(all_items) < max_results:
            payload["page"] = page
            last_error = None
            for attempt in range(GOODWILL_MAX_RETRIES):
                try:
                    resp = await client.post(
                        f"{GOODWILL_API}/Search/ItemListing",
                        json=payload,
                        headers=headers,
                    )
                    if resp.status_code in (403, 429):
                        wait = (2 ** attempt) + GOODWILL_RATE_LIMIT_DELAY
                        print(f"[Goodwill API] {resp.status_code}, retry in {wait:.1f}s (attempt {attempt + 1}/{GOODWILL_MAX_RETRIES})")
                        await asyncio.sleep(wait)
                        last_error = httpx.HTTPStatusError("Rate limited or blocked", request=resp.request, response=resp)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    last_error = None
                    break
                except httpx.HTTPStatusError as e:
                    if e.response.status_code not in (403, 429):
                        print(f"[Goodwill API] HTTP {e.response.status_code}: {e.response.text[:200]}")
                        break
                    last_error = e
                    wait = (2 ** attempt) + GOODWILL_RATE_LIMIT_DELAY
                    await asyncio.sleep(wait)
                except Exception as e:
                    print(f"[Goodwill API] Error: {e}")
                    last_error = e
                    break
            else:
                if last_error:
                    print(f"[Goodwill API] All retries failed: {last_error}")
                break
            if last_error is not None:
                break

            # Response structure: {"searchResults": {"items": [...], "itemCount": N}, "categoryListModel": {...}}
            search_results = data.get("searchResults", {})
            page_items = search_results.get("items", [])
            total_count = search_results.get("itemCount", 0)

            # Fallback: sometimes the response is structured differently
            if not page_items and isinstance(data, list):
                page_items = data

            if not page_items:
                break

            for item in page_items:
                all_items.append({
                    "item_id": item.get("itemId", 0),
                    "title": item.get("title", ""),
                    "current_price": float(item.get("currentPrice", 0)),
                    "num_bids": int(item.get("numBids", 0)),
                    "end_time": item.get("endTime", ""),
                    "seller_name": item.get("sellerName", ""),
                    "url": f"https://shopgoodwill.com/item/{item.get('itemId', '')}",
                    "image": item.get("imageURL", item.get("imageUrl", "")),
                })

            # Stop if we've seen everything
            if len(all_items) >= total_count or len(all_items) >= max_results:
                break

            page += 1
            await asyncio.sleep(GOODWILL_RATE_LIMIT_DELAY)

    return all_items[:max_results]


# ---------------------------------------------------------------------------
# Helpers for hot/feed responses
# ---------------------------------------------------------------------------
def _format_time_left(end_time_ts) -> str:
    if not end_time_ts:
        return ""
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    if hasattr(end_time_ts, "tzinfo") and end_time_ts.tzinfo is None:
        end_time_ts = end_time_ts.replace(tzinfo=timezone.utc)
    delta = end_time_ts - now
    total_m = int(delta.total_seconds() / 60)
    if total_m < 0:
        return "ended"
    h, m = divmod(total_m, 60)
    if h >= 24:
        d, h = divmod(h, 24)
        return f"{d}d {h}h"
    return f"{h}h {m}m"


def _row_to_hot_card(r, category_name: Optional[str] = None) -> dict:
    end_ts = r.get("end_time")
    low = float(r["estimated_low_value"]) if r.get("estimated_low_value") is not None else None
    high = float(r["estimated_high_value"]) if r.get("estimated_high_value") is not None else None
    current = float(r["current_price"]) if r.get("current_price") is not None else 0
    profit_lo = (low - current) if low is not None else None
    profit_hi = (high - current) if high is not None else None
    profit_estimate = f"${profit_lo:.0f}-{profit_hi:.0f}" if profit_lo is not None and profit_hi is not None else ""
    estimated_value = r.get("estimated_value") or (f"${low:.0f}-{high:.0f}" if low is not None and high is not None else "")
    flip_score = r.get("flip_score") if r.get("flip_score") is not None else 0
    bid_vel = r.get("bid_velocity")
    bid_velocity = float(bid_vel) if bid_vel is not None else 0.0
    image = (r.get("image") or "").replace("\\", "/")
    url = r.get("url") or ""
    return {
        "item_id": r["item_id"],
        "title": r.get("title") or "",
        "current_price": current,
        "estimated_value": estimated_value,
        "flip_score": flip_score,
        "profit_estimate": profit_estimate,
        "end_time": end_ts.isoformat() if hasattr(end_ts, "isoformat") else str(end_ts) if end_ts else None,
        "time_left": _format_time_left(end_ts),
        "num_bids": r.get("num_bids") or 0,
        "bid_velocity": bid_velocity,
        "image": image,
        "url": url,
        "reasoning": r.get("reasoning") or "",
        "category": category_name if category_name is not None else "",
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    """Check API and Ollama connectivity."""
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_BASE}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        pass
    return {"status": "ok", "ollama_connected": ollama_ok, "model": OLLAMA_MODEL}


@app.post("/crawl")
async def trigger_crawl(
    sweep_type: Literal["full", "ending_soon", "new_listings", "price_check"] = Query("full"),
    keywords_limit: int = Query(25, ge=1, le=100),
    max_results_per_keyword: int = Query(40, ge=5, le=100),
):
    """Trigger a crawler sweep now. Fetches from ShopGoodwill, upserts items, scores with AI."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    from crawler import run_sweep
    result = await run_sweep(db_pool, sweep_type, keywords_limit=keywords_limit, max_results_per_keyword=max_results_per_keyword)
    return {"sweep_type": sweep_type, "result": result}


@app.get("/hot")
async def get_hot(limit: int = Query(50, ge=1, le=100)):
    """Top hot items right now (from materialized view)."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT i.*, c.name AS category_name
            FROM hot_items i
            LEFT JOIN categories c ON c.id = i.category_id
            ORDER BY i.flip_score DESC, i.end_time ASC
            LIMIT $1
            """,
            limit,
        )
    return {"items": [_row_to_hot_card(dict(r), r.get("category_name")) for r in rows]}


@app.get("/hot/{category}")
async def get_hot_by_category(
    category: str = PathParam(..., description="Category name (e.g. Electronics)"),
    limit: int = Query(50, ge=1, le=100),
):
    """Hot items filtered by reselling category."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT i.*, c.name AS category_name
            FROM hot_items i
            JOIN categories c ON c.id = i.category_id AND c.name = $1
            ORDER BY i.flip_score DESC, i.end_time ASC
            LIMIT $2
            """,
            category,
            limit,
        )
    return {"category": category, "items": [_row_to_hot_card(dict(r), r.get("category_name")) for r in rows]}


@app.get("/ending-soon")
async def get_ending_soon(
    limit: int = Query(50, ge=1, le=100),
    hours: int = Query(24, ge=1, le=168, description="Window: items ending within this many hours (default 24)"),
):
    """Active items ending soon, ordered by end_time. Default: next 24 hours (was 2h)."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT i.*, c.name AS category_name
            FROM items i
            LEFT JOIN categories c ON c.id = i.category_id
            WHERE i.status = 'active' AND (i.flip_score IS NULL OR i.flip_score >= 5)
              AND i.end_time IS NOT NULL AND i.end_time > NOW()
              AND i.end_time < NOW() + $2 * INTERVAL '1 hour'
            ORDER BY i.end_time ASC
            LIMIT $1
            """,
            limit,
            hours,
        )
    return {"items": [_row_to_hot_card(dict(r), r.get("category_name")) for r in rows], "count": len(rows)}


@app.get("/trending")
async def get_trending(limit: int = Query(50, ge=1, le=100)):
    """Items with fastest bid velocity."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT i.*, c.name AS category_name
            FROM items i
            LEFT JOIN categories c ON c.id = i.category_id
            WHERE i.status = 'active' AND i.bid_velocity IS NOT NULL AND i.bid_velocity > 0
            ORDER BY i.bid_velocity DESC
            LIMIT $1
            """,
            limit,
        )
    return {"items": [_row_to_hot_card(dict(r), r.get("category_name")) for r in rows]}


@app.get("/deals")
async def get_deals(limit: int = Query(50, ge=1, le=100)):
    """Items with highest spread (estimated value vs current price)."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT i.*, c.name AS category_name,
                   (i.estimated_low_value - i.current_price) AS spread
            FROM items i
            LEFT JOIN categories c ON c.id = i.category_id
            WHERE i.status = 'active' AND i.estimated_low_value IS NOT NULL
              AND i.current_price < i.estimated_low_value
              AND i.end_time > NOW()
            ORDER BY spread DESC
            LIMIT $1
            """,
            limit,
        )
    return {"items": [_row_to_hot_card(dict(r), r.get("category_name")) for r in rows]}


@app.get("/item/{item_id}")
async def get_item(item_id: int = PathParam(..., description="Goodwill item ID")):
    """Full item detail + price history + AI analysis."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT i.*, c.name AS category_name FROM items i LEFT JOIN categories c ON c.id = i.category_id WHERE i.item_id = $1",
            item_id,
        )
        if not row:
            raise HTTPException(404, "Item not found")
        history = await conn.fetch(
            "SELECT price, num_bids, recorded_at FROM price_history WHERE item_id = $1 ORDER BY recorded_at DESC LIMIT 50",
            item_id,
        )
    r = dict(row)
    return {
        **_row_to_hot_card(r, r.get("category_name")),
        "description": r.get("description"),
        "seller_name": r.get("seller_name"),
        "store_location": r.get("store_location"),
        "shipping_price": r.get("shipping_price"),
        "first_seen_at": r.get("first_seen_at").isoformat() if r.get("first_seen_at") else None,
        "last_seen_at": r.get("last_seen_at").isoformat() if r.get("last_seen_at") else None,
        "scored_at": r.get("scored_at").isoformat() if r.get("scored_at") else None,
        "price_history": [
            {"price": float(h["price"]), "num_bids": h["num_bids"], "recorded_at": h["recorded_at"].isoformat() if h.get("recorded_at") else None}
            for h in history
        ],
    }


@app.get("/categories")
async def get_categories():
    """List all categories with item counts."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id, c.name, COUNT(i.item_id) AS item_count
            FROM categories c
            LEFT JOIN items i ON i.category_id = c.id AND i.status = 'active'
            GROUP BY c.id, c.name
            ORDER BY c.name
            """
        )
    return {"categories": [{"id": r["id"], "name": r["name"], "item_count": r["item_count"]} for r in rows]}


@app.get("/stats")
async def get_stats():
    """Dashboard: total items tracked, avg flip scores, top categories."""
    if not db_pool:
        raise HTTPException(503, "Database not available")
    async with db_pool.acquire() as conn:
        total = await conn.fetchval("SELECT COUNT(*) FROM items")
        active = await conn.fetchval("SELECT COUNT(*) FROM items WHERE status = 'active'")
        avg_score = await conn.fetchval("SELECT AVG(flip_score) FROM items WHERE flip_score IS NOT NULL")
        hot_count = await conn.fetchval("SELECT COUNT(*) FROM hot_items")
        top_cats = await conn.fetch(
            """
            SELECT c.name, COUNT(*) AS cnt
            FROM items i
            JOIN categories c ON c.id = i.category_id
            WHERE i.status = 'active'
            GROUP BY c.id, c.name
            ORDER BY cnt DESC
            LIMIT 5
            """
        )
    return {
        "total_items_tracked": total,
        "active_items": active,
        "hot_items_count": hot_count,
        "avg_flip_score": round(float(avg_score), 1) if avg_score is not None else None,
        "top_categories": [{"name": r["name"], "count": r["cnt"]} for r in top_cats],
    }


@app.post("/search", response_model=list[ScoredItem])
async def ai_search(req: SearchRequest):
    """
    AI-powered search:
    1. Ollama expands your natural language query into optimal search terms
    2. Hits ShopGoodwill API directly (fast, no browser)
    3. Ollama scores each result for flip potential
    """
    # Step 1: Expand query with Ollama
    expanded = await expand_query(req.query)
    keywords = expanded.get("keywords", [req.query])
    ai_max_price = expanded.get("max_price") or req.max_price

    print(f"[AI Search] Query: '{req.query}' → Keywords: {keywords}")
    print(f"[AI Search] Strategy: {expanded.get('reasoning', 'N/A')}")

    # Step 2: Search Goodwill for each keyword (deduplicate by item_id)
    seen_ids = set()
    all_items = []

    per_keyword_limit = max(req.max_results // len(keywords), 10)

    search_tasks = [
        search_goodwill(kw, max_results=per_keyword_limit, max_price=ai_max_price)
        for kw in keywords
    ]
    results = await asyncio.gather(*search_tasks, return_exceptions=True)

    for result in results:
        if isinstance(result, Exception):
            print(f"[Search error] {result}")
            continue
        for item in result:
            if item["item_id"] not in seen_ids:
                seen_ids.add(item["item_id"])
                all_items.append(item)

    if not all_items:
        return []

    # Apply price filter
    if req.max_price is not None:
        all_items = [i for i in all_items if i["current_price"] <= req.max_price]

    all_items = all_items[: req.max_results]

    # Step 3: Score with Ollama (optional)
    scores_map = {}
    if req.score_results and all_items:
        scores = await score_items(all_items, req.query)
        scores_map = {s["item_id"]: s for s in scores if "item_id" in s}

    # Merge scores into items
    output = []
    for item in all_items:
        score_data = scores_map.get(item["item_id"], {})
        output.append(ScoredItem(
            **item,
            flip_score=score_data.get("flip_score"),
            estimated_value=score_data.get("estimated_value"),
            reasoning=score_data.get("reasoning"),
        ))

    # Sort by flip_score descending (unscored items last)
    output.sort(key=lambda x: x.flip_score or 0, reverse=True)
    return output


@app.get("/search/quick")
async def quick_search(
    q: str = Query(..., description="Search keyword"),
    max_results: int = Query(20, ge=1, le=40),
    max_price: Optional[float] = Query(None),
    format: Literal["snake", "camel"] = Query("snake", description="camel = Prisma GoodwillQuickSearchItem shape for upsert"),
):
    """Direct Goodwill search without AI — fast, no Ollama needed."""
    items = await search_goodwill(q, max_results=max_results, max_price=max_price)
    if format == "camel":
        items = [item_to_prisma_shape(i, keyword=q) for i in items]
    return {"keyword": q, "count": len(items), "items": items}


@app.post("/save")
async def save_items(req: SaveItemsRequest):
    """Save (bookmark) items from search results. Requires DATABASE_URL."""
    if not db_pool:
        raise HTTPException(503, "Save disabled: DATABASE_URL not set")
    saved = 0
    async with db_pool.acquire() as conn:
        for item in req.items:
            try:
                await conn.execute(
                    """
                    INSERT INTO saved_items (item_id, title, current_price, num_bids, end_time, seller_name, url, image, flip_score, estimated_value, reasoning, search_query)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                    ON CONFLICT (item_id) DO NOTHING
                    """,
                    item.item_id,
                    item.title,
                    item.current_price,
                    item.num_bids,
                    item.end_time or None,
                    item.seller_name or None,
                    item.url,
                    item.image or None,
                    item.flip_score,
                    item.estimated_value,
                    item.reasoning,
                    req.search_query,
                )
                saved += 1
            except Exception as e:
                print(f"[Save] item {item.item_id}: {e}")
    return {"saved": saved, "total": len(req.items)}


@app.post("/analyze")
async def analyze_item(item_url: str):
    """
    Analyze a specific Goodwill item for flip potential.
    Pass the full URL or just the item ID.
    """
    # Extract item ID
    import re
    match = re.search(r"(\d{6,})", item_url)
    if not match:
        raise HTTPException(400, "Could not extract item ID from URL")
    item_id = match.group(1)

    # Fetch item details from Goodwill API
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{GOODWILL_API}/ItemDetail/GetItemDetailModelByItemId/{item_id}",
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://shopgoodwill.com/",
            },
        )
        if resp.status_code != 200:
            raise HTTPException(404, f"Item {item_id} not found")
        detail = resp.json()

    # Build analysis prompt
    title = detail.get("title", "Unknown")
    description = detail.get("description", "No description")[:500]
    price = detail.get("currentPrice", 0)
    bids = detail.get("numBids", 0)
    shipping = detail.get("shippingPrice", "Unknown")
    seller = detail.get("sellerName", "Unknown")

    prompt = f"""Analyze this Goodwill auction item for resale potential:

Title: {title}
Current Price: ${price}
Number of Bids: {bids}
Shipping: ${shipping}
Seller: {seller}
Description: {description}

Provide:
1. What this item likely is and its condition
2. Estimated eBay/marketplace resale value range
3. Flip score (1-10)
4. Best platform to resell on
5. Any red flags or things to watch for
6. Recommended max bid for profitability

Respond as JSON:
{{"item_id": {item_id}, "title": "{title}", "analysis": "...", "flip_score": N, "estimated_value": "$X-Y", "max_bid": "$Z", "best_platform": "...", "red_flags": ["..."]}}"""

    system = "You are an expert reseller with 20 years on eBay. Give practical, actionable analysis. Be conservative with estimates."
    result = await ollama_generate(prompt, system=system)

    try:
        cleaned = result.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"item_id": item_id, "title": title, "raw_analysis": result}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
