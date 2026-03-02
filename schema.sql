-- FlipOps Hot Items — full schema
-- Run once or via migrations. Tables created IF NOT EXISTS.

-- Reselling niches + optional Goodwill category mapping
CREATE TABLE IF NOT EXISTS categories (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    goodwill_category_id INT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Keyword bank per category (crawler rotates through these)
CREATE TABLE IF NOT EXISTS search_keywords (
    id SERIAL PRIMARY KEY,
    category_id INT NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    keyword TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(category_id, keyword)
);
CREATE INDEX IF NOT EXISTS idx_search_keywords_category ON search_keywords(category_id);

-- Master item table — upserted on every crawl
CREATE TABLE IF NOT EXISTS items (
    item_id BIGINT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT,
    image TEXT,
    url TEXT NOT NULL,
    current_price NUMERIC(12,2) NOT NULL,
    num_bids INT NOT NULL,
    buy_now_price NUMERIC(12,2),
    end_time TIMESTAMPTZ,
    seller_name TEXT,
    seller_id TEXT,
    store_location TEXT,
    shipping_price NUMERIC(10,2),
    category_id INT REFERENCES categories(id),
    flip_score INT,
    estimated_value TEXT,
    estimated_low_value NUMERIC(12,2),
    estimated_high_value NUMERIC(12,2),
    reasoning TEXT,
    first_seen_at TIMESTAMPTZ DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ DEFAULT NOW(),
    scored_at TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'active',
    bid_velocity NUMERIC(10,4),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_items_status_end_time ON items(status, end_time);
CREATE INDEX IF NOT EXISTS idx_items_flip_score ON items(flip_score DESC) WHERE flip_score IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_items_category ON items(category_id);
CREATE INDEX IF NOT EXISTS idx_items_last_seen ON items(last_seen_at);

-- Price history for "jumped from $3 to $12" signals
CREATE TABLE IF NOT EXISTS price_history (
    id SERIAL PRIMARY KEY,
    item_id BIGINT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    price NUMERIC(12,2) NOT NULL,
    num_bids INT NOT NULL,
    recorded_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_price_history_item_recorded ON price_history(item_id, recorded_at DESC);

-- Top flip candidates — refreshed every crawler cycle
DROP MATERIALIZED VIEW IF EXISTS hot_items;
CREATE MATERIALIZED VIEW hot_items AS
SELECT *
FROM items
WHERE status = 'active'
  AND flip_score >= 7
  AND estimated_low_value IS NOT NULL
  AND current_price <= estimated_low_value * 0.3
  AND end_time > NOW();
CREATE UNIQUE INDEX IF NOT EXISTS idx_hot_items_item_id ON hot_items(item_id);
CREATE INDEX IF NOT EXISTS idx_hot_items_flip_score ON hot_items(flip_score DESC);
CREATE INDEX IF NOT EXISTS idx_hot_items_end_time ON hot_items(end_time);

-- User bookmarks (saved_items)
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
