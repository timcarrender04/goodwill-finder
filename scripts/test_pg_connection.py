#!/usr/bin/env python3
"""Test Postgres connection using DATABASE_URL from env. Run from project root or inside container."""
import asyncio
import os
import re


def load_dotenv(path=".env"):
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                os.environ.setdefault(k.strip(), v)


async def main():
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        print("ERROR: DATABASE_URL not set (check .env)")
        return 1
    safe = re.sub(r":([^@]+)@", ":****@", url)
    print(f"Connecting to {safe.split('@')[1] if '@' in safe else '...'} ...")
    try:
        import asyncpg
        conn = await asyncpg.connect(url, timeout=10)
        try:
            row = await conn.fetchrow(
                "SELECT current_database(), current_user, version();"
            )
            print("OK | database:", row["current_database"], "| user:", row["current_user"])
            print("Server:", row["version"].split(",")[0])
        finally:
            await conn.close()
        print("Connection test passed.")
        return 0
    except ModuleNotFoundError:
        print("ERROR: asyncpg not installed. Run: pip install asyncpg")
        return 1
    except Exception as e:
        print("ERROR:", e)
        return 1


if __name__ == "__main__":
    exit(asyncio.run(main()))
