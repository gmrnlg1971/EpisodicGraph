import asyncpg # type: ignore
from pgvector.asyncpg import register_vector # type: ignore
from pydantic_settings import BaseSettings
from typing import Optional, Any

class Settings(BaseSettings):
    database_url: str = "postgres://postgres:postgres@localhost:5432/episodic_db"
    vector_dim: int = 384  # MiniLM-L6-v2 dimension

settings = Settings()
pool: Optional[asyncpg.Pool] = None

async def init_db() -> None:
    """
    Initializes the database connection pool and creates required tables and indices.
    """
    global pool
    
    # DEVIL MODE: Fix race condition - create extension before pool initialization
    conn = await asyncpg.connect(settings.database_url)
    try:
        await conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
    finally:
        await conn.close()
        
    # DEVIL MODE: Fix un-awaited coroutine - asyncpg requires an explicit async def or coroutine function
    async def init_connection(c: asyncpg.Connection) -> None:
        await register_vector(c)

    pool = await asyncpg.create_pool(
        settings.database_url,
        min_size=10,
        max_size=50,
        init=init_connection
    )
    
    async with pool.acquire() as conn:
        # Create episodic memory table
        await conn.execute(f'''
            CREATE TABLE IF NOT EXISTS memories (
                id SERIAL PRIMARY KEY,
                agent_id VARCHAR(255) NOT NULL,
                content TEXT NOT NULL,
                embedding vector({settings.vector_dim}),
                importance_score FLOAT DEFAULT 1.0,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        # DEVIL MODE: Added B-Tree index to prevent full table scans on agent_id
        await conn.execute('''
            CREATE INDEX IF NOT EXISTS memory_agent_id_idx 
            ON memories (agent_id)
        ''')
        # Create HNSW index for fast approximate nearest neighbor search
        await conn.execute('''
            CREATE INDEX IF NOT EXISTS memory_embedding_idx 
            ON memories USING hnsw (embedding vector_cosine_ops)
        ''')

async def close_db() -> None:
    """
    Closes the database connection pool.
    """
    if pool is not None:
        await pool.close()
