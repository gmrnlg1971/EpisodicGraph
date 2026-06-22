import asyncpg
from pgvector.asyncpg import register_vector
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_url: str = "postgres://postgres:postgres@localhost:5432/episodic_db"
    vector_dim: int = 384  # MiniLM-L6-v2 dimension

settings = Settings()
pool = None

async def init_db():
    global pool
    pool = await asyncpg.create_pool(
        settings.database_url,
        init=lambda conn: register_vector(conn)
    )
    
    async with pool.acquire() as conn:
        await conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
        
        # Create episodic memory table
        await conn.execute(f'''
            CREATE TABLE IF NOT EXISTS memories (
                id SERIAL PRIMARY KEY,
                agent_id VARCHAR(255) NOT NULL,
                content TEXT NOT NULL,
                embedding vector({settings.vector_dim}),
                importance_score FLOAT DEFAULT 1.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        # Create HNSW index for fast approximate nearest neighbor search
        await conn.execute('''
            CREATE INDEX IF NOT EXISTS memory_embedding_idx 
            ON memories USING hnsw (embedding vector_cosine_ops)
        ''')

async def close_db():
    await pool.close()
