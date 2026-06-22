import asyncio
import torch
from sentence_transformers import SentenceTransformer
from episodic_graph.core import db
import numpy as np

# DEVIL MODE: Prevent PyTorch from spinning up OpenMP threads and starving the asyncio event loop
torch.set_num_threads(1)

# Lightweight embedding model for agent context
model = SentenceTransformer('all-MiniLM-L6-v2')

class EpisodicMemoryManager:
    """
    Manages long-term context for Autonomous Agents.
    Uses semantic vector search to retrieve relevant past episodes 
    to inject into the current context window without exhausting it.
    """
    @staticmethod
    async def store_memory(agent_id: str, content: str, importance: float = 1.0):
        # Generate semantic embedding asynchronously via thread pool
        embedding_array = await asyncio.to_thread(model.encode, content)
        embedding = embedding_array.tolist()
        
        async with db.pool.acquire() as conn:
            await conn.execute('''
                INSERT INTO memories (agent_id, content, embedding, importance_score)
                VALUES ($1, $2, $3, $4)
            ''', agent_id, content, embedding, importance)
            
    @staticmethod
    async def retrieve_context(agent_id: str, query: str, top_k: int = 5) -> list[str]:
        """
        Hybrid retrieval: Semantic similarity combined with recency and importance score.
        """
        query_embedding_array = await asyncio.to_thread(model.encode, query)
        query_embedding = query_embedding_array.tolist()
        
        async with db.pool.acquire() as conn:
            # DEVIL MODE: 2-Phase Query. 
            # 1. Use HNSW index (ORDER BY <=> LIMIT) for fast retrieval.
            # 2. Re-rank in memory using GREATEST to prevent negative inversion on time decay.
            records = await conn.fetch('''
                WITH top_candidates AS (
                    SELECT content, importance_score, created_at, embedding
                    FROM memories
                    WHERE agent_id = $1
                    ORDER BY embedding <=> $2::vector
                    LIMIT $3 * 10
                )
                SELECT content, 
                       (GREATEST(0, (1 - (embedding <=> $2::vector))) * importance_score) / 
                       (1 + EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - created_at))/86400) as rank_score
                FROM top_candidates
                ORDER BY rank_score DESC
                LIMIT $3
            ''', agent_id, query_embedding, top_k)
            
        return [r['content'] for r in records]
