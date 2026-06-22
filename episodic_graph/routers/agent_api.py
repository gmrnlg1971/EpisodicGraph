from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from episodic_graph.core.memory import EpisodicMemoryManager

router = APIRouter()

class MemoryWriteRequest(BaseModel):
    agent_id: str
    content: str
    importance: float = 1.0

class MemoryReadRequest(BaseModel):
    agent_id: str
    query: str
    top_k: int = 5

@router.post("/v1/memory/store")
async def store_memory(request: MemoryWriteRequest):
    """
    Stores a single agent thought/episode into the Vector DB.
    """
    await EpisodicMemoryManager.store_memory(
        request.agent_id, 
        request.content, 
        request.importance
    )
    return {"status": "success", "message": "Memory persisted to EpisodicGraph"}

@router.post("/v1/memory/retrieve")
async def retrieve_memory(request: MemoryReadRequest):
    """
    Retrieves the most semantically relevant memories to inject into the LLM context window.
    """
    context_clips = await EpisodicMemoryManager.retrieve_context(
        request.agent_id, 
        request.query, 
        request.top_k
    )
    return {"status": "success", "context": context_clips}
