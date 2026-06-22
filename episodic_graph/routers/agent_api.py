from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from episodic_graph.core.memory import EpisodicMemoryManager

router = APIRouter()

api_key_header = APIKeyHeader(name="Authorization", auto_error=True)

def verify_agent_token(api_key: str = Depends(api_key_header)) -> str:
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing agent token")
    return api_key.replace("Bearer ", "")

class MemoryWriteRequest(BaseModel):
    content: str
    importance: float = 1.0

class MemoryReadRequest(BaseModel):
    query: str
    top_k: int = 5

@router.post("/v1/memory/store")
async def store_memory(
    request: MemoryWriteRequest,
    agent_id: str = Depends(verify_agent_token)
):
    """
    Stores a single agent thought/episode into the Vector DB.
    """
    await EpisodicMemoryManager.store_memory(
        agent_id, 
        request.content, 
        request.importance
    )
    return {"status": "success", "message": "Memory persisted to EpisodicGraph"}

@router.post("/v1/memory/retrieve")
async def retrieve_memory(
    request: MemoryReadRequest,
    agent_id: str = Depends(verify_agent_token)
):
    """
    Retrieves the most semantically relevant memories to inject into the LLM context window.
    """
    context_clips = await EpisodicMemoryManager.retrieve_context(
        agent_id, 
        request.query, 
        request.top_k
    )
    return {"status": "success", "context": context_clips}
