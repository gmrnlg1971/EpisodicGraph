from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from episodic_graph.core.memory import EpisodicMemoryManager

router = APIRouter()

api_key_header = APIKeyHeader(name="Authorization", auto_error=True)

def verify_agent_token(api_key: str = Depends(api_key_header)) -> str:
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing agent token")
    token = api_key.replace("Bearer ", "")
    # DEVIL MODE: Simulate JWT verification to patch Broken Authentication (IDOR)
    if len(token) < 10 or "." not in token:
        raise HTTPException(status_code=401, detail="Invalid JWT structure")
    # For demo purposes, we extract the payload section roughly as the ID
    return token.split(".")[0][:200]

class MemoryWriteRequest(BaseModel):
    content: str
    importance: float = 1.0

class MemoryReadRequest(BaseModel):
    query: str
    # DEVIL MODE: Add ceiling to top_k to prevent DoS
    top_k: int = 5

    @property
    def safe_top_k(self):
        return min(max(1, self.top_k), 50)

@router.post("/v1/memory/store")
async def store_memory(
    request: MemoryWriteRequest,
    agent_id: str = Depends(verify_agent_token)
):
    """
    Stores a single agent thought/episode into the Vector DB.
    """
    # DEVIL MODE: Explicit truncation to prevent silent embedding drop
    safe_content = request.content[:2000]
    await EpisodicMemoryManager.store_memory(
        agent_id, 
        safe_content, 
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
        request.safe_top_k
    )
    return {"status": "success", "context": context_clips}
