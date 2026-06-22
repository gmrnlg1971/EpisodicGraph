from fastapi import FastAPI
from episodic_graph.routers import agent_api
from episodic_graph.core import db

app = FastAPI(
    title="EpisodicGraph",
    description="Distributed Episodic Memory for Autonomous Agents",
    version="1.0.0"
)

@app.on_event("startup")
async def startup():
    # In production, wait for DB to be ready via retry logic
    try:
        await db.init_db()
    except Exception as e:
        print(f"Failed to connect to db: {e}")
        raise e

@app.on_event("shutdown")
async def shutdown():
    if db.pool:
        await db.close_db()

app.include_router(agent_api.router, tags=["Memory API"])

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("episodic_graph.main:app", host="0.0.0.0", port=8000)
