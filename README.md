# 🧠 EpisodicGraph: Distributed Long-Term Memory for Autonomous Agents

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![pgvector](https://img.shields.io/badge/pgvector-supported-green.svg)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**EpisodicGraph** is an asynchronous, highly-scalable memory server designed specifically for Multi-Agent systems (like AutoGPT, OpenHands, and LangGraph). 

It solves the critical **Context Window Exhaustion** problem in Agentic workflows.

## 🛑 The Problem
When autonomous agents run for hours, their scratchpads and context histories grow indefinitely. Eventually, they hit the `400 Bad Request: Context Length Exceeded` error from OpenAI or Anthropic. If you simply truncate the history (FIFO), the agent develops "amnesia" and forgets its original goal or previous critical steps.

## ⚡ The Solution
EpisodicGraph acts as a distributed hippocampus. Instead of keeping all history in the LLM's context window, agents push their thoughts and observations to EpisodicGraph via a non-blocking asynchronous REST API. 

When generating the next step, the agent queries EpisodicGraph. The server utilizes `pgvector` and `HNSW` (Hierarchical Navigable Small World) indexes to rapidly retrieve only the most semantically relevant, highly-important past episodes and injects them back into the context window.

### Key Features
- **AsyncPG + pgvector**: Zero-blocking I/O for high-throughput memory storage.
- **Hybrid Retrieval**: Ranks memory episodes using a combined metric of Cosine Similarity (Semantic Match), Time Decay (Recency), and Importance Score.
- **Pre-baked Embeddings**: Uses `sentence-transformers` natively, removing the latency of external OpenAI embedding API calls.

## 🏗️ Architecture

```mermaid
graph TD
    Agent[Autonomous Agent] -->|POST /memory/store| API[EpisodicGraph API]
    Agent -->|POST /memory/retrieve| API
    
    API -->|Encode| Model[Sentence-Transformers]
    API -->|Async INSERT/SELECT| PG[(PostgreSQL + pgvector)]
    
    PG -->|HNSW Index Search| API
    API -->|Relevant Context| Agent
```

## 🚀 Getting Started

### 1. Spin up the Database
The project includes a pre-configured `pgvector` container.
```bash
docker-compose up -d
```

### 2. Store a Memory
```bash
curl -X POST http://localhost:8000/v1/memory/store \
-H "Content-Type: application/json" \
-d '{"agent_id": "agent-007", "content": "The user explicitly requested that we do not use Tailwind CSS.", "importance": 0.9}'
```

### 3. Retrieve Context
```bash
curl -X POST http://localhost:8000/v1/memory/retrieve \
-H "Content-Type: application/json" \
-d '{"agent_id": "agent-007", "query": "What CSS framework should I use?", "top_k": 3}'
```

## 🤝 Contributing
Built for next-generation Agentic AI orchestration. Pull requests welcome!
