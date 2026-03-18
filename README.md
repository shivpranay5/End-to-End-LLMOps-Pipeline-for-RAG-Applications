# LLMOps Pipeline for RAG Applications

An end-to-end LLMOps pipeline for fine-tuning, evaluating, and deploying open-source LLMs with Retrieval-Augmented Generation (RAG) capabilities.

## Features

- Fine-tuning pipeline for open-source LLMs using HuggingFace models
- **Multi-Agent RAG System** with intelligent orchestration:
  - Query routing agent for category-based routing
  - Fact-checking agent for hallucination detection
  - Response synthesis agent for multi-source answers
  - LangGraph orchestration workflow
- RAG system implementation with LangChain
- Qdrant vector store with multi-collection support
- Ollama support for local LLM development
- FastAPI backend for serving LLM applications
- Version-controlled prompt management with A/B testing
- Experiment tracking with Comet ML
- CI/CD pipeline with GitHub Actions
- Data and model versioning with DVC

## Getting Started

### Prerequisites

- Python 3.9+
- Poetry
- Docker
- Git
- DVC
- Qdrant (for vector database) - can run via Docker: `docker run -p 6333:6333 qdrant/qdrant`
- Ollama (optional, for local LLM development)

### Installation

1. Clone the repository:
```bash
git clone 
cd llmops-rag-pipeline
```


2. Install dependencies:
```bash
poetry install
```

3. Set up environment variables:
```bash
cp .env.example .env
```

Edit `.env` and configure:
- `QDRANT_HOST`: Qdrant server host (default: localhost)
- `QDRANT_PORT`: Qdrant server port (default: 6333)
- `LLM_BACKEND`: LLM backend - "huggingface" or "ollama" (default: huggingface)
- `OLLAMA_BASE_URL`: Ollama API URL (default: http://localhost:11434)
- `OLLAMA_MODEL`: Ollama model name (default: phi3)

4. Start Qdrant (if not running):
```bash
docker run -p 6333:6333 qdrant/qdrant
```

5. (Optional) Start Ollama for local development:
```bash
ollama serve
ollama pull phi3  
```


### Running the Application

Start the FastAPI server:

```bash
poetry run uvicorn app.main:app --reload
```


### Running the Pipeline

Execute the DVC pipeline:
```bash
poetry run dvc repro
```

## Multi-Agent RAG System

The system includes a sophisticated multi-agent architecture:

1. **Query Routing Agent**: Classifies questions and routes to specialized RAG pipelines (technical docs, financial data, general knowledge)
2. **Fact-Checking Agent**: Validates LLM responses against retrieved documents and flags hallucinations
3. **Response Synthesis Agent**: Combines outputs from multiple retrievers/models and resolves conflicts

See [docs/agents.md](docs/agents.md) for detailed documentation.

### API Endpoints

**Multi-Agent Query** (recommended):
```bash
POST /api/multi-agent/query
{
  "question": "Your question here",
  "category_hints": ["technical_docs"],  # optional
  "experiment_id": "exp-123"  # optional
}
```

**Legacy Single-Agent Query** (still supported):
```bash
POST /api/query
{
  "question": "Your question here",
  "experiment_id": "exp-123"  # optional
}
```

**Index Document with Category**:
```bash
POST /api/multi-agent/index-document
{
  "content": "Document content",
  "category": "technical_docs",  # or "financial_data", "general_knowledge"
  "metadata": {"source": "example"}
}
```

### Migration from ChromaDB

To migrate existing ChromaDB data to Qdrant:

```bash
python scripts/migrate_chromadb_to_qdrant.py
```

## Project Structure

- `app/`: FastAPI application
  - `api/`: API routes
  - `agents/`: Multi-agent system components
    - `routing_agent.py`: Query routing agent
    - `fact_checking_agent.py`: Fact-checking agent
    - `synthesis_agent.py`: Response synthesis agent
    - `orchestration_graph.py`: LangGraph workflow orchestration
  - `core/`: Core configuration
  - `models/`: Pydantic models
  - `services/`: Business logic services
    - `multi_agent_rag_service.py`: Main multi-agent service
    - `vector_store_service.py`: Qdrant vector store service
    - `specialized_rag_service.py`: Category-specific RAG services
  - `utils/`: Utility modules
    - `llm_factory.py`: LLM factory for Ollama/HuggingFace
- `data/`: Data directories (managed by DVC)
  - `raw/`: Raw data
  - `processed/`: Processed data
  - `models/`: Fine-tuned models
  - `prompts/`: Versioned prompts
  - `vectordb/`: Vector database (ChromaDB, legacy)
- `scripts/`: Processing and training scripts
  - `migrate_chromadb_to_qdrant.py`: Migration script
- `tests/`: Test files
  - `test_agents/`: Agent unit tests
  - `test_multi_agent_integration.py`: Integration tests

## License

This project is licensed under the MIT License - see the LICENSE file for details.
