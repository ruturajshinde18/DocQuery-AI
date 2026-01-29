"""LangGraph-based RAG pipeline with relevance checking using Ollama."""

from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

from app.config import get_settings
from app.services.vectorstore import get_vector_store


class RAGState(TypedDict):
    """State for the RAG pipeline."""

    query: str
    retrieved_chunks: list[dict[str, Any]]
    relevance_scores: list[float]
    is_relevant: bool
    answer: str
    sources: list[dict[str, Any]]


class RAGPipeline:
    """LangGraph-based RAG pipeline with relevance checking using Ollama."""

    def __init__(self):
        self.settings = get_settings()
        self._llm: ChatOllama | None = None
        self._graph: StateGraph | None = None
        self._compiled_graph = None

    @property
    def llm(self) -> ChatOllama:
        """Lazy-load LLM."""
        if self._llm is None:
            self._llm = ChatOllama(
                model=self.settings.llm_model,
                temperature=self.settings.llm_temperature,
                base_url=self.settings.ollama_base_url,
            )
        return self._llm

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(RAGState)

        # Add nodes
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("check_relevance", self._check_relevance_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("refuse", self._refuse_node)

        # Set entry point
        workflow.set_entry_point("retrieve")

        # Add edges
        workflow.add_edge("retrieve", "check_relevance")
        workflow.add_conditional_edges(
            "check_relevance",
            self._route_based_on_relevance,
            {
                "generate": "generate",
                "refuse": "refuse",
            },
        )
        workflow.add_edge("generate", END)
        workflow.add_edge("refuse", END)

        return workflow

    @property
    def graph(self):
        """Get compiled graph."""
        if self._compiled_graph is None:
            self._graph = self._build_graph()
            self._compiled_graph = self._graph.compile()
        return self._compiled_graph

    async def _retrieve_node(self, state: RAGState) -> dict[str, Any]:
        """Retrieve relevant chunks from vector store."""
        vector_store = get_vector_store()
        results = await vector_store.search(
            state["query"],
            top_k=self.settings.top_k_results,
        )

        chunks = []
        scores = []
        for chunk, score in results:
            chunks.append(chunk)
            scores.append(score)

        return {
            "retrieved_chunks": chunks,
            "relevance_scores": scores,
        }

    async def _check_relevance_node(self, state: RAGState) -> dict[str, Any]:
        """Check if retrieved chunks are relevant to the query."""
        chunks = state["retrieved_chunks"]
        scores = state["relevance_scores"]

        if not chunks:
            return {"is_relevant": False}

        # Check if we have sufficiently relevant chunks
        threshold = self.settings.relevance_threshold
        relevant_count = sum(1 for s in scores if s >= threshold)

        # Need at least one chunk above threshold
        if relevant_count == 0:
            # Use LLM to double-check relevance
            is_relevant = await self._llm_relevance_check(
                state["query"],
                chunks[:3],  # Check top 3 chunks
            )
            return {"is_relevant": is_relevant}

        return {"is_relevant": True}

    async def _llm_relevance_check(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> bool:
        """Use LLM to check if chunks are relevant to query."""
        if not chunks:
            return False

        context = "\n\n".join([c["content"][:500] for c in chunks])

        messages = [
            SystemMessage(content="""You are a relevance checker. Determine if the provided context contains information that can help answer the user's question.
Respond with only 'YES' if the context is relevant and helpful, or 'NO' if it's not relevant."""),
            HumanMessage(content=f"""Question: {query}

Context:
{context}

Is this context relevant to answer the question? Reply with only YES or NO."""),
        ]

        response = await self.llm.ainvoke(messages)
        return "YES" in response.content.strip().upper()

    def _route_based_on_relevance(self, state: RAGState) -> str:
        """Route to generate or refuse based on relevance."""
        return "generate" if state["is_relevant"] else "refuse"

    async def _generate_node(self, state: RAGState) -> dict[str, Any]:
        """Generate answer using retrieved context."""
        chunks = state["retrieved_chunks"]
        scores = state["relevance_scores"]

        # Build context from chunks
        context_parts = []
        sources = []
        
        for i, (chunk, score) in enumerate(zip(chunks, scores)):
            context_parts.append(f"[Source {i + 1}]: {chunk['content']}")
            sources.append({
                "document_id": chunk["document_id"],
                "document_name": chunk["document_name"],
                "content": chunk["content"][:300] + "..." if len(chunk["content"]) > 300 else chunk["content"],
                "relevance_score": score,
                "page_number": chunk.get("page_number"),
            })

        context = "\n\n".join(context_parts)

        messages = [
            SystemMessage(content="""You are a helpful AI assistant that answers questions based on the provided context.

Instructions:
1. Answer the question using ONLY the information from the provided context
2. If the context doesn't fully answer the question, acknowledge what you can answer and what's missing
3. Be concise but comprehensive
4. Reference which source(s) you used when relevant
5. If you're unsure, say so"""),
            HumanMessage(content=f"""Context:
{context}

Question: {state['query']}

Answer:"""),
        ]

        response = await self.llm.ainvoke(messages)

        return {
            "answer": response.content,
            "sources": sources,
        }

    async def _refuse_node(self, state: RAGState) -> dict[str, Any]:
        """Generate a refusal response when context is insufficient."""
        return {
            "answer": "I don't have enough relevant information in the uploaded documents to answer this question. Please upload documents related to your query, or try rephrasing your question.",
            "sources": [],
        }

    async def query(
        self,
        query: str,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Execute RAG query and return results."""
        initial_state: RAGState = {
            "query": query,
            "retrieved_chunks": [],
            "relevance_scores": [],
            "is_relevant": False,
            "answer": "",
            "sources": [],
        }

        # Run the graph
        final_state = await self.graph.ainvoke(initial_state)

        return {
            "answer": final_state["answer"],
            "sources": final_state["sources"],
            "has_sufficient_context": final_state["is_relevant"],
            "query": query,
        }


# Global pipeline instance
_rag_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline instance."""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline
