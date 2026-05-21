from typing import List
from langchain.schema import Document, HumanMessage, SystemMessage, AIMessage
from langchain_ollama import ChatOllama
# from backend.vector_store import get_vector_store
# from backend.memory import get_memory_manager
# from backend.config import get_settings
# from backend.models import SourceCitation, ChatResponse
from vector_store import get_vector_store
from memory import get_memory_manager
from config import get_settings
from models import SourceCitation, ChatResponse

class RAGEngine:
    def __init__(self):
        self.settings = get_settings()
        self.vector_store = get_vector_store()
        self.memory = get_memory_manager()
        self.llm = ChatOllama(
            model=self.settings.LLM_MODEL,
            base_url=self.settings.LLM_BASE_URL,
            temperature=0.1,
        )
        self.system_prompt = (
            "You are a precise document Q&A assistant. Use ONLY the provided context to answer. "
            "If the answer is not in the context, say 'I don't have enough information to answer this.' "
            "Always cite your sources using the format [Source: {{document_name}}, Chunk: {{chunk_index}}]. "
            "Be concise and accurate."
        )

    def _format_context(self, docs: List[Document]):
        parts = []
        citations = []
        for i, doc in enumerate(docs):
            meta = doc.metadata
            name = meta.get("source", "Unknown")
            idx = meta.get("chunk_index", i)
            parts.append(f"[Source: {name}, Chunk: {idx}]\n{doc.page_content}")
            citations.append(
                SourceCitation(
                    document_id=meta.get("document_id", "unknown"),
                    document_name=name,
                    page=meta.get("page"),
                    chunk_index=idx,
                    content_preview=doc.page_content[:300],
                )
            )
        return "\n\n".join(parts), citations

    def _build_prompt(self, context: str, question: str, history: List):
        messages = [SystemMessage(content=self.system_prompt)]
        for msg in history[-6:]:
            if isinstance(msg, HumanMessage):
                messages.append(HumanMessage(content=msg.content))
            elif isinstance(msg, AIMessage):
                messages.append(AIMessage(content=msg.content))
        messages.append(
            HumanMessage(
                content=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer with citations:"
            )
        )
        return messages

    def ask(
        self, user_id: str, session_id: str, question: str, top_k: int = 5
    ) -> ChatResponse:
        docs = self.vector_store.similarity_search(question, user_id, k=top_k)
        if not docs:
            return ChatResponse(
                answer="I don't have enough information to answer this. No relevant documents found.",
                sources=[],
                session_id=session_id,
                retrieved_chunks=0,
            )

        context, citations = self._format_context(docs)
        history = self.memory.get_messages(session_id)
        messages = self._build_prompt(context, question, history)
        response = self.llm.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)

        self.memory.add_human_message(session_id, question)
        self.memory.add_ai_message(session_id, answer)

        return ChatResponse(
            answer=answer,
            sources=citations,
            session_id=session_id,
            retrieved_chunks=len(docs),
        )