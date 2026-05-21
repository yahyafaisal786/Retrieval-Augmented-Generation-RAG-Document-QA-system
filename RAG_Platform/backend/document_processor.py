import os
import uuid
from pathlib import Path
from typing import List, Dict, Any, Tuple
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

class DocumentProcessor:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_file(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            return self._load_pdf(file_path)
        elif ext in (".docx", ".doc"):
            return self._load_docx(file_path), {}
        elif ext == ".txt":
            return self._load_txt(file_path), {}
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def _load_pdf(self, path: str) -> Tuple[str, Dict[str, Any]]:
        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader
        reader = PdfReader(path)
        parts = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                parts.append(f"[PAGE_{i+1}] {text}")
        return "\n".join(parts), {"pages": len(reader.pages)}

    def _load_docx(self, path: str) -> str:
        import docx
        doc = docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

    def _load_txt(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def clean_text(self, text: str) -> str:
        text = text.replace("\x00", "")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    def process_and_chunk(self, file_path: str, user_id: str, doc_id: str) -> List[Document]:
        raw_text, metadata = self.load_file(file_path)
        cleaned = self.clean_text(raw_text)
        if not cleaned.strip():
            raise ValueError("No text could be extracted from the uploaded file.")

        meta = {
            "user_id": user_id,
            "document_id": doc_id,
            "source": Path(file_path).name,
            "extension": Path(file_path).suffix.lower(),
        }
        chunks = self.splitter.create_documents([cleaned], metadatas=[meta])
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            if chunk.page_content.startswith("[PAGE_"):
                end = chunk.page_content.find("] ")
                if end != -1:
                    page_str = chunk.page_content[6:end]
                    chunk.metadata["page"] = int(page_str)
                    chunk.page_content = chunk.page_content[end + 2:]
        return chunks