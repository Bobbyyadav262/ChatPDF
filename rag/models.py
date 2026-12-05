from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    doc_name: str
    page_number: int  # 1-indexed, as shown in a PDF viewer
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_name: str
    page_number: int
    text: str

    @property
    def label(self) -> str:
        return f"{self.doc_name}, p. {self.page_number}"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
