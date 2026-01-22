import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

# Initialize Chroma and embedding model
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("techcorp_rag")
model = SentenceTransformer("all-MiniLM-L6-v2")

def smart_chunk_document(text, overlap_ratio=0.2):
    paragraphs = text.split("\n\n")
    chunks = []
    for i in range(len(paragraphs)):
        chunk_parts = [paragraphs[i]]
        if i + 1 < len(paragraphs):
            chunk_parts.append(paragraphs[i + 1])
        if i > 0 and overlap_ratio > 0:
            overlap_chars = int(len(paragraphs[i-1]) * overlap_ratio)
            if overlap_chars > 0:
                chunk_parts.insert(0, paragraphs[i-1][-overlap_chars:])
        chunks.append(" ".join(chunk_parts))
    return chunks

# Process documents
doc_dir = Path("/root/techcorp-docs")
for category_dir in doc_dir.iterdir():
    if category_dir.is_dir():
        for doc_file in category_dir.glob("*.md"):
            metadata = {"source": doc_file.name, "section": category_dir.name}
            content = doc_file.read_text()
            chunks = smart_chunk_document(content)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{category_dir.name}_{doc_file.stem}_chunk_{i}"
                embedding = model.encode(chunk).tolist()
                collection.add(
                    ids=[chunk_id],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[metadata]
                )
