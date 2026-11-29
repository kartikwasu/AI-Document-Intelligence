
import json
import chromadb
from pathlib import Path

def store_embeddings():

    input_path = Path("data/processed/embeddings.json")

    with open(input_path, "r", encoding="utf-8") as file:
        embedding_data = json.load(file)

    if not embedding_data:
        print("No embeddings found.")
        return

    client = chromadb.PersistentClient(
        path="data/chroma_db"
    )

    collection = client.get_or_create_collection(
        name="document_chunks"
    )

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for item in embedding_data:
        ids.append(f"chunk_{item['chunk_id']}")
        documents.append(item["text"])
        embeddings.append(item["embedding"])
        metadatas.append({
            "chunk_id": item["chunk_id"]
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("Embeddings stored successfully!")
    print("Total stored documents:", collection.count())


if __name__ == "__main__":
    try:
        store_embeddings()
    except FileNotFoundError:
        print("Error: embeddings.json not found.")
    except Exception as e:
        print("Error:", e)
