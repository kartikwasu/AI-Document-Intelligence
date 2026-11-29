
import chromadb
from sentence_transformers import SentenceTransformer


def search_documents(query, top_k=3):

    # Load the same embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Convert user question into embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # Connect to existing ChromaDB
    client = chromadb.PersistentClient(
        path="data/chroma_db"
    )

    collection = client.get_collection(
        name="document_chunks"
    )

    if collection.count() == 0:
        print("No documents available in database.")
        return

    # Search relevant documents
    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=min(top_k, collection.count())
    )

    # Display results
    print("\nUser Question:", query)
    print("\nRelevant Document Chunks:")

    for i, document in enumerate(
        results["documents"][0], start=1
    ):

        metadata = results["metadatas"][0][i - 1]

        distance = results["distances"][0][i - 1]

        print("\nResult:", i)
        print("Chunk ID:", metadata["chunk_id"])
        print("Distance:", round(distance, 4))
        print("Content:", document)


if __name__ == "__main__":

    try:

        user_query = input(
            "Enter your question about the document: "
        )

        search_documents(user_query, top_k=3)

    except Exception as e:
        print("Error during semantic search:", e)
