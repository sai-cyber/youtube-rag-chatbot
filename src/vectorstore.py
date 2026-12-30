from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from src.config import (
    OPENAI_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    EMBEDDING_MODEL,
    RETRIEVAL_K
)

def get_embeddings():
    # returns open ai embedding model
    return OpenAIEmbeddings(
        model = EMBEDDING_MODEL,
        api_key = OPENAI_API_KEY
    )

def get_vectorstore():
    # connect to pinecone index and return the vector store
    embeddings = get_embeddings()
    vectorstore = PineconeVectorStore(
        index_name = PINECONE_INDEX_NAME,
        embedding = embeddings,
        pinecone_api_key = PINECONE_API_KEY
    )

    return vectorstore

def upsert_chunks(chunks: list):
    # embed chunks and upsert them into pinecone
    embeddings = get_embeddings()
    vectorstore = PineconeVectorStore.from_documents(
        documents = chunks,
        embedding = embeddings,
        index_name = PINECONE_INDEX_NAME,
        pinecone_api_key = PINECONE_API_KEY
    )

def get_retriever(video_id: str):
    # return a retriever that only searches the chunks of one video
    # all videos share one pinecone index, so without the filter
    # an answer could be built from a different video's transcript
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type = "similarity",
        search_kwargs = {
            "k": RETRIEVAL_K,
            # every chunk is saved with its video_id in the metadata
            "filter": {"video_id": {"$eq": video_id}}
        }
    )
    return retriever

def is_video_indexed(video_id: str) -> bool:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)

    print(f"Looking for video_id: {video_id}")

    embeddings = get_embeddings()
    query_vector = embeddings.embed_query("test") # this is just a placeholder query to get the vector representation

    results = index.query(
        vector = query_vector,
        top_k=1,
        filter = {"video_id": {"$eq": video_id}},
        include_metadata=True
    )

    return len(results["matches"]) > 0