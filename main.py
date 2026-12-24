##################################################
# Imports
from sentence_transformers import SentenceTransformer
from ollama import chat
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import psycopg

from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from pgvector import Vector

from psycopg.rows import dict_row
import sys

load_dotenv()
# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


#  Load all TXT files, split them into chunks and attach metadata.
def load_documents(folder_path):

    # file_path= Path(file_path)

    folder= Path(folder_path)
    files=folder.glob("*.txt")
    documents=[]

    text_splitter= RecursiveCharacterTextSplitter(
        chunk_size=180,
        chunk_overlap=30,
        length_function=len
    )

    for file in sorted(files):
        text= file.read_text(encoding='utf-8')

        chunks= text_splitter.split_text(text) # split_text returns a list

        for index, chunk in enumerate(chunks):

            document={
                "text": chunk,
                "source": file.name,
                "chunk_id": index
            }
            
            documents.append(document)  # Append only the text content


    
    return documents
    
def get_connection():

    conn = psycopg.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        row_factory=dict_row
    )

    register_vector(conn)

    return conn

# Convert the query into an embedding and retrieve relevant chunks using similarity, Top-K and threshold filtering.
def retrieve_documents(query, k=3, threshold=0.30):

    query_embedding = model.encode(query)

    query_vector = Vector(query_embedding)

    with get_connection() as conn:

        results = conn.execute(
            """
            SELECT
                content AS text,
                source,
                chunk_id,
                1 - (embedding <=> %s) AS similarity
            FROM documents
            WHERE 1 - (embedding <=> %s) >= %s
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (
                query_vector,
                query_vector,
                threshold,
                query_vector,
                k
            )
        ).fetchall()


    return results

# Extract text from retrieved chunks and send it with the query to the LLM to generate an answer.
def generate_answer(query, retrieved_documents):

    if not retrieved_documents:
        return "No relevant information found."

    texts = []

    for doc in retrieved_documents:
        texts.append(doc["text"])

    context = "\n".join(texts)

    response = chat(
        model="qwen2.5:1.5b",
        messages=[
            {
                "role": "system",
                "content": """
You are a helpful company assistant.
Use the provided context to answer questions.
Understand short questions and spelling mistakes.
Answer directly and concisely.
If the context cannot answer the question,
say "I don't know".
"""
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ],
        options={
            "temperature": 0
        }
    )

    return response.message.content


# Coordinate retrieval and generation, then return the answer with unique source filenames.
def rag(query):

    retrieved_documents = retrieve_documents(query)

    answer = generate_answer(query, retrieved_documents)

    sources = []

    for doc in retrieved_documents:
        if doc["source"] not in sources:
            sources.append(doc["source"])

    return {
        "answer": answer,
        "sources": sources
    }

def ingest_documents():

    documents = load_documents("data")

    if not documents:
        raise ValueError("No documents found.")

    texts = [doc["text"] for doc in documents]

    embeddings = model.encode(texts)

    with get_connection() as conn:

        for doc, embedding in zip(documents, embeddings):

            conn.execute(
                """
                INSERT INTO documents
                (content, source, chunk_id, embedding)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (source, chunk_id)
                DO NOTHING
                """,
                (
                    doc["text"],
                    doc["source"],
                    doc["chunk_id"],
                    Vector(embedding)
                )
            )

    print("Ingestion completed.")

if len(sys.argv) > 1 and sys.argv[1] == "ingest":

    ingest_documents()

    sys.exit(0)

while True:
    query = input("You: ").strip()

    if query.lower() in ["exit", "quit"]:
        break

    if not query:
        continue

    result = rag(query)

    print("Answer:", result["answer"])
    print("Sources:", result["sources"])

    
##################################################








