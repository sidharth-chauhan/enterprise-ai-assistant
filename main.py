##################################################
# Imports
from sentence_transformers import SentenceTransformer
from ollama import chat
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
    



# Convert the query into an embedding and retrieve relevant chunks using similarity, Top-K and threshold filtering.
def retrieve_documents(query, k=3, threshold=0.30):
  query_embedding = model.encode(query)
  

  # print(document_embeddings.shape)
  # print(query_embedding.shape)

  similarity_scores = model.similarity(
      query_embedding,
      document_embeddings
  )

  # print(similarity_scores)
  # print(similarity_scores.shape)
  k = min(k, len(documents))

  top_scores, top_indices = similarity_scores.topk(k)

  # print(top_scores)
  # print(top_indices)


  retrieved_documents = []

  for score, index in zip(top_scores[0], top_indices[0]):
      if score.item() >= threshold:
          retrieved_documents.append(documents[index.item()])

  # print("retrieved_documents:",retrieved_documents)
  return retrieved_documents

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

documents = load_documents("data") # list of dictionaries with text, source, and chunk_id

text=[]
for doc in documents:
    text.append(doc["text"])


if not text:
    raise ValueError("No documents found.")

# Generate document embeddings once
document_embeddings = model.encode(text)


while True:
    query = input("You: ").strip()

    if query.lower() in ["exit", "quit"]:
        break

    if not query:
        continue

    answer = rag(query)

    print("Your final AI Answer is :", answer)
##################################################








