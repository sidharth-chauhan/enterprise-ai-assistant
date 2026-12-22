##################################################
# Imports
from sentence_transformers import SentenceTransformer
from ollama import chat

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Company documents
documents = [
    "Employees receive 24 paid leaves annually.",
    "Our backend is developed using Golang.",
    "Docker is used for containerization.",
    "PostgreSQL is our primary database.",
    "Employees can work remotely twice a week."
]

# Generate document embeddings once
document_embeddings = model.encode(documents)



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

  top_scores, top_indices = similarity_scores.topk(k)

  # print(top_scores)
  # print(top_indices)


  retrieved_documents = []

  for score, index in zip(top_scores[0], top_indices[0]):
      if score.item() >= threshold:
          retrieved_documents.append(documents[index.item()])

  print("retrieved_documents:",retrieved_documents)
  return retrieved_documents

def generate_answer(query, retrieved_documents):

    if not retrieved_documents:
        return "No relevant information found."

    context = "\n".join(retrieved_documents)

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
# def generate_answer(query, retrieved_documents):
#   if not retrieved_documents:
#     return "No relevant information found."

#   else:
#       context = "\n".join(retrieved_documents)

#       prompt = f"""
#       Context:
#       {context}

#       Question:
#       {query}
#       """

#       response = chat(
#           model="qwen2.5:1.5b",
#           messages=[
#               {
#                   "role": "system",
#                   "content": (
#                       "You are a company knowledge assistant. "
#                       "Answer using only the provided context. "
#                       "If the answer is unavailable, say you do not know."
#                   )
#               },
#               {
#                   "role": "user",
#                   "content": prompt
#               }
#           ],
#           options={
#               "temperature": 0
#           }
#       )

#       # print("AI Answer:")
      
#       return response.message.content


def rag(query):
    retrieved_documents = retrieve_documents(query)
    answer = generate_answer(query, retrieved_documents)
    return answer


while True:
    query = input("You: ").strip()

    if query.lower() in ["exit", "quit"]:
        break

    if not query:
        continue

    answer = rag(query)

    print("Your final AI Answer is :", answer)
##################################################








