from sentence_transformers import SentenceTransformer
import numpy as np
from groq import Groq
from dotenv import load_dotenv
import os
import PyPDF2
import io
load_dotenv()

model = SentenceTransformer('all-MiniLM-L6-v2')

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def extract_text_from_pdf(uploaded_file):
    pdf_reader= PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
    text=""
    for page in pdf_reader.pages:
        text+=page.extract_text()+"\n"
    return text

def chunk_text(text, chunk_size=500, overlap=50):
    chunks=[]
    words = text.split()
    start=0
    while start<len(words):
        end=start+chunk_size
        chunk="".join(words[start:end])
        chunks.append(chunk)
        start+=chunk_size-overlap
    return chunks

def build_index(chunks):
    embeddings=[]
    for chunk in chunks:
        vector=model.encode(chunk)
        embeddings.append(vector)
    return embeddings

def cosine_similarity(vec1,vec2):
    dot_product=np.dot(vec1,vec2)
    norm1=np.linalg.norm(vec1)
    norm2=np.linalg.norm(vec2)
    if norm1==0 or norm2==0:
        return 0.0
    return dot_product/(norm1*norm2)

def search(query, chunks, embeddings, top_k=3):
    """Find top 3 most relevant chunks to the question"""
    query_vector = model.encode(query)

    scores = []
    for i, chunk_vector in enumerate(embeddings):
        score = cosine_similarity(query_vector, chunk_vector)
        scores.append((score, i))

    scores.sort(reverse=True)

    results = []
    for score, idx in scores[:top_k]:
        results.append({
            "chunk": chunks[idx],
            "score": round(float(score), 4)
        })

    return results

def generate_answer(query, results):
    context = ""
    for i, result in enumerate(results):
        context += f""" Chunk {i+1} (relevance: {result['score']}):{result['chunk']}---"""
    
    prompt = f"""You are a helpful AI assistant.
Answer the user's question using ONLY the document context provided below.
Be clear, specific and helpful.
If the context does not contain enough information, say so honestly.

DOCUMENT CONTEXT:
{context}

USER QUESTION: {query}

ANSWER:"""

    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=500
    )

    return response.choices[0].message.content


