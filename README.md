# 🔍 RAG Document Assistant

An AI-powered document question answering system built with Retrieval-Augmented Generation (RAG).

## 🚀 Live Demo
[Try it here](https://rag-demo-nsctj8xnjvacnc6vqbpm3l.streamlit.app/)

## 💡 How It Works
1. Upload any PDF document
2. System splits it into chunks and converts them to vectors using `all-MiniLM-L6-v2`
3. Your question is converted to a vector using the same model
4. Cosine similarity finds the top 3 most relevant chunks
5. Groq LLM (Llama 3) generates an intelligent answer using those chunks

## 🛠️ Tech Stack
- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2)
- **Vector Search:** Cosine Similarity (implemented from scratch)
- **LLM:** Llama 3 via Groq API
- **Frontend:** Streamlit
- **PDF Processing:** PyPDF2

## 📦 Run Locally
```bash
git clone https://github.com/Mahmoudosa/rag-demo
cd rag-demo
pip install -r requirements.txt
streamlit run app.py
```

## 👨‍💻 Author
Mahmoud Obeidat — CS Student & AI Engineer in training
