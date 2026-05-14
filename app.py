import streamlit as st
from rag_engine import extract_text_from_pdf, chunk_text, build_index, search, generate_answer

# Page config
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="🔍",
    layout="centered"
)

# Header
st.title("🔍 RAG Document Assistant")
st.markdown("Upload any PDF and ask questions about it using AI")

st.divider()

# Step 1 — File Upload
uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    # Process the PDF only once using session state
    # session_state = memory that survives between user interactions
    if "chunks" not in st.session_state or st.session_state.file_name != uploaded_file.name:

        with st.spinner("Reading and indexing your document..."):

            # Extract text from PDF
            text = extract_text_from_pdf(uploaded_file)

            # Chunk the text
            chunks = chunk_text(text)

            # Build the vector index
            embeddings = build_index(chunks)

            # Save to session state so we don't reprocess on every question
            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings
            st.session_state.file_name = uploaded_file.name

        st.success(f"✅ Document indexed — {len(st.session_state.chunks)} chunks created")

    st.divider()

    # Step 2 — Question Input
    st.subheader("Ask a question about your document")

    query = st.text_input(
        "Your question:",
        placeholder="e.g. What is the main topic? What are the key findings?"
    )

    if st.button("🔍 Get Answer", type="primary"):
        if query.strip() == "":
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Searching document and generating answer..."):

                # Search for relevant chunks
                results = search(
                    query,
                    st.session_state.chunks,
                    st.session_state.embeddings
                )

                # Generate answer using Groq
                answer = generate_answer(query, results)

            # Show the AI answer
            st.subheader("🤖 AI Answer")
            st.write(answer)

            st.divider()

            # Show the source chunks used
            st.subheader("📄 Sources Used From Your Document")
            for i, result in enumerate(results):
                with st.expander(f"Source {i+1} — Relevance Score: {result['score']}"):
                    st.write(result['chunk'])

else:
    # Show instructions when no file uploaded yet
    st.info("👆 Upload a PDF document above to get started")

    st.markdown("""
    ### How it works:
    1. 📄 Upload any PDF document
    2. ⚙️ System automatically reads and indexes it
    3. ❓ Type any question about the document
    4. 🤖 AI reads the most relevant sections and answers you
    """)