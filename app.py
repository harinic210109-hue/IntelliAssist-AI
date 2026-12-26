import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from dotenv import dotenv_values
from google import genai
from pathlib import Path
from reportlab.pdfgen import canvas
from io import BytesIO
from sentence_transformers import SentenceTransformer
import chromadb
from docx import Document
st.set_page_config(
    page_title="IntelliAssist AI",
    page_icon="📚",
    layout="wide"
)

env_path = Path(__file__).resolve().parent / "env_backup" / ".env"

env_values = dotenv_values(env_path)

api_key = env_values.get("GEMINI_API_KEY")

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

client = genai.Client(api_key=api_key) if api_key else None
@st.cache_resource
def load_embedding_model():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model
@st.cache_resource
def load_chroma_collection():
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(
        name="intelliassist_documents"
    )
    return collection
st.title("IntelliAssist AI")
st.subheader("Smart Document AI Assistant")
def store_chunks_in_chroma(page_chunks):
    collection = load_chroma_collection()
    model = load_embedding_model()

    # Remove previously stored document chunks
    existing_data = collection.get()

    if existing_data["ids"]:
        collection.delete(ids=existing_data["ids"])

    texts = [chunk["text"] for chunk in page_chunks]
    embeddings = model.encode(texts).tolist()

    ids = [f"chunk_{i}" for i in range(len(texts))]

    metadatas = [
        {"page": chunk["page"]}
        for chunk in page_chunks
    ]

    if texts:
        collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    return collection
def semantic_search(question, top_k=5):
    collection = load_chroma_collection()
    model = load_embedding_model()

    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k
    )

    relevant_chunks = []

    if results["documents"] and results["documents"][0]:
        for text, metadata in zip(
            results["documents"][0],
            results["metadatas"][0]
        ):
            relevant_chunks.append({
                "text": text,
                "page": metadata["page"]
            })

    return relevant_chunks
st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #A78BFA;
}
.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #4F46E5);
    color: white;
    border-radius: 10px;
    padding: 10px 24px;
    font-weight: bold;
    border: none;
}

.stTextInput input {
    background-color: #1E293B;
    color: white;
    border: 1px solid #7C3AED;
    border-radius: 10px;
    padding: 12px;
}

.stButton > button:hover {
    background-color: #6D28D9;
    color: white;
}
.stFileUploader {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #7C3AED;
}

.stFileUploader label {
    color: #A78BFA;
}
div[data-testid="stAlert"] {
    background-color: #1E293B;
    border: 1px solid #7C3AED;
    border-radius: 12px;
}

div[data-testid="stMarkdownContainer"] {
    color: #E2E8F0;
}
div[data-testid="stFileUploaderDropzone"] {
    background-color: #1E293B !important;
    border: 1px dashed #A78BFA !important;
    border-radius: 12px !important;
}

div[data-testid="stFileUploaderDropzone"] button {
    background-color: #7C3AED !important;
    color: white !important;
    border: none !important;
}

div[data-testid="stFileUploader"] label {
    color: #A78BFA !important;
}
</style>
""", unsafe_allow_html=True)
st.write("Upload your PDF and ask questions about its content.")

uploaded_file = st.file_uploader(
    "Upload your document (PDF, TXT, DOCX)",
    type=["pdf", "txt", "docx"]
)


def create_chunks(text, chunk_size=500):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks

def create_page_chunks(pdf_pages, chunk_size=500):
    chunks = []

    for page_number, page in enumerate(pdf_pages, start=1):
        page_text = page.extract_text()

        if page_text:
            words = page_text.split()

            for i in range(0, len(words), chunk_size):
                chunk_text = " ".join(words[i:i + chunk_size])

                if chunk_text.strip():
                    chunks.append({
                        "text": chunk_text,
                        "page": page_number
                    })

    return chunks


def retrieve_relevant_chunks(question, chunks):
    if not chunks or not question.strip():
        return []

    documents = chunks + [question]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    question_vector = tfidf_matrix[-1]
    chunk_vectors = tfidf_matrix[:-1]

    similarities = cosine_similarity(
        question_vector,
        chunk_vectors
    ).flatten()

    top_indices = similarities.argsort()[::-1][:3]

    results = []
    for index in top_indices:
        if similarities[index] > 0:
            results.append(chunks[index])

    return results

def retrieve_page_chunks(question, page_chunks):
    if not page_chunks or not question.strip():
        return []

    documents = [chunk["text"] for chunk in page_chunks] + [question]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    similarities = cosine_similarity(
        tfidf_matrix[-1],
        tfidf_matrix[:-1]
    ).flatten()

    top_indices = similarities.argsort()[::-1][:3]

    results = []

    for index in top_indices:
        if similarities[index] > 0:
            results.append(page_chunks[index])

    return results

def generate_local_answer(question, relevant_chunks):
    if not relevant_chunks:
        return "No relevant information found."

    stop_words = {
        "what", "is", "are", "the", "a", "an", "in",
        "of", "to", "for", "and", "how", "why", "does"
    }

    keywords = {
        word.lower()
        for word in re.findall(r"\b\w+\b", question)
        if word.lower() not in stop_words
    }

    sentences = []

    for chunk in relevant_chunks:
        parts = re.split(r"(?<=[.!?])\s+", chunk)
        sentences.extend(parts)

    scored_sentences = []

    for sentence in sentences:
        words = set(
            word.lower()
            for word in re.findall(r"\b\w+\b", sentence)
        )

        score = len(keywords.intersection(words))

        if score > 0:
            scored_sentences.append((score, sentence))

    scored_sentences.sort(reverse=True)

    answer = [
        sentence for score, sentence in scored_sentences[:3]
    ]

    if answer:
        return " ".join(answer)

    return "Relevant content was found, but a clear answer could not be extracted."
def generate_ai_answer(question, relevant_chunks):
    if client is None:
        return "Gemini API is not configured."

    context = "\n\n".join(
         chunk["text"] for chunk in relevant_chunks
    )

    prompt = f"""
    Answer the question using only the context below.

    Context:
    {context}

    Question:
    {question}

    Give a clear and simple answer.
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        return response.text

    except Exception as e:
        return f"Gemini API Error: {e}"
def analyze_sentiment_and_intent(document_text):
    if client is None:
        return "Gemini API is not configured."

    prompt = f"""
    Analyze the following document.

    1. Sentiment Analysis:
    Identify whether the overall sentiment is Positive, Negative, or Neutral.
    Give a short reason.

    2. Intent Analysis:
    Identify the main purpose of the document.
    Examples: Informative, Request, Complaint, Instruction, Educational.

    Give the result in a clear format.

    Document:
    {document_text[:10000]}
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        return response.text

    except Exception as e:
        return f"Analysis Error: {e}"
def generate_pdf_summary(pdf_text):
    if client is None:
        return "Gemini API is not configured."

    prompt = f"""
    Summarize the following PDF document.

    Include:
    1. Main topic
    2. Important concepts
    3. Key points
    4. Important conclusions

    Use simple English and clear bullet points.

    PDF Content:
    {pdf_text}
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        return response.text

    except Exception as e:
        return f"Gemini API Error: {e}"
def create_summary_pdf(summary):
    buffer = BytesIO()

    pdf = canvas.Canvas(buffer)
    pdf.setTitle("IntelliAssist AI - PDF Summary")

    width, height = 595, 842
    y = height - 50

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, y, "IntelliAssist AI - PDF Summary")

    y -= 40
    pdf.setFont("Helvetica", 11)

    for line in summary.split("\n"):
        words = line.split()
        current_line = ""

        for word in words:
            test_line = current_line + " " + word

            if pdf.stringWidth(test_line, "Helvetica", 11) > 490:
                pdf.drawString(50, y, current_line)
                y -= 18
                current_line = word
            else:
                current_line = test_line.strip()

            if y < 50:
                pdf.showPage()
                pdf.setFont("Helvetica", 11)
                y = height - 50

        if current_line:
            pdf.drawString(50, y, current_line)
            y -= 18

        if y < 50:
            pdf.showPage()
            pdf.setFont("Helvetica", 11)
            y = height - 50

    pdf.save()

    buffer.seek(0)
    return buffer
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_summary" not in st.session_state:
    st.session_state.pdf_summary = ""
if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None

if uploaded_file:
    current_file = uploaded_file.name

    if st.session_state.last_uploaded_file != current_file:
        st.session_state.chat_history = []
        st.session_state.pdf_summary = ""
        st.session_state.document_analysis = ""
        st.session_state.last_uploaded_file = current_file

    st.success("Document uploaded successfully!")

    extracted_text = ""
    page_chunks = []

    file_extension = uploaded_file.name.split(".")[-1].lower()

    if file_extension == "pdf":
       try:
        pdf_reader = PdfReader(uploaded_file)

        for page in pdf_reader.pages:
            page_text = page.extract_text()

            if page_text:
                extracted_text += page_text + "\n"

        page_chunks = create_page_chunks(pdf_reader.pages)

       except Exception:
            st.warning(
               "Unable to read this PDF. Please upload a valid PDF document."
            )
            st.stop()

    elif file_extension == "txt":
        extracted_text = uploaded_file.getvalue().decode(
            "utf-8", errors="replace"
        )

        text_chunks = create_chunks(extracted_text)

        page_chunks = [
            {"text": chunk, "page": "TXT Document"}
            for chunk in text_chunks
        ]

    elif file_extension == "docx":
        doc = Document(uploaded_file)

        extracted_text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        )

        text_chunks = create_chunks(extracted_text)

        page_chunks = [
            {"text": chunk, "page": "DOCX Document"}
            for chunk in text_chunks
        ]

    if extracted_text.strip():
        st.success("Document text extracted successfully!")

        store_chunks_in_chroma(page_chunks)
        st.subheader("Sentiment & Intent Analysis")

        if st.button("Analyze Document"):
            with st.spinner("Analyzing document..."):
                analysis = analyze_sentiment_and_intent(
                    extracted_text
                )

                st.session_state.document_analysis = analysis

        if "document_analysis" in st.session_state:
            st.write(st.session_state.document_analysis)
        st.subheader("Document Summary")

        if st.button("Generate PDF Summary"):
            with st.spinner("Generating PDF Summary..."):
                summary = generate_pdf_summary(extracted_text)
                st.session_state.pdf_summary = summary

        if st.session_state.pdf_summary:
            st.write(st.session_state.pdf_summary)

            pdf_file = create_summary_pdf(
                st.session_state.pdf_summary
            )

            st.download_button(
                label="Download PDF Summary",
                data=pdf_file,
                file_name="IntelliAssist_AI_Summary.pdf",
                mime="application/pdf"
            )

        
        
        chunks = create_chunks(extracted_text)

        st.write(f"Document divided into {len(chunks)} chunks.")

        st.subheader("Chat with Your Document")

        question = st.text_input(
            "Ask a question about your PDF:",
            key="document_question"
        )        
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
        if st.session_state.chat_history:
            st.subheader("Previous Conversations")

            for chat in st.session_state.chat_history:
                st.write("**You:**", chat["question"])
                st.write("**AI:**", chat["answer"])
                st.divider()

        if st.button("Search Document"):
            if question.strip():
                st.write("Search started...")

                relevant_chunks = semantic_search(question)

                if relevant_chunks:
                    st.subheader("Generated Answer")

                    answer = generate_ai_answer(
                        question, relevant_chunks
                    )

                    st.write(answer)

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer
                    })

                    source_pages = sorted({
                        chunk["page"] for chunk in relevant_chunks
                    })

                    st.write("**Source Document / Pages:**", ", ".join(
                       str(page) for page in source_pages
                    ))
                    

                    st.subheader("Relevant Information from Your PDF")

                    for i, chunk in enumerate(relevant_chunks, 1):
                        st.write(f"**Result {i}**")
                        st.write(chunk["text"])
                        st.caption(f"Source: Page {chunk['page']}")
                        st.divider()

                else:
                    st.warning("No relevant information found in the PDF.")

            else:
                st.warning("Please enter a question.")

    else:
        st.error(
            "No readable text found. The PDF may contain scanned images."
        )


    