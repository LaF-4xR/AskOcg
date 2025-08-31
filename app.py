import streamlit as st
from PyPDF2 import PdfReader
from langchain.chains.question_answering import load_qa_chain
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import os
import asyncio
from dotenv import load_dotenv

# --- Load .env ---
load_dotenv()

# --- Fix for event loop error in Streamlit ---
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# Page config
st.set_page_config(page_title="AskOcg", page_icon="✨", layout="wide")

# Custom background (dark theme with purple accent)
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-color: #121212;
    color: #E0E0E0;
}
[data-testid="stSidebar"] {
    background-color: #1E1E1E;
    color: #FFFFFF;
}
.stChatMessage[data-testid="stChatMessage-user"] {
    background-color: #00E5FF20;
    border-left: 4px solid #00E5FF;
    border-radius: 10px;
    padding: 8px;
    color: #FFFFFF;
}
.stChatMessage[data-testid="stChatMessage-assistant"] {
    background-color: #9C27B020;
    border-left: 4px solid #9C27B0;
    border-radius: 10px;
    padding: 8px;
    color: #E0E0E0;
}
h1, h2, h3, h4 {
    color: #BB86FC;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# Title & subtitle
st.title("✨ AskOcg")
st.subheader("Upload, Ask and Learn")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    file = st.file_uploader("Upload your PDF", type="pdf")
    temp = st.slider("Creativity (temperature)", 0.0, 1.0, 0.5)
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []

# Extract text
chunks = []
vector_store = None
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page_num, page in enumerate(pdf_reader.pages):
        extracted = page.extract_text()
        if extracted:
            # Store page number along with text
            text += f"\n[Page {page_num+1}] {extracted}"

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)

    st.success(f"📄 Loaded {len(chunks)} text chunks from {file.name}")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(chunks, embeddings)
else:
    st.info("⬆️ Upload a PDF for queries.")

# Chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Define LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=temp,
)

# Display previous messages
for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

# Chat input
user_query = st.chat_input("Ask me something...")
if user_query:
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    with st.spinner("Thinking... 🤔"):
        response_source = "✨ AI"
        output = ""

        if file and vector_store:
            # Search relevant PDF chunks
            matching_chunks = vector_store.similarity_search(user_query, k=2)

            if matching_chunks:
                joined_text = " ".join([mc.page_content for mc in matching_chunks])
                if any(word in joined_text.lower() for word in user_query.lower().split()):
                    chain = load_qa_chain(llm, chain_type="stuff")
                    output = chain.run(question=user_query, input_documents=matching_chunks)

                    # Extract page numbers if present
                    pages = [chunk.page_content.split("]")[0] for chunk in matching_chunks if "]" in chunk.page_content]
                    pages = ", ".join(set(pages))
                    response_source = f"📄 PDF ({pages})"
                else:
                    output = llm.predict(user_query)
            else:
                output = llm.predict(user_query)
        else:
            output = llm.predict(user_query)

    # Store & display assistant message
    final_output = f"{output}\n\n*Source: {response_source}*"
    st.session_state.chat_history.append({"role": "assistant", "content": final_output})
    st.chat_message("assistant").write(final_output)

# Debugging
if chunks:
    with st.expander("🔍 See extracted text chunks"):
        st.write(chunks)
