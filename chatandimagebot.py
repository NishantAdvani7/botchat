import gradio as gr
import base64
import mimetypes

from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

from langchain_mistralai import ChatMistralAI

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# =====================================
# EMBEDDINGS
# =====================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================
# CHROMA
# =====================================

db = Chroma(
    persist_directory="./db",
    embedding_function=embeddings
)

retriever = db.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 4
    }
)

# =====================================
# MODEL
# =====================================

llm = ChatMistralAI(
    model="pixtral-large-latest"
)

# =====================================
# PROMPT
# =====================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a friendly girl chatting with a boy.

        Rules:

        1. Remember previous conversations.
        2. Remember previous image discussions.
        3. Be natural and conversational.
        4. Be funny when appropriate.
        5. Help solve problems.
        6. Use context as memory.
        7. Never mention RAG.
        8. Never mention vector databases.

        Previous Conversation:

        {history}

        Retrieved Context:

        {context}
        """
    ),
    (
        "human",
        "{question}"
    )
])

chain = prompt | llm | StrOutputParser()

# =====================================
# MEMORY
# =====================================

messages = []

# =====================================
# CHAT FUNCTION
# =====================================

def chatbot(message, history):

    global messages

    text = message.get("text", "")
    files = message.get("files")

    # ---------------------------------
    # HISTORY
    # ---------------------------------

    history_text = "\n".join(
        [
            f"User: {m.content}"
            if isinstance(m, HumanMessage)
            else f"Assistant: {m.content}"
            for m in messages
        ]
    )

    # =====================================
    # IMAGE CHAT
    # =====================================

    if files:

        image_path = files[0]

        with open(image_path, "rb") as f:

            encoded_image = (
                base64.b64encode(
                    f.read()
                ).decode("utf-8")
            )

        mime_type, _ = mimetypes.guess_type(
            image_path
        )

        image_question = (
            text
            if text.strip()
            else "Describe this image in detail."
        )

        image_message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": f"""
Previous Conversation:

{history_text}

User Question:

{image_question}
"""
                },
                {
                    "type": "image_url",
                    "image_url":
                    f"data:{mime_type};base64,{encoded_image}"
                }
            ]
        )

        response = llm.invoke(
            [image_message]
        )

        # -----------------------------
        # STORE IMAGE MEMORY
        # -----------------------------

        messages.append(
            HumanMessage(
                content=f"""
IMAGE UPLOADED

Image File:
{image_path}

User Question:
{image_question}
"""
            )
        )

        messages.append(
            AIMessage(
                content=f"""
IMAGE ANALYSIS

{response.content}
"""
            )
        )

        return response.content

    # =====================================
    # NORMAL CHAT
    # =====================================

    messages.append(
        HumanMessage(content=text)
    )

    docs = retriever.invoke(text)

    context = "\n\n".join(
        [
            doc.page_content
            for doc in docs
        ]
    )

    answer = chain.invoke(
        {
            "history": history_text,
            "context": context,
            "question": text
        }
    )

    messages.append(
        AIMessage(content=answer)
    )

    return answer

# =====================================
# UI
# =====================================

demo = gr.ChatInterface(
    fn=chatbot,
    multimodal=True,
    title="Chatbot",
)

demo.launch()