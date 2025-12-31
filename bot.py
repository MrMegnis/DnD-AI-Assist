import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()
DB_PATH = "./chroma_db_dnd"

# --- Хранилище сессий (чтобы помнить разговор) ---
store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


def run_bot():
    # 1. Те же настройки, что и раньше
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    # Увеличим k до 5, чтобы было из чего выбирать
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})

    llm = ChatGroq(model="qwen/qwen3-32b", temperature=0)

    # --- НОВАЯ ЧАСТЬ 1: Промпт для переформулировки вопроса ---
    # Этот промпт просит LLM переписать вопрос пользователя так, чтобы он был понятен БЕЗ истории
    contextualize_q_system_prompt = (
        "Учитывая историю чата и последний вопрос пользователя "
        "(который может ссылаться на контекст истории), "
        "сформулируй отдельный вопрос, который можно понять без истории чата. "
        "НЕ отвечай на вопрос, просто переформулируй его, если нужно, или верни как есть."
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),  # Сюда подставится история
            ("human", "{input}"),
        ]
    )

    # Создаем "Умный ретривер", который умеет читать историю
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # --- НОВАЯ ЧАСТЬ 2: Обычный промпт для ответа ---
    qa_system_prompt = (
        "Ты помощник мастера D&D. Используй полученный контекст для ответа. "
        "Если не знаешь — скажи. Используй максимум три предложения."
        "\n\n"
        "{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    # Собираем финальную цепочку
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    # Добавляем управление историей
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    print("--- Бот с памятью готов! ---")

    # Имитируем сессию одного пользователя
    session_id = "user_1"

    while True:
        query = input("\nВопрос: ")
        if query.lower() in ["exit", "выход"]:
            break

        print("\n[DEBUG] Что находит Retriever:")
        debug_docs = vector_db.similarity_search(query, k=3)
        for doc in debug_docs:
            print(f"- {doc.metadata.get('name')} (Score/Distance тут скрыт)")
        print("-" * 30)

        # Запускаем (теперь нужно передавать config с session_id)
        response = conversational_rag_chain.invoke(
            {"input": query},
            config={"configurable": {"session_id": session_id}},
        )

        print(f"\n🧙 Ответ DM: {response['answer']}")

        # Для отладки: можно посмотреть, какие документы он нашел
        # print(f"Найдено документов: {len(response['context'])}")


if __name__ == "__main__":
    run_bot()