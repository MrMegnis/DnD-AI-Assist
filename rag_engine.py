import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


class DndRagBot:
    def __init__(self, db_path="./chroma_db_dnd"):
        load_dotenv()

        # 1. Инициализация (делается 1 раз при запуске приложения)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

        if not os.path.exists(db_path):
            raise ValueError(f"База данных {db_path} не найдена! Сначала создай её.")

        self.vector_db = Chroma(persist_directory=db_path, embedding_function=self.embeddings)
        self.retriever = self.vector_db.as_retriever(search_kwargs={"k": 5})
        self.llm = ChatGroq(model="qwen/qwen3-32b", temperature=0)

        # Хранилище историй для разных сессий
        self.store = {}

        # 2. Сборка цепочки (Chain)
        self.chain = self._build_chain()

    def _get_session_history(self, session_id: str):
        if session_id not in self.store:
            self.store[session_id] = ChatMessageHistory()
        return self.store[session_id]

    def _build_chain(self):
        # Промпт для переформулировки (History Aware)
        contextualize_q_system_prompt = (
            "Учитывая историю чата и последний вопрос пользователя, "
            "сформулируй отдельный вопрос, который понятен без контекста. "
            "Не отвечай на него, просто переформулируй."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        history_aware_retriever = create_history_aware_retriever(
            self.llm, self.retriever, contextualize_q_prompt
        )

        # Промпт для ответа (QA)
        qa_system_prompt = (
            "Ты — Мастер Подземелий. Отвечай на вопросы игрока, используя ТОЛЬКО контекст ниже. "
            "Если ответа нет, скажи 'Не знаю'. Ссылайся на правила. "
            "Ответ должен быть красиво отформатирован (Markdown)."
            "\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        return RunnableWithMessageHistory(
            rag_chain,
            self._get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

    def ask(self, question: str, session_id: str = "default"):
        """Метод, который вызывает UI"""
        response = self.chain.invoke(
            {"input": question},
            config={"configurable": {"session_id": session_id}}
        )
        return response