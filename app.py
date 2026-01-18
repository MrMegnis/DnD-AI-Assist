import streamlit as st
import os
from dotenv import load_dotenv

# Импорты наших модулей
from src.core.config import settings
from src.vector.embedders import DenseMultilingualE5SmallSparseBm25Embeder
from src.vector.qdrant.qdrant_engine import QdrantEngine
from src.llm.providers import GroqLLM
from src.rag.rag_service import DndRagService

# 1. Загрузка переменных окружения
load_dotenv()

# 2. Настройка страницы (должна быть первой командой Streamlit)
st.set_page_config(
    page_title="D&D RAG Master",
    page_icon="🐉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 3. CSS для красоты (необязательно, но приятно)
st.markdown("""
<style>
    .stChatMessage {
        border-radius: 10px;
        padding: 10px;
    }
    .stChatInput {
        padding-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)


# 4. Инициализация сервисов (Кэшируем, чтобы не грузить модели каждый раз)
@st.cache_resource(show_spinner="Загрузка нейросетей и подключение к базе знаний...")
def get_rag_service():
    """
    Создает и собирает все компоненты системы в единый сервис.
    Выполняется 1 раз при старте сервера.
    """
    try:
        # A. Эмбеддер (Dense + Sparse)
        print("🛠 Инициализация Embedder...")
        embedder = DenseMultilingualE5SmallSparseBm25Embeder()

        # B. Реранкер (Cross-Encoder)
        # Если нет GPU, можно взять модель полегче или закомментировать reranker=None
        print("⚖️ Инициализация Reranker...")
        # reranker = Reranker(model_name="BAAI/bge-reranker-v2-m3")

        # C. Векторный движок (Qdrant)
        # force_recreate=False — критично, чтобы не удалить данные!
        print("🗄 Подключение к Qdrant...")
        engine = QdrantEngine(
            collection_name=settings.COLLECTION_NAME,
            db_path=settings.QDRANT_PATH,
            embedder=embedder,
            mode="hybrid",
            dense_vec_name="dense",
            sparse_vec_name="sparse"
        )
        print("loading env from streamlit file")
        try:
            if st.secrets["GROQ_API_KEY"]:
                st.write(
                    "Has environment variables been set:",
                    os.environ["GROQ_API_KEY"] == st.secrets["GROQ_API_KEY"],
                )
        except Exception as e:
            print("Cannot load streamlit env")

        groq_api_key = os.getenv("GROQ_API_KEY")

        # D. LLM Провайдеры (Groq)
        # 1. Основная умная модель для ответов
        smart_llm = GroqLLM(model_name="qwen/qwen3-32b", temperature=0.3, api_key=groq_api_key)

        # 2. Быстрая модель для переписывания вопросов (Rewriting)
        # Llama-3-8b очень быстрая и дешевая (или вообще бесплатная в лимитах Groq)
        fast_llm = GroqLLM(model_name="openai/gpt-oss-20b", temperature=0.1, api_key=groq_api_key)

        # E. Сборка сервиса
        service = DndRagService(
            engine=engine,
            main_llm=smart_llm,
            rewriter_llm=fast_llm,
            # reranker=reranker
        )

        print("✅ Система полностью готова к работе!")
        return service

    except Exception as e:
        st.error(f"Критическая ошибка при запуске системы: {e}")
        # Выбрасываем исключение, чтобы Streamlit остановил выполнение
        raise e


# Загружаем сервис
try:
    rag_service = get_rag_service()
except Exception:
    st.stop()

# 5. Боковая панель (Sidebar)
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/8/8e/Dungeons_%26_Dragons_5th_Edition_Logo.svg", width=200)
    st.header("Настройки")

    # Кнопка очистки истории
    if st.button("🗑 Очистить диалог", type="primary"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("**Статус системы:**")
    st.success("🟢 AI Engine Online")
    st.success(f"📚 База: {settings.COLLECTION_NAME}")

# 6. Основная логика чата
st.title("🧙‍♂️ D&D Knowledge Keeper")
st.caption("Задай вопрос Мастеру по правилам D&D 5e")

# Инициализация истории в сессии
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant",
         "content": "Приветствую, искатель приключений! Спрашивай о заклинаниях, монстрах или правилах."}
    ]

# Рендер предыдущих сообщений
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📚 Источники ({len(msg['sources'])})", expanded=False):
                for s in msg["sources"]:
                    st.markdown(f"[{s.get('title', 'Источник')}]({s.get('url', 'https://dnd.su/')})")
                    # st.markdown("---")

# 7. Обработка ввода пользователя
if prompt := st.chat_input("Например: Как работает скрытая атака плута?"):

    # Добавляем вопрос пользователя в историю
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Генерируем ответ
    with st.chat_message("assistant"):
        reasoning_expander = st.status("🤔 Думаю...", expanded=False)
        reasoning_placeholder = reasoning_expander.empty()

        message_placeholder = st.empty()
        full_response = ""
        reasoning_content = ""
        is_thinking = False

        # Подготовка истории для передачи в LLM (исключаем системное приветствие, если нужно)
        # Формат: [{"role": "user", "content": "..."}, ...]
        history_context = [
                              {"role": m["role"], "content": m["content"]}
                              for m in st.session_state.messages
                              if m["role"] in ["user", "assistant"]
                          ][:-1]  # Берем все, кроме только что добавленного вопроса (он передается отдельно)
        sources = []

        try:
            # Вызов генератора из сервиса
            # Сервис сам сделает rewrite запроса, поиск в базе и генерацию
            stream_generator = rag_service.generate_answer_with_source(
                query=prompt,
                chat_history=history_context
            )

            for chunk in stream_generator:
                if isinstance(chunk, dict):
                    if chunk.get("type") == "sources":
                        sources = chunk.get("sources", [])
                    continue

                if "<think>" in chunk:
                    is_thinking = True
                    chunk = chunk.replace("<think>", "")  # Убираем тег из вывода
                    reasoning_expander.update(label="🧠 Процесс размышления", state="running")

                if "</think>" in chunk:
                    is_thinking = False
                    chunk = chunk.replace("</think>", "")
                    reasoning_expander.update(label="✅ Размышление завершено", state="complete", expanded=False)

                if is_thinking:
                    reasoning_content += chunk
                    reasoning_placeholder.markdown(reasoning_content)
                else:
                    # Если пришел пустой чанк (остаток от тега), пропускаем
                    if chunk:
                        full_response += chunk
                        message_placeholder.markdown(full_response + "▌")

            # Финальный текст без курсора
            message_placeholder.markdown(full_response)

            if sources:
                with st.expander(f"📚 Источники ({len(sources)})", expanded=False):
                    for s in sources:
                        st.markdown(f"[{s.get('title', 'Источник')}]({s.get('url', 'https://dnd.su/')})")
                        # st.markdown("---")

        except Exception as e:
            st.error(f"Произошла ошибка при генерации: {e}")
            full_response = "Извини, магические потоки нарушены. Попробуй позже."

    # Сохраняем ответ бота в историю
    st.session_state.messages.append({"role": "assistant", "content": full_response, "sources": sources})
