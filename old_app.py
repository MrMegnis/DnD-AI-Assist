import streamlit as st
from rag_engine import DndRagBot

# 1. Настройка страницы
st.set_page_config(page_title="D&D AI Master", page_icon="🐉")
st.title("🐉 D&D AI Helper")


# 2. Инициализация бота (с кэшированием, чтобы не перезагружать модель при каждом клике)
@st.cache_resource
def get_bot():
    return DndRagBot()


try:
    bot = get_bot()
except Exception as e:
    st.error(f"Ошибка запуска бота: {e}")
    st.stop()

# 3. Инициализация истории чата в интерфейсе
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Вывод предыдущих сообщений
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. Обработка ввода пользователя
if prompt := st.chat_input("Спроси про заклинание..."):
    # Показываем сообщение пользователя сразу
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Получаем ответ от бота
    with st.chat_message("assistant"):
        with st.spinner("Листаю древние свитки..."):
            # Вызываем наш класс
            response = bot.ask(prompt, session_id="streamlit_user")
            answer_text = response["answer"]
            sources = response["context"]

            # Выводим ответ
            st.markdown(answer_text)

            # Красиво показываем источники
            with st.expander("📜 Источники знаний"):
                for doc in sources:
                    st.markdown(f"**{doc.metadata.get('name')}**: {doc.page_content[:100]}...")
                    st.caption(f"URL: {doc.metadata.get('source')}")

    # Сохраняем ответ в историю
    st.session_state.messages.append({"role": "assistant", "content": answer_text})