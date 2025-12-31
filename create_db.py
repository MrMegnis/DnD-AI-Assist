import json
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# Настройки
JSON_PATH = "dnd_spells.json"
DB_PATH = "./chroma_db_dnd"  # Папка, куда сохранится база


def create_vector_db():
    # 1. Загружаем "сырые" данные
    if not os.path.exists(JSON_PATH):
        print(f"Файл {JSON_PATH} не найден! Сначала запусти парсер.")
        return

    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        spells_data = json.load(f)

    print(f"Загружено {len(spells_data)} заклинаний из JSON.")

    # 2. Превращаем JSON в Documents
    documents = []
    for spell in spells_data:
        # Формируем текст, который будет читать модель.
        # Важно сделать его читаемым и структурированным.

        # Превращаем список параметров в строку
        params_str = "\n".join(spell.get('params', []))

        content = f"""
        Заклинание: {spell['name']}
        Параметры:
        {params_str}

        Описание:
        {spell['description']}
        """

        # Метаданные нужны, чтобы потом дать ссылку на источник
        meta = {
            "source": spell['url'],
            "name": spell['name']
        }

        doc = Document(page_content=content, metadata=meta)
        documents.append(doc)

    print("--- Генерация эмбеддингов и сохранение в ChromaDB ---")
    # Используем ту же модель, что и в Hello World
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    # Создаем и сохраняем базу
    # persist_directory указывает папку, где будут лежать файлы базы
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    print(f"Готово! База сохранена в {DB_PATH}")


if __name__ == "__main__":
    create_vector_db()