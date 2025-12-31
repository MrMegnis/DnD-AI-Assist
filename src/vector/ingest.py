import os
import json
import hashlib
import time
from loguru import logger
from tqdm import tqdm
import torch
from src.core.config import settings

# 1. Импорты Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- НАСТРОЙКИ ---
# Qdrant создаст эту папку и будет хранить там базу
QDRANT_PATH = os.path.join(os.getcwd(), "qdrant_db")
COLLECTION_NAME = "dnd_collection"
MODEL_NAME = "intfloat/multilingual-e5-small"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

def compute_hash(text):
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def main():
    # 1. Инициализация Модели (делаем векторы сами)
    logger.info("Loading AI Model...")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)

    # 2. Инициализация Базы
    # Если path указан - работает локально на диске. Если нет - в памяти.
    client = QdrantClient(path=QDRANT_PATH)

    # Проверяем, есть ли коллекция. Если есть - пересоздаем для чистоты (или оставь проверку)
    if client.collection_exists(collection_name=COLLECTION_NAME):
        logger.warning("Deleting old collection...")
        client.delete_collection(collection_name=COLLECTION_NAME)

    # Создаем коллекцию
    # size=384 - это размерность вектора для модели MiniLM-L12.
    # Если возьмешь другую модель, цифру надо менять (у BERT 768).
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    )

    logger.info(f"Connected to Qdrant at {QDRANT_PATH}")

    # 3. Подготовка сплиттера
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    files = [f for f in os.listdir(settings.DATA_DIR) if f.endswith('.json')]
    logger.info(f"Found {len(files)} files.")

    # Буферы
    batch_points = []
    BATCH_SIZE = 200  # Qdrant легко ест большие батчи

    point_id_counter = 0  # Qdrant любит числовые ID или UUID, но мы будем использовать UUID хеши

    for filename in tqdm(files, desc="Processing"):
        filepath = os.path.join(settings.DATA_DIR, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except:
            continue

        title = str(data.get("title", "Unknown"))
        content = data.get("content", "")
        category = str(data.get("category", "General"))
        url = str(data.get("url", f"https://dnd.su/{filename.replace('_', '/')}"))

        if not content.strip(): continue

        # Чанкинг
        full_text = f"{content}"
        chunks = [full_text] if len(full_text) < 1200 else splitter.split_text(full_text)

        for i, chunk in enumerate(chunks):
            # Текст для поиска
            text_to_embed = f"Документ: {category}\nНазвание: {title}\nСодержание: {chunk}"

            # --- ГЕНЕРАЦИЯ ВЕКТОРА ---
            # model.encode возвращает numpy array, превращаем в list
            vector = model.encode(text_to_embed).tolist()

            # --- ГЕНЕРАЦИЯ ID ---
            # Qdrant принимает ID как число или UUID строку. Сделаем хеш.
            payload_hash = compute_hash(text_to_embed + filename + str(i))
            # Превращаем md5 (32 chars) в UUID-формат (8-4-4-4-12) для красоты, или просто используем хеш
            # Qdrant позволяет использовать просто MD5 строку как ID
            point_id = payload_hash

            # Собираем "Точку" (Point)
            point = models.PointStruct(
                id=point_id,
                vector=vector,
                payload={  # Метаданные лежат тут
                    "title": title,
                    "category": category,
                    "url": url,
                    "text": chunk,  # Сохраним сам текст чанка, чтобы потом показать его юзеру
                    "full_context": text_to_embed
                }
            )
            batch_points.append(point)

            # Запись батчами
            if len(batch_points) >= BATCH_SIZE:
                client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=batch_points
                )
                batch_points = []

    # Дописываем хвост
    if batch_points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch_points
        )

    logger.success(f"Ingestion Complete! Check folder: {QDRANT_PATH}")


if __name__ == "__main__":
    main()