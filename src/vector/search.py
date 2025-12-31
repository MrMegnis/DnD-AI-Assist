import os
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QDRANT_PATH = os.path.join(os.getcwd(), "qdrant_db")
COLLECTION_NAME = "dnd_collection"
MODEL_NAME = "intfloat/multilingual-e5-small"


def search(query_text, category_filter=None):
    # 1. Подключаемся
    client = QdrantClient(path=QDRANT_PATH)
    model = SentenceTransformer(MODEL_NAME)

    print(f"\n❓ Вопрос: {query_text}")

    # 2. Превращаем вопрос в вектор
    query_vector = model.encode(query_text).tolist()
    print(query_vector)

    # 3. Настройка фильтра (если нужен)
    query_filter = None
    if category_filter:
        from qdrant_client.http import models
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category_filter)
                )
            ]
        )

    # 4. Поиск
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        with_payload=True,
        limit=10
    ).points

    # 5. Вывод
    print(hits)
    for hit in hits:
        print(hit)
        score = hit.score
        payload = hit.payload
        print("-" * 40)
        print(f"📄 {payload['title']} ({payload['category']})")
        print(f"🔗 {payload['url']}")
        print(f"🎯 Сходство: {score:.4f}")
        print(f"📝 Отрывок:\n{payload['text'][:200]}...")


if __name__ == "__main__":
    # Тесты
    search("Умение воина на 3 уровне")
    # search("Заклинание руки Хадара", category_filter="spells")
    # search("Какое оружие использует Паладин?")

    # Пример с фильтром (если у тебя есть категория "Заклинания")
    # search("Лечение", category_filter="Заклинания")