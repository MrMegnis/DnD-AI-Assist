import os
from qdrant_client import QdrantClient

from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer
from qdrant_client.http import models

QDRANT_PATH = os.path.join(os.getcwd(), "DND_db")
COLLECTION_NAME = "dnd_collection"
MODEL_NAME = "intfloat/multilingual-e5-small"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def search(query_text, category_filter=None, limit=5):
    # 1. Подключаемся
    client = QdrantClient(path=QDRANT_PATH)
    dense_model = SentenceTransformer("intfloat/multilingual-e5-small")
    sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

    print(f"\n❓ Вопрос: {query_text}")

    # 2. Превращаем вопрос в вектор
    dense_query_input = f"query: {query_text}"
    dense_vector = dense_model.encode(dense_query_input).tolist()

    # B. Sparse (Ключевые слова): Просто текст
    sparse_result = list(sparse_model.embed([query_text]))[0]

    # Преобразуем результат fastembed в формат Qdrant
    sparse_vector = models.SparseVector(
        indices=sparse_result.indices.tolist(),
        values=sparse_result.values.tolist()
    )


    # 3. Настройка фильтра (если нужен)
    query_filter = None
    if category_filter:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category_filter)
                )
            ]
        )

    # 4. Поиск
    search_result = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            # Подзапрос 1: Ищем по Dense вектору (смысл)
            models.Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                filter=query_filter,  # Фильтр нужно дублировать в каждый prefetch
                limit=limit * 2,  # Берем с запасом для пересортировки
            ),
            # Подзапрос 2: Ищем по Sparse вектору (ключевые слова)
            models.Prefetch(
                query=sparse_vector,
                using=SPARSE_VECTOR_NAME,
                filter=query_filter,
                limit=limit * 2,
            ),
        ],
        # Объединяем через RRF (Reciprocal Rank Fusion)
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
    )

    # 5. Вывод
    for hit in search_result.points:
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
    search("Умение воина на 2 уровне")
    # search("Заклинание руки Хадара", category_filter="spells")
    # search("Какое оружие использует Паладин?")

    # Пример с фильтром (если у тебя есть категория "Заклинания")
    # search("Лечение", category_filter="Заклинания")