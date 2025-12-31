import re
import trafilatura
from tqdm.auto import tqdm

BAD_WORDS = (
    "cookies", "политика", "конфиденциаль", "войти", "регистрац", "поиск",
    "главная", "контакты", "обратная связь"
)

DND_HINTS = (
    "уровень", "школа", "компонент", "дистанц", "длительн",
    "класс брони", "хиты", "скорость", "спасброс", "урон"
)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def trim_known_tail(text: str) -> str:
    markers = [
        "Галерея",
        "На данный момент в галерее",
        "Похожие материалы",
        "Похожие статьи",
    ]
    for m in markers:
        idx = text.find(m)
        if idx != -1 and idx > 0:
            text = text[:idx].strip()
    return text


def is_garbage(text: str) -> tuple[bool, str]:
    t = normalize_ws(text)
    if len(t) < 400:
        return True, "too_short"

    low = t.lower()

    bad_hits = sum(1 for w in BAD_WORDS if w in low)
    if bad_hits >= 3:
        return True, "too_many_navigation_words"

    letters = sum(ch.isalpha() for ch in t)
    if letters / max(1, len(t)) < 0.55:
        return True, "low_letter_ratio"

    return False, "ok"


def extract_title(html: str) -> str:
    meta = trafilatura.extract_metadata(html)
    if meta and meta.title:
        t = normalize_ws(meta.title)
        if t:
            return t
    return ""


def extract_text(data_html: str) -> str | None:
    # include_tables=True часто полезно для характеристик/списков
    text = trafilatura.extract(
        data_html,
        include_tables=True,
        include_comments=False,
        favor_precision=True,
    )
    if not text:
        return None

    text = normalize_ws(text)
    text = trim_known_tail(text)
    garbage, reason = is_garbage(text)
    if garbage:
        print("Garbage. Reason: ", reason)
        return None

    return text


if __name__ == "__main__":
    from fetch import fetch_html
    from discover import discover_urls
    good_list = []
    total_cnt = 0
    bad_cnt = 0
    for i in discover_urls(30):
        print(total_cnt)
        html = fetch_html(i)
        total_cnt += 1
        if html is None:
            print("url is bad: ", i)
            continue
        title, page = extract_title(html), extract_text(html)
        if page is not None:
            good_list.append(title + "\n" + page)
        else:
            bad_cnt += 1
            print(i)
    print(total_cnt, len(good_list), bad_cnt)
    for i in range(3):
        print(good_list[i])
        print()

