import requests
from bs4 import BeautifulSoup
from tqdm.auto import tqdm
import json

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}


def parse_spell(url):
    response = requests.get(url, headers=headers)  # Headers добавь сам, как в прошлом коде
    if response.status_code != 200:
        return None

    if response.url != url and "spells" not in response.url:
        return None

    soup = BeautifulSoup(response.text, 'html.parser')

    if soup.find("div", class_="private-card"):
        return None

    # 1. Ищем и чистим заголовок
    # print(soup.find('title'))
    card = soup.find('div', class_='card-wrapper')  # Ограничим поиск карточкой
    title_element = card.find('h2', class_='card-title')

    # ЛАЙФХАК: Удаляем лишние спаны с источниками, если они есть
    for tag in title_element.find_all(['span', 'a'], class_=['source-plaque', 'source-text']):
        tag.decompose()
    clean_title = title_element.get_text(strip=True)

    # 2. Вытаскиваем параметры (Уровень, школа и т.д.)
    # На dnd.su параметры лежат в ul class="params"
    params_list = []
    params_ul = soup.find('ul', class_='params')
    if params_ul:
        tags = params_ul.find_all('li')
        for li in tags[:len(tags)-1]:
            params_list.append(li.text.strip())

    # 3. Вытаскиваем чистое описание (без параметров)
    # Оно обычно лежит в div с itemprop="description"
    desc_div = soup.find('div', itemprop='description')
    clean_desc = desc_div.text.strip() if desc_div else "Описание не найдено"

    # Собираем все вместе
    result = {
        "name": clean_title,
        "params": params_list,
        "description": clean_desc,
        "url": url
    }

    return result


def get_all_spell_urls():
    print("--- 1. Заходим на главную карту сайта ---")
    base_sitemap = "https://dnd.su/sitemap.xml"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    response = requests.get(base_sitemap, headers=headers)
    if response.status_code != 200:
        print("Ошибка доступа к sitemap")
        return []

    # Используем 'xml' парсер, так как это не HTML
    soup = BeautifulSoup(response.content, 'xml')

    # Sitemap dnd.su состоит из ссылок на другие sitemap-ы (loc)
    sub_sitemaps = [loc.text for loc in soup.find_all('loc')]

    spell_urls = [u for u in sub_sitemaps if '/spells/' in u and u.count('/') > 4]

    print(f"Найдено {len(sub_sitemaps)} разделов карты сайта. Ищем заклинания...")

    spell_urls = [u for u in sub_sitemaps if '/spells/' in u and u.count('/') > 4]

    print(f" -> Найдено {len(spell_urls)} заклинаний!")

    return list(set(spell_urls))


def get_spells(limit=-1):
    urls = get_all_spell_urls()
    all_spells_data = list()
    print("Парсим заклинания")
    for url in tqdm(urls):
        print(url)
        res = parse_spell(url)
        if res is not None:
            all_spells_data.append(res)
        if 0 < limit <= len(all_spells_data):
            break

    with open('dnd_spells.json', 'w', encoding='utf-8') as f:
        json.dump(all_spells_data, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    get_spells(10)
