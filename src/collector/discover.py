import xml.etree.ElementTree as ET
import requests

URL = "https://dnd.su/sitemap.xml"

BAD_SUBSTRINGS = ("search", "/login", "/logout", "/profile/", "/tmp/", "/test/")


def get_xml_sitemap(url, timeout=30):
    return requests.get(url, timeout=timeout)


def is_allowed(url: str) -> bool:
    u = url.lower()
    return u.startswith("https://dnd.su/") and not any(b in u for b in BAD_SUBSTRINGS)


def discover_urls(limit: int = 50, timeout=30) -> list[str]:
    xml = get_xml_sitemap(URL, timeout).text
    # xml.raise_for_status()
    root = ET.fromstring(xml)
    urls_list = list()
    for url_block in root.iter():
        if url_block.tag.endswith("loc") and url_block.text:
            url = url_block.text.strip()
            if is_allowed(url):
                urls_list.append(url_block.text)
        if 0 < limit <= len(urls_list):
            break

    seen = set()
    uniq = []
    for u in urls_list:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq
    # return urls_list


if __name__ == "__main__":
    print(discover_urls(-1))
