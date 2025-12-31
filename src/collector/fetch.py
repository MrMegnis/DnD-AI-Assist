import requests
from time import sleep


def fetch_html(url: str, retry_amount=3, need_to_save=False, save_folder=None, save_file_name=None, pause=3, encoding="UTF-8", timeout=30) -> str | None:
    headers = {
        "User-Agent": 'Mozilla/5.0',
    }
    status_code = -1
    retry = 0
    for attempt in range(retry_amount):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            status_code = response.status_code
            if status_code == 200:
                html = response.text
                if need_to_save:
                    save_path = ""
                    if save_file_name is None:
                        save_path = url.replace("https://", "").replace("http://", "").replace("/", "_").replace(".", "_") + ".html"
                    else:
                        save_path = save_file_name
                    if save_folder is not None:
                        save_path = save_folder + "/" + save_path
                    with open(save_path, "w", encoding=encoding) as file:
                        file.write(html)
                return html
        except requests.RequestException:
            pass
        if pause > 0:
            sleep(pause)
    return None


if __name__ == "__main__":
    print(fetch_html("https://dnd.su/spells/2-antipathysympathy/", need_to_save=True))
