"""Проверка интерфейса в настоящем браузере: сценарии, снимки экрана, время отклика."""

import json
import time
import traceback
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = Path(__file__).resolve().parent / "shots"
OUT.mkdir(exist_ok=True)
REPORT = {"steps": [], "timings_ms": {}, "console_errors": [], "checks": {}}
EX = {"Тектонический режим": "COMPRESSION", "Тип углеводорода": "OIL", "Статус разработки пласта": "DEVELOPING",
      "Тип структуры": "PASSIVE MARGIN", "Период": "NEOGENE"}
NUM = {"Глубина залегания": "3900", "Общая мощность, футы": "820", "Эффективная мощность, футы": "125",
       "Пористость": "27", "Проницаемость": "2000"}


def step(name, fn):
    t = time.perf_counter()
    try:
        fn()
        REPORT["steps"].append({"step": name, "ok": True, "ms": round(1000 * (time.perf_counter() - t))})
    except Exception as exc:  # noqa: BLE001
        REPORT["steps"].append({"step": name, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                                "trace": traceback.format_exc()[-1500:]})


def timed(name, action, wait):
    t = time.perf_counter()
    action()
    wait()
    REPORT["timings_ms"][name] = round(1000 * (time.perf_counter() - t))


def visible(page, text, timeout=30000):
    return lambda: page.get_by_text(text).first.wait_for(state="visible", timeout=timeout)


def sidebar(page):
    return page.locator('[data-testid="stSidebar"]')


def open_select(page, label_part):
    """Открывает поле выбора с подписью label_part (разметка поля различается между версиями Streamlit)."""
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label_part).first
    REPORT["checks"].setdefault("разметка поля выбора", box.inner_html()[:600])
    for sel in ['[role="combobox"]', "input", '[data-baseweb="select"]']:
        loc = box.locator(sel)
        if loc.count():
            loc.first.click()
            return
    box.click(position={"x": 40, "y": box.bounding_box()["height"] - 18})


def choose(page, label_part, text):
    """Набирает начало значения и выбирает подсказку мышью."""
    open_select(page, label_part)
    page.keyboard.type(text[:4])
    page.get_by_role("option", name=text, exact=True).click()
    page.wait_for_timeout(200)


def alert_text(page):
    page.locator('[data-testid="stAlert"]').first.wait_for(state="visible", timeout=30000)
    return page.locator('[data-testid="stAlert"]').first.inner_text()


def desktop(p):
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    page.on("console", lambda m: m.type == "error" and REPORT["console_errors"].append(m.text[:300]))
    page.on("pageerror", lambda e: REPORT["console_errors"].append(f"pageerror: {e}"[:300]))

    step("первая загрузка", lambda: timed("первая загрузка главной", lambda: page.goto(URL),
                                           visible(page, "Кластеризация объектов МСБ по геолого-промысловым параметрам")))
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "pc_home.png", full_page=True)
    step("повторная загрузка", lambda: timed("повторная загрузка главной", lambda: page.reload(),
                                              visible(page, "Кластеризация объектов МСБ по геолого-промысловым параметрам")))

    step("переход к вводу", lambda: timed("переход к вводу", lambda: page.get_by_role("button", name="Перейти к вводу месторождений").click(),
                                         visible(page, "1. Факторы ранжирования")))
    step("пример", lambda: timed("добавление примера", lambda: page.get_by_role("button", name="Добавить пример").click(),
                                visible(page, "Добавлен пример")))

    def manual():
        page.get_by_label("Название месторождения").fill("Проверочное месторождение")
        open_select(page, "Тектонический режим")
        page.keyboard.type("COMPR")
        page.wait_for_timeout(600)
        page.screenshot(path=OUT / "pc_suggestions.png")
        REPORT["checks"]["подсказки при вводе COMPR"] = page.locator('[role="option"]').all_inner_texts()[:8]
        page.get_by_role("option", name="COMPRESSION", exact=True).click()
        for col, value in list(EX.items())[1:]:
            choose(page, col, value)
        open_select(page, "Литологический тип")
        page.keyboard.type("TEST ROCK")  # значения нет в данных: строка «Add»
        page.wait_for_timeout(400)
        page.keyboard.press("Enter")
        for label, value in NUM.items():
            page.locator('[data-testid="stNumberInput"]').filter(has_text=label).first.locator("input").fill(value)
        page.locator('[data-testid="stForm"]').screenshot(path=OUT / "pc_form_filled.png")
        page.get_by_role("button", name="Добавить месторождение").click()
        page.wait_for_timeout(800)
        REPORT["checks"]["первое нажатие: сообщение"] = alert_text(page)
        page.screenshot(path=OUT / "pc_confirm_new_value.png", full_page=True)
        timed("добавление месторождения", lambda: page.get_by_role("button", name="Добавить месторождение").click(),
              visible(page, "Добавлено месторождение"))
        REPORT["checks"]["второе нажатие: сообщение"] = alert_text(page)
        REPORT["checks"]["форма очищена (глубина)"] = page.locator('[data-testid="stNumberInput"]').filter(
            has_text="Глубина залегания").first.locator("input").input_value()
        page.screenshot(path=OUT / "pc_after_add.png", full_page=True)
    step("ручной ввод", manual)

    step("обновить результаты", lambda: timed("обновить результаты (6 объектов)",
                                             lambda: sidebar(page).get_by_role("button", name="Обновить результаты").click(),
                                             lambda: page.locator('[data-testid="stMetric"]').first.wait_for(
                                                 state="visible", timeout=30000)))
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "pc_results.png", full_page=True)

    def chart_checks():
        chart = page.locator(".js-plotly-plot").first
        chart.hover()
        page.wait_for_timeout(500)
        REPORT["checks"]["кнопки панели графика"] = page.locator(".modebar-btn").evaluate_all(
            "els => els.map(e => e.getAttribute('data-title'))")
        REPORT["checks"]["подписи баллов на графике"] = page.locator(".js-plotly-plot .textpoint text").all_text_contents()
        chart.screenshot(path=OUT / "pc_chart.png")
    step("график", chart_checks)

    step("вид для телефона", lambda: timed("переключение вида", lambda: page.get_by_text("Телефон", exact=True).click(),
                                          lambda: page.locator(".rc").first.wait_for(state="visible", timeout=30000)))
    page.screenshot(path=OUT / "pc_results_phone_view.png", full_page=True)

    def stale():
        sidebar(page).get_by_text("Ввод месторождений", exact=True).click()
        visible(page, "1. Факторы ранжирования")()
        page.get_by_role("button", name="Добавить пример").click()
        visible(page, "Добавлен пример")()
        sidebar(page).get_by_text("Результаты", exact=True).click()
        visible(page, "После расчёта изменились")()
        page.screenshot(path=OUT / "pc_stale.png")
        timed("обновить результаты (11 объектов)",
              lambda: page.get_by_role("button", name="Обновить результаты").last.click(),
              lambda: page.get_by_text("После расчёта изменились").wait_for(state="hidden", timeout=30000))
    step("устаревшие результаты", stale)

    def logo():
        frame = page.frame_locator('[data-testid="stSidebar"] iframe').first
        timed("логотип: возврат на главную", lambda: frame.locator("#home").click(), visible(page, "Цель."))
        page.screenshot(path=OUT / "pc_after_logo.png")
    step("кнопка-логотип", logo)
    browser.close()


def phone(p):
    browser = p.chromium.launch()
    device = p.devices["iPhone 13"]
    page = browser.new_page(**device)
    page.on("pageerror", lambda e: REPORT["console_errors"].append(f"phone pageerror: {e}"[:300]))
    step("телефон: главная", lambda: timed("телефон: первая загрузка", lambda: page.goto(URL),
                                           visible(page, "Кластеризация объектов МСБ по геолого-промысловым параметрам")))
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "phone_home_first_screen.png")
    page.screenshot(path=OUT / "phone_home_full.png", full_page=True)

    def flow():
        page.get_by_role("button", name="Перейти к вводу месторождений").click()
        visible(page, "1. Факторы ранжирования")()
        page.get_by_role("button", name="Добавить пример").click()
        visible(page, "Добавлен пример")()
        page.screenshot(path=OUT / "phone_input.png", full_page=True)
        page.get_by_role("button", name="Обновить результаты").last.click()
        page.locator('[data-testid="stMetric"]').first.wait_for(state="visible", timeout=30000)
        page.locator(".rc").first.wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(1000)
        page.locator(".rc").first.scroll_into_view_if_needed()
        page.wait_for_timeout(500)
        page.screenshot(path=OUT / "phone_results.png")
        REPORT["checks"]["телефон: ширина страницы"] = page.evaluate("document.documentElement.scrollWidth")
        REPORT["checks"]["телефон: карточек"] = page.locator(".rc").count()
    step("телефон: сценарий", flow)
    browser.close()


with sync_playwright() as p:
    desktop(p)
    phone(p)
(OUT / "report.json").write_text(json.dumps(REPORT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(REPORT, ensure_ascii=False, indent=1)[:6000])
