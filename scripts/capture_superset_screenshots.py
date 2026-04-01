"""
Скрипт захвата скриншотов дашборда Apache Superset.

Запуск (Superset должен быть доступен по SUPERSET_URL):
  pip install playwright
  python -m playwright install chromium
  set SUPERSET_URL=http://localhost:8088
  set DASHBOARD_ID=26
  set SUPERSET_USER=admin
  set SUPERSET_PASSWORD=admin
  python scripts/capture_superset_screenshots.py

Файлы сохраняются в docs/graphics/fig_dashboard_*.png
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "graphics"
URL = os.environ.get("SUPERSET_URL", "http://localhost:8088").rstrip("/")
DASHBOARD_ID = os.environ.get("DASHBOARD_ID", "26")
USER = os.environ.get("SUPERSET_USER", "admin")
PASSWORD = os.environ.get("SUPERSET_PASSWORD", "admin")


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Установите: pip install playwright", file=sys.stderr)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="ru-RU")
        page = context.new_page()
        page.set_default_timeout(60_000)

        page.goto(f"{URL}/login/", wait_until="networkidle")

        user_sel = 'input[name="username"], #username, input[autocomplete="username"]'
        page.wait_for_selector(user_sel, state="visible", timeout=90_000)
        page.locator(user_sel).first.fill(USER)
        page.locator('input[name="password"], #password, input[type="password"]').first.fill(PASSWORD)

        btn = page.get_by_role("button", name=re.compile(r"sign\s*in", re.I))
        if btn.count():
            btn.first.click()
        else:
            page.locator('button[type="submit"], input[type="submit"]').first.click()

        page.wait_for_function(
            "() => !window.location.pathname.toLowerCase().includes('/login')",
            timeout=90_000,
        )
        page.wait_for_timeout(1500)

        page.goto(f"{URL}/superset/dashboard/{DASHBOARD_ID}/",
                  wait_until="networkidle", timeout=90_000)

        if "/login" in page.url.lower():
            err_png = OUT / "fig_debug_still_on_login.png"
            page.screenshot(path=str(err_png), full_page=True)
            print("Ошибка: открылась страница входа. Проверьте DASHBOARD_ID и логин/пароль.",
                  err_png, file=sys.stderr)
            browser.close()
            return 2

        page.wait_for_timeout(5000)
        page.screenshot(path=str(OUT / "fig_dashboard_overview.png"), full_page=True)

        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "fig_dashboard_filters.png"), full_page=False)

        page.evaluate("window.scrollTo(0, Math.floor(document.body.scrollHeight * 0.25))")
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "fig_dashboard_metrics.png"), full_page=False)

        page.evaluate("window.scrollTo(0, Math.floor(document.body.scrollHeight * 0.55))")
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "fig_dashboard_pingpong.png"), full_page=False)

        browser.close()

    print("OK:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
