"""Browser QA against the running local lab (requires Playwright Chromium)."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1500,'height':1100},device_scale_factor=1)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8765',wait_until='networkidle',timeout=120000)
    page.wait_for_selector('#ranking tr',timeout=120000)
    page.wait_for_selector('#catalog .readout',timeout=120000)
    assert page.locator('#neuronTitle').inner_text().startswith('L')
    assert page.locator('#catalog').inner_text().find('一部データを取得できません')<0
    page.select_option('#order','activation')
    page.wait_for_timeout(500)
    page.select_option('#order','support')
    page.wait_for_timeout(500)
    # Exercise actual controls and verify a new measured result appears.
    rows=page.locator('#history tr').count()
    page.locator('[data-mode="scale"]').click()
    page.fill('#strength','0.5')
    page.click('#intervene')
    page.wait_for_function('(n)=>document.querySelectorAll("#history tr").length===n+1',arg=rows,timeout=120000)
    assert '復元済み' in page.locator('#history tr').first.inner_text()
    page.locator('[data-mode="steer"]').click()
    page.select_option('#destination','17')
    page.fill('#strength','1')
    page.click('#intervene')
    page.wait_for_function('(n)=>document.querySelectorAll("#history tr").length===n+2',arg=rows,timeout=120000)
    assert 'L17' in page.locator('#history tr').first.inner_text()
    # Editing inputs must block intervention against stale analysis.
    page.fill('#prompt','The capital of France is')
    assert page.locator('#intervene').is_disabled()
    page.fill('#prompt','The capital of Japan is')
    assert page.locator('#intervene').is_enabled()
    page.screenshot(path='results/ui/desktop.png',full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    page.screenshot(path='results/ui/mobile.png',full_page=True)
    overflow=page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
    assert not overflow,'mobile horizontal overflow'
    assert not errors,errors
    browser.close()
Path('results/ui/browser-verification.json').write_text(json.dumps({'page_errors':errors,'mobile_overflow':overflow,'scale_and_steer_controls':'passed'},indent=2))
print('PASS: browser controls, catalog, GPU comparison, mobile layout; no page errors')
