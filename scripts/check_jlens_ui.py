"""Browser QA: actual J-lens directions and 36-layer residual inspection."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
errors=[]
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=b.new_page(viewport={'width':1440,'height':900})
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8765',wait_until='networkidle',timeout=240000)
    if page.evaluate('S.analysis===null'):
        page.locator('#analyzeForm button[type="submit"]').click()
    page.wait_for_selector('#ranking tr',timeout=240000)
    page.wait_for_selector('#jlensNeuronContent tbody tr',timeout=240000)
    assert page.locator('#catalog').count()==1
    assert page.locator('.jlens-poles').count()==1
    assert page.locator('#jlensNeuronContent tbody tr').count()==40
    page.locator('#readResiduals').scroll_into_view_if_needed()
    page.wait_for_function('!S.busy && !JL.loading',timeout=240000)
    page.click('#readResiduals')
    page.wait_for_selector('.jlens-residual-cell',timeout=240000)
    page.wait_for_function('!JL.loading',timeout=240000)
    assert page.locator('.jlens-residual-cell').count()==36*5
    page.locator('.jlens-residual-cell[data-layer="8"][data-position="3"]').click()
    page.wait_for_function('JL.cell?.layer===8 && JL.cell?.position===3')
    page.wait_for_selector('#jlensCell tbody tr',timeout=240000)
    assert page.locator('#jlensCell tbody tr').count()==20
    assert 'L8 / #3' in page.locator('#jlensCell').inner_text()
    page.locator('#jlensPanel').screenshot(path='results/ui/jlens-residual-ui.png')
    page.locator('#jlensNeuron').screenshot(path='results/ui/jlens-neuron-ui.png')
    page.locator('.jlens-residual-cell[data-layer="35"][data-position="4"]').click()
    page.wait_for_function("document.querySelector('#jlensCell').textContent.includes('L35 / #4')")
    page.wait_for_selector('#jlensCell tbody tr',timeout=240000)
    assert '89.58%' in page.locator('#jlensCell').inner_text()
    page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(200)
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
    assert not errors,errors
    b.close()
Path('results/ui/jlens-browser-verification.json').write_text(json.dumps(dict(page_errors=errors,directions=True,residual_cells=180,cell_top20=True,final_layer=True,mobile_overflow=False),indent=2))
print('PASS: signed direction tables, residual grid/cell selection, final-layer readout and mobile layout')
