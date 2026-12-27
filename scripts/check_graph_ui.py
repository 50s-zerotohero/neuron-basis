"""Browser QA for sparse paths, selection and before/after/delta views."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1600,'height':1100},device_scale_factor=1)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8765',wait_until='networkidle',timeout=240000)
    page.wait_for_selector('.graph-node',timeout=240000)
    page.wait_for_function('!S.busy && !G.loading',timeout=240000)
    assert page.locator('.overview-cell').count()==36*5
    # Choose the known high-contribution final-layer neuron in the graph.
    node=page.locator('[data-node="L35:n5526:p4"]')
    node.click()
    page.wait_for_function('S.selected?.layer===35 && S.selected?.neuron===5526')
    assert 'L35 / n5526' in page.locator('#graphSelection').inner_text()
    assert page.locator('#layerFilter').input_value()=='35'
    page.locator('#graphAblate').click()
    page.wait_for_function('G.comparison && G.phase==="after" && !S.busy',timeout=240000)
    assert page.locator('[data-node="L35:n5526:p4"]').get_attribute('class').find('ablated')>=0
    assert '33.80%' in page.locator('#graphSummary').inner_text()
    assert '後 0.000' in page.locator('#graphSelection').inner_text()
    page.click('[data-graph-view="delta"]')
    assert page.locator('.graph-output').text_content().find('pp')>=0
    page.click('[data-graph-view="before"]')
    assert 'ablated' not in page.locator('[data-node="L35:n5526:p4"]').get_attribute('class')
    page.click('[data-graph-view="after"]')
    page.check('#graphFocus')
    assert page.locator('.influence-edge').count()>0
    panel=page.locator('#graphPanel')
    panel.screenshot(path='results/ui/graph-desktop.png')
    page.set_viewport_size({'width':390,'height':844})
    page.screenshot(path='results/ui/graph-mobile.png',full_page=True)
    assert not page.evaluate('document.documentElement.scrollWidth>window.innerWidth')
    # Edited input cannot invoke graph ablation against stale data.
    page.fill('#prompt','The capital of France is')
    assert page.locator('#graphAblate').is_disabled()
    page.fill('#prompt','The capital of Japan is')
    assert not page.locator('#graphAblate').is_disabled()
    assert not errors,errors
    browser.close()
Path('results/ui/graph-browser-verification.json').write_text(json.dumps({'page_errors':errors,'node_selection':True,'ablation_comparison':True,'before_after_delta':True,'mobile_overflow':False},indent=2))
print('PASS: graph selection, linked details, ablation, before/after/delta, focus, mobile, stale-input guard')
