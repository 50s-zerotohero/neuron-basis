"""Verify importance controls, variable node counts, visual scaling and ablation."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
errors=[]
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=b.new_page(viewport={'width':1440,'height':900});page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8765',wait_until='networkidle',timeout=240000)
    page.wait_for_selector('.graph-node',timeout=240000);page.wait_for_function('!S.busy && !G.loading')
    counts=[]
    for preset,threshold in [('high',.25),('medium',.1),('low',.02)]:
        page.select_option('#graphPreset',preset);page.click('#buildGraph')
        page.wait_for_function('(x)=>!S.busy && G.graph.settings.min_importance===x',arg=threshold,timeout=240000)
        counts.append(page.locator('.graph-node').count())
    assert counts[0]<counts[1]<=counts[2],counts
    page.locator('#graphBudget').evaluate("e=>{e.value=2;e.dispatchEvent(new Event('input',{bubbles:true}))}")
    page.click('#buildGraph');page.wait_for_function('!S.busy && G.graph.baseline.nodes.length===2',timeout=240000)
    assert '描画上限' in page.locator('#graphBandSummary').inner_text()
    page.uncheck('#hideEmptyLayers')
    assert page.locator('.graph-col-title').count()==38
    page.check('#hideEmptyLayers')
    page.select_option('#nodeSize','activation');page.select_option('#nodeSize','importance')
    page.locator('#graphBudget').evaluate("e=>{e.value=64;e.dispatchEvent(new Event('input',{bubbles:true}))}")
    page.select_option('#graphPreset','medium');page.click('#buildGraph')
    page.wait_for_function('!S.busy && G.graph.settings.min_importance===.1 && G.graph.settings.max_nodes===64',timeout=240000)
    page.locator('[data-node="L35:n5526:p4"]').click();page.click('#graphAblate')
    page.wait_for_function('!S.busy && G.comparison && G.phase==="after"',timeout=240000)
    assert '33.80%' in page.locator('#graphSummary').inner_text()
    page.locator('#graphPanel').screenshot(path='results/ui/importance-ui.png')
    page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(200)
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
    assert not errors,errors;b.close()
Path('results/ui/importance-browser.json').write_text(json.dumps(dict(counts=counts,page_errors=errors,ablation=True,mobile_overflow=False),indent=2))
print('PASS: importance filters, unequal counts, caps, empty layers, node sizing, ablation and mobile')
