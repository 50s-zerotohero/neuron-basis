"""Browser QA for baseline input comparisons; requires verify_compare_gpu.py first."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1440,'height':1000})
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8765',wait_until='networkidle',timeout=240000)
    page.click('[data-input-mode="compare"]')
    page.wait_for_function('C.data && !C.busy',timeout=240000)
    # Exercise the form itself, using the already retained pair of analyses.
    previous=page.evaluate('C.data.id')
    page.click('#runCompare')
    page.wait_for_function('(id)=>C.data.id!==id && !C.busy',arg=previous,timeout=240000)
    page.wait_for_selector('#compareRanking tr[data-neuron]',timeout=240000)
    page.wait_for_selector('#compareNeuronLens tbody tr',timeout=240000)
    page.wait_for_selector('#compareResidualDetail .compare-watched tbody tr',timeout=240000)
    assert not page.locator('#singleInputPanel').is_visible()
    assert '評価対象が異なります' in page.locator('#compareScope').inner_text()
    assert page.locator('#compareTargetMode').input_value()=='separate'
    assert 'Tokyo' in page.locator('[data-side="a"] .compare-output').text_content()
    assert '89.58%' in page.locator('[data-side="a"] .compare-output').text_content()
    assert 'Paris' in page.locator('[data-side="b"] .compare-output').text_content()
    assert '65.05%' in page.locator('[data-side="b"] .compare-output').text_content()
    assert page.locator('.compare-graph-box').count()==2
    assert page.locator('.compare-residual-grid tbody tr').count()==36
    assert page.locator('#compareResiduals button').count()==36*5
    assert page.locator('#compareRanking tr[data-neuron]').count()==80
    assert page.locator('#compareNeuronLens tbody tr').count()==10
    assert 'Paris' in page.locator('#comparePredictions').inner_text()
    assert '89.58%' in page.locator('#compareResidualDetail').inner_text()
    # Every paired graph node has identical coordinates in A/B.
    coords=page.evaluate('''() => [...document.querySelectorAll('.compare-graph-box')].map(box=>[...box.querySelectorAll('.compare-graph-node')].map(n=>[n.dataset.compareNode,n.querySelector('circle:last-of-type').getAttribute('cx'),n.querySelector('circle:last-of-type').getAttribute('cy')]))''')
    assert coords[0]==coords[1]
    # Each input selects its own strong edges; aligned nodes do not force equal paths.
    def edge_sets():
        return page.locator('.compare-graph-box').evaluate_all('(boxes)=>boxes.map(box=>[...box.querySelectorAll(".compare-edge")].map(e=>e.dataset.source+">"+e.dataset.target).sort())')
    individual=edge_sets()
    assert individual[0]!=individual[1]
    page.select_option('#compareEdgeMode','shared')
    shared=edge_sets()
    assert shared[0]==shared[1]
    assert set(individual[0])<=set(shared[0]) and set(individual[1])<=set(shared[1])
    page.select_option('#compareEdgeMode','individual')
    assert edge_sets()==individual
    page.locator('#inputComparePanel').screenshot(path='results/ui/compare-desktop.png')
    # Graph-local Top5 works in comparison mode without changing the selection.
    selected=page.evaluate('C.selected')
    page.locator('.compare-graph-node').last.hover()
    page.wait_for_selector('#compareLensPreview tbody tr',timeout=240000)
    assert page.locator('#compareLensPreview tbody tr').count()==10
    assert page.evaluate('C.selected')==selected
    assert 'Activation A' in page.locator('#compareLensPreview').inner_text()
    page.keyboard.press('Escape')
    page.locator('#compareLensPreview').wait_for(state='hidden')
    page.click('[data-compare-view="delta"]')
    assert page.locator('.compare-graph-box').count()==1
    assert '差分 B − A' in page.locator('#compareGraphs').inner_text()
    assert '距離' in page.locator('#compareResiduals').inner_text()
    page.locator('#compareResiduals button[data-layer="8"][data-column="3"]').click()
    page.wait_for_selector('#compareResidualDetail .compare-watched',timeout=240000)
    page.wait_for_function('document.querySelector("#compareResidualDetail h3").textContent.includes("L8")')
    assert 'Japan' in page.locator('#compareResidualDetail h3').inner_text()
    assert 'France' in page.locator('#compareResidualDetail h3').inner_text()
    page.click('[data-compare-view="a"]')
    node=page.locator('.compare-graph-node').last
    node_id=node.get_attribute('data-compare-node')
    node.click()
    page.wait_for_function('(id)=>C.selected===id',arg=node_id)
    page.wait_for_selector('#compareNeuronLens tbody tr',timeout=240000)
    assert page.locator('#compareNeuronLens tbody tr').count()==10
    page.keyboard.press('Escape')
    page.click('[data-compare-view="b"]')
    assert page.locator('.compare-graph-node.selected').count()==1
    page.select_option('#compareDisplayMetric','contribution')
    assert page.locator('.compare-graph-node.selected').count()==1
    page.click('[data-compare-view="both"]')
    # Horizontal scroll follows between A and B.
    page.evaluate('document.querySelector(".compare-graph-scroll").scrollLeft=350')
    page.wait_for_timeout(100)
    positions=page.locator('.compare-graph-scroll').evaluate_all('(ps)=>ps.map(p=>p.scrollLeft)')
    assert positions[0]==positions[1]
    # Common-target mode is still available, while the restored demo ends at Paris.
    page.select_option('#compareTargetMode','common')
    page.click('#runCompare')
    page.wait_for_function('C.data.same_target && !C.busy',timeout=240000)
    assert '共通の評価対象' in page.locator('#compareScope').inner_text()
    assert 'Tokyo' in page.locator('[data-side="b"] .compare-output').text_content()
    page.select_option('#compareTargetMode','separate')
    assert page.locator('#compareTargetB').input_value()==' Paris'
    page.click('#runCompare')
    page.wait_for_function('C.data && !C.data.same_target && !C.busy',timeout=240000)
    assert '評価対象が異なります' in page.locator('#compareScope').inner_text()
    assert 'Paris' in page.locator('[data-side="b"] .compare-output').text_content()
    page.fill('#comparePromptB','The capital of Italy is')
    assert '前回の比較' in page.locator('#compareStatus').inner_text()
    assert 'France' in page.locator('#comparePredictions').inner_text()
    page.fill('#comparePromptB','The capital of France is')
    page.set_viewport_size({'width':390,'height':844})
    page.wait_for_timeout(300)
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
    page.screenshot(path='results/ui/compare-mobile.png',full_page=True)
    # Existing single-input controls remain available with the same analysis.
    single_id=page.evaluate('S.analysis.id')
    page.click('[data-input-mode="single"]')
    assert page.locator('#singleInputPanel').is_visible()
    assert single_id==page.evaluate('S.analysis.id')
    assert not page.locator('#inputComparePanel').is_visible()
    assert not errors,errors
    browser.close()
Path('results/ui/compare-browser-verification.json').write_text(json.dumps(dict(
    page_errors=errors,shared_coordinates=True,all_36_residual_layers=True,all_neuron_ranking=True,
    views=True,node_selection=True,cell_selection=True,synchronized_scroll=True,
    separate_target_outputs=True,independent_edge_selection=True,shared_edges_option=True,
    stale_form_notice=True,single_input_preserved=True,mobile_overflow=False),indent=2))
print('PASS: input A/B/delta UI, shared graph layout, neuron/lens details, residuals, scroll, mobile and single-input state')
