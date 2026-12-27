"""Verify real external catalog data in both modes, retry and stale responses."""
import json
import re
from pathlib import Path

from playwright.sync_api import sync_playwright


errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1500,'height':1100})
    page.on('pageerror',lambda error:errors.append(str(error)))
    response=page.goto('http://127.0.0.1:8765/',wait_until='networkidle',timeout=120000)
    revision=response.headers['x-neuron-ui-version']
    page.wait_for_function('S.catalog && C.data && C.catalog',timeout=120000)
    original=page.evaluate('({analysis:S.analysis.id,graphSettings:readGraphSettings(),comparison:C.data.id,selection:C.data.selection})')

    def assert_catalog(selector,card,pole):
        page.wait_for_selector(selector+' .readout',timeout=120000)
        reads=next(row for row in card['evidence']['reads'] if row['pole']==pole)
        assert page.locator(selector+' .readout').nth(0).text_content()==reads['write_R_str']
        assert page.locator(selector+' .readout').nth(1).text_content()==reads['read_S_str']
        assert page.locator(selector+f' [data-pole="{pole}"]').get_attribute('aria-pressed')=='true'
        assert page.locator(selector+' a[href="'+card['url']+'"]').count()==1
        assert '一部データを取得できません' not in page.locator(selector).inner_text()

    page.fill('#neuronSearch','35:5526');page.click('#jump')
    page.wait_for_function('S.catalog?.layer===35 && S.catalog.neuron===5526')
    legacy=page.request.get('http://127.0.0.1:8765/api/catalog?layer=35&neuron=5526').json()
    for pole in (1,-1):
        page.click(f'#catalog [data-pole="{pole}"]');assert_catalog('#catalog',legacy,pole)
    page.locator('.detail-panel').screenshot(path='results/ui/catalog-single.png')
    page.click('#graphClearSelection')
    assert page.locator('#catalog').inner_text()==''
    page.fill('#neuronSearch','35:5526');page.click('#jump')
    page.wait_for_function('S.catalog?.neuron===5526');assert_catalog('#catalog',legacy,page.evaluate('S.pole'))

    page.click('[data-input-mode="compare"]')
    page.wait_for_selector('#compareCatalog .readout')
    current=page.request.get('http://127.0.0.1:8765/api/catalog?layer=29&neuron=562').json()
    assert current['revision']!=legacy['revision'] and current['errors']==[]
    assert_catalog('#compareCatalog',current,1)
    assert 'A/B共通' in page.locator('#compareCatalog').inner_text()
    page.wait_for_selector('#compareNeuronLens .jlens-poles',timeout=120000)

    nodes=page.evaluate('C.data.graph.a.nodes')
    first=next(n for n in nodes if n['layer']==35 and n['neuron']==5526)
    other=next(n for n in nodes if n['layer']==35 and n['id']!=first['id'])

    def pick(node):
        page.locator('[data-compare-node="'+node['id']+'"]').first.click()
        page.keyboard.press('Escape')

    pick(first)
    page.wait_for_function('C.catalog?.layer===35 && C.catalog.neuron===5526')
    for pole in (1,-1):
        page.click(f'#compareCatalog [data-pole="{pole}"]');assert_catalog('#compareCatalog',legacy,pole)
    page.locator('#compareCatalog').screenshot(path='results/ui/catalog-compare.png')

    # Catalog errors are recoverable while local neuron/J-Lens details stay usable.
    page.route(re.compile(r'/api/catalog\?'),lambda route:route.fulfill(status=503,json={'detail':'カタログ接続のテストエラー'}),times=1)
    pick(first)
    page.wait_for_selector('#compareCatalog [data-catalog-retry]')
    assert 'テストエラー' in page.locator('#compareCatalog').inner_text()
    page.wait_for_selector('#compareNeuronLens .jlens-poles')
    page.click('#compareCatalog [data-catalog-retry]')
    page.wait_for_function('C.catalog?.neuron===5526');assert_catalog('#compareCatalog',legacy,1)

    # Failed local diagnostics must not suppress independent external evidence.
    page.route(re.compile(r'/api/compare/neuron\?'),lambda route:route.fulfill(status=503,json={'detail':'ローカル読出しのテストエラー'}),times=1)
    pick(other)
    page.wait_for_function('(n)=>C.catalog?.neuron===n',arg=other['neuron'])
    assert 'ローカル読出し' in page.locator('#compareNeuronLens').inner_text()
    assert_catalog('#compareCatalog',page.evaluate('C.catalog'),1)

    # An old response arriving after another selection cannot replace that card.
    held=[]
    page.route(re.compile(r'/api/catalog\?'),lambda route:held.append(route),times=1)
    pick(first);page.wait_for_timeout(100);assert held
    pick(other)
    page.wait_for_function('(n)=>C.catalog?.neuron===n',arg=other['neuron'])
    with page.expect_response(lambda r:'/api/catalog?' in r.url and 'neuron=5526' in r.url):
        held[0].continue_()
    page.wait_for_timeout(250)
    assert page.evaluate('C.catalog.neuron')==other['neuron']
    assert 'n'+str(other['neuron']) in page.locator('#compareNeuronTitle').inner_text()

    page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(250)
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
    page.locator('#compareCatalog').screenshot(path='results/ui/catalog-compare-mobile.png')
    assert page.evaluate('S.analysis.id')==original['analysis']
    assert page.evaluate('readGraphSettings()')==original['graphSettings']
    assert page.evaluate('C.data.id')==original['comparison']
    assert page.evaluate('C.data.selection')==original['selection']
    assert not errors,errors
    browser.close()

report=dict(url='http://localhost:8765/?mode=compare&ui='+revision,
    single_input=True,two_inputs=True,both_poles=True,legacy_cache=True,
    current_revision=current['revision'],current_uncached_layer_recovered=True,
    retry=True,independent_of_local_diagnostics=True,stale_response_guard=True,
    mobile_overflow=False,input_and_graph_settings_unchanged=True,page_errors=errors)
Path('results/ui/catalog-browser-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False),flush=True)
