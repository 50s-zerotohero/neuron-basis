"""Check real comparison rebuilds vs immediate, GPU-free display adjustments."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

errors=[];posts=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1440,'height':1000})
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:posts.append(r.post_data_json) if r.method=='POST' and r.url.endswith('/api/compare') else None)
    page.goto('http://127.0.0.1:8765',wait_until='networkidle',timeout=240000)
    page.click('[data-input-mode="compare"]')
    page.wait_for_function('C.data && !C.busy && !S.busy',timeout=240000)
    original=page.evaluate('({settings:readCompareGraphSettings(),id:C.data.id,a:C.data.a.id,b:C.data.b.id,inputs:compareInputValues()})')
    try:
        assert page.locator('#compareGraphSettings').is_visible()
        assert page.locator('.compare-layer-check').count()==36
        assert page.locator('#compareThreshold').get_attribute('type')=='range'
        assert page.locator('#compareBudget').get_attribute('type')=='range'
        assert page.locator('#compareSettingsState').inner_text()=='適用済み'
        page.select_option('#compareSelectionMode','threshold')
        page.select_option('#compareLayers','6')
        assert page.locator('.compare-layer-check:checked').count()==6
        page.select_option('#compareLayers','12')
        assert page.locator('.compare-layer-check:checked').count()==12
        page.select_option('#compareLayers','36')
        assert page.locator('.compare-layer-check:checked').count()==36
        page.select_option('#comparePreset','high')
        assert page.locator('#compareThreshold').input_value()=='25'
        page.locator('#compareThreshold').focus()
        page.keyboard.press('ArrowRight')
        assert page.locator('#compareThresholdValue').inner_text()=='26%'
        assert page.locator('#comparePreset').input_value()=='custom'
        page.select_option('#comparePreset','medium')
        page.locator('#compareBudget').focus();page.keyboard.press('Home')
        for _ in range(3):page.keyboard.press('ArrowRight')
        assert page.locator('#compareBudgetValue').inner_text()=='4'
        page.select_option('#compareLayers','custom')
        page.click('#compareClearLayers')
        assert page.locator('#runCompare').is_disabled()
        assert page.locator('#rebuildCompareGraph').is_disabled()
        page.locator('.compare-layer-check[value="8"]').check()
        page.locator('.compare-layer-check[value="35"]').check()
        page.locator('#compareLayerPicker summary').click()
        assert page.locator('#compareSettingsState').inner_text()=='未適用'
        assert page.evaluate('C.data.id')==original['id']
        assert not posts
        page.click('#rebuildCompareGraph')
        page.wait_for_function('(id)=>!C.busy && C.data.id!==id',arg=original['id'],timeout=240000)
        assert len(posts)==1 and posts[0]['layers']==[8,35] and posts[0]['max_nodes']==4
        assert page.evaluate('C.data.a.id')==original['a'] and page.evaluate('C.data.b.id')==original['b']
        assert page.evaluate('C.data.graph.a.nodes.length')<=4
        assert page.locator('#compareSettingsState').inner_text()=='適用済み'
        assert 'Paris' in page.locator('[data-side="b"] .compare-output').text_content()
        print('PASS: presets, individual layers, zero-layer guard and shared A/B rebuild without reanalysis',flush=True)

        data_id=page.evaluate('C.data.id')
        base_width=page.locator('.compare-graph-scroll svg').first.evaluate('(el)=>parseFloat(el.style.width)')
        page.locator('#compareZoom').focus();page.keyboard.press('End');page.keyboard.press('ArrowLeft');page.keyboard.press('ArrowLeft')
        assert page.locator('#compareZoomValue').inner_text()=='140%'
        widths=page.locator('.compare-graph-scroll svg').evaluate_all('(els)=>els.map(el=>parseFloat(el.style.width))')
        assert widths[0]==widths[1] and abs(widths[0]/base_width-1.4)<1e-6
        def radii():return page.locator('.compare-graph-node').evaluate_all('(els)=>els.map(el=>el.querySelector("circle:last-of-type").getAttribute("r"))')
        before=radii();page.select_option('#compareNodeSize','contribution')
        assert radii()!=before
        page.locator('.compare-graph-node').last.click()
        page.keyboard.press('Escape')
        page.check('#compareGraphFocus')
        assert page.locator('.compare-graph-node.selected').first.get_attribute('opacity')=='1'
        assert page.locator('.compare-graph-node[opacity="0.15"]').count()>0
        page.click('[data-compare-view="delta"]')
        assert page.locator('#compareZoom').input_value()=='140'
        assert page.locator('#compareGraphFocus').is_checked()
        page.click('[data-compare-view="both"]')
        page.uncheck('#compareHideEmpty')
        columns=page.locator('.compare-graph-box').first.locator('.graph-col-title').all_text_contents()
        assert 'L8' in columns and 'L35' in columns
        assert page.evaluate('C.data.id')==data_id and len(posts)==1
        page.fill('#comparePromptB','The capital of Italy is')
        assert page.locator('#rebuildCompareGraph').is_disabled()
        page.fill('#comparePromptB',original['inputs']['prompt_b'])
        assert not page.locator('#rebuildCompareGraph').is_disabled()
        print('PASS: zoom, circle metric, route focus, empty layers and view changes make no comparison POST',flush=True)
        page.locator('.compare-main-panel').screenshot(path='results/ui/compare-settings-desktop.png')
        page.set_viewport_size({'width':390,'height':844})
        page.locator('#compareLayerPicker summary').click()
        box=page.locator('.compare-layer-options').bounding_box()
        assert box['x']>=0 and box['x']+box['width']<=390
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.locator('.compare-main-panel').screenshot(path='results/ui/compare-settings-mobile.png')
        page.locator('#compareLayerPicker summary').click()
        assert not errors,errors
    finally:
        # Leave the user's pair and candidate settings as they were.
        page.evaluate('''(original)=>{
            const i=original.inputs;
            document.querySelector('#comparePromptA').value=i.prompt_a;
            document.querySelector('#comparePromptB').value=i.prompt_b;
            document.querySelector('#compareTargetA').value=i.target_a;
            document.querySelector('#compareTargetB').value=i.target_b;
            document.querySelector('#compareTargetMode').value=i.target_a===i.target_b?'common':'separate';
            targetModeChanged();setCompareGraphSettings(original.settings);
            document.querySelector('#compareGraphFocus').checked=false;
            document.querySelector('#compareZoom').value=100;
            document.querySelector('#compareNodeSize').value='display';
            document.querySelector('#compareHideEmpty').checked=true;
            C.view='both';
        }''',original)
        previous=page.evaluate('C.data.id')
        page.evaluate('() => { runInputComparison(false); }')
        page.wait_for_function('(id)=>!C.busy && C.data.id!==id',arg=previous,timeout=240000)
    browser.close()
Path('results/ui/compare-settings-verification.json').write_text(json.dumps(dict(
    page_errors=errors,presets=True,individual_layers=True,pending_applied=True,
    layer_validation=True,analysis_ids_preserved=True,zoom=True,circle_size=True,
    focus=True,visual_changes_require_no_recalculation=True,mobile_overflow=False,
    original_settings_restored=True),indent=2))
print('PASS: comparison display settings; original pair settings restored')
