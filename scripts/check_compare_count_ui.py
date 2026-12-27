"""GPU/browser QA for count-first selection and automatic threshold readouts."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

errors=[];records=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1440,'height':1000})
    page.on('pageerror',lambda e:errors.append(str(e)))
    response=page.goto('http://127.0.0.1:8765/?mode=compare',wait_until='networkidle',timeout=240000)
    revision=response.headers['x-neuron-ui-version']
    page.wait_for_function('C.data && !C.busy && !S.busy',timeout=240000)
    original=page.evaluate('({settings:readCompareGraphSettings(),inputs:compareInputValues(),a:C.data.a.id,b:C.data.b.id})')
    manual=original['settings']['min_importance']
    success=False

    def rebuild():
        previous=page.evaluate('C.data.id')
        page.click('#rebuildCompareGraph')
        page.wait_for_function('(id)=>!C.busy && C.data.id!==id',arg=previous,timeout=240000)
        assert page.evaluate('C.data.a.id')==original['a'] and page.evaluate('C.data.b.id')==original['b']

    def target_count(count):
        page.locator('#compareBudget').evaluate('(el,n)=>{el.value=n;el.dispatchEvent(new Event("input",{bubbles:true}))}',count)

    try:
        page.select_option('#compareSelectionMode','count')
        assert page.locator('#compareThreshold').is_disabled()
        assert page.locator('#comparePreset').is_disabled()
        assert page.locator('#compareBudgetLabel').inner_text()=='目標ノード数'
        previous_ids=set();previous_cutoff=1
        for count in [8,32,50]:
            target_count(count)
            assert page.locator('#compareSettingsState').inner_text()=='未適用'
            rebuild()
            stats=page.evaluate('C.data.selection')
            ids=set(page.evaluate('C.data.graph.a.nodes.map(n=>n.id)'))
            assert stats['selection_mode']=='count'
            assert len(ids)==count and page.locator('.compare-graph-node').count()==count*2
            assert previous_ids<=ids
            assert stats['effective_min_importance']<=previous_cutoff
            assert stats['shortfall_count']==0 and stats['min_importance']==manual
            assert page.evaluate('readCompareGraphSettings().min_importance')==manual
            assert page.locator('#compareSettingsState').inner_text()=='適用済み'
            assert '自動 ' in page.locator('#compareThresholdValue').inner_text()
            assert f'表示 {count} / 目標 {count}' in page.locator('#compareSelectionHint').inner_text()
            records.append(dict(target=count,displayed=len(ids),effective_min_importance=stats['effective_min_importance']))
            previous_ids=ids;previous_cutoff=stats['effective_min_importance']
        print('PASS: actual GPU graph counts 8 -> 32 -> 50, nested important-node sets, automatic cutoffs and unchanged analysis IDs',flush=True)

        # Returning to manual mode must recover the original cutoff, not the auto cutoff.
        page.select_option('#compareSelectionMode','threshold')
        assert not page.locator('#compareThreshold').is_disabled()
        assert float(page.locator('#compareThreshold').input_value())==round(manual*100)
        rebuild()
        assert page.evaluate('C.data.selection.selection_mode')=='threshold'
        assert page.evaluate('C.data.selection.effective_min_importance')==manual
        assert page.evaluate('C.data.graph.a.nodes.length')==min(50,page.evaluate('C.data.selection.eligible_count'))
        manual_count=page.evaluate('C.data.graph.a.nodes.length')
        page.select_option('#compareSelectionMode','count');rebuild()
        assert page.evaluate('C.data.graph.a.nodes.length')==50
        assert 'Paris' in page.locator('[data-side="b"] .compare-output').text_content()
        export_url=page.locator('#compareExport').get_attribute('href')
        saved=page.request.get('http://127.0.0.1:8765'+export_url).json()
        assert saved['comparison']['selection']['selection_mode']=='count'
        assert saved['comparison']['selection']['requested_count']==50
        assert saved['comparison']['selection']['min_importance']==manual

        page.reload(wait_until='networkidle')
        page.wait_for_function('C.data && !C.busy && !S.busy',timeout=240000)
        assert page.locator('#compareSelectionMode').input_value()=='count'
        assert page.locator('#compareSettingsState').inner_text()=='適用済み'
        assert page.locator('#compareThreshold').is_disabled()
        assert page.evaluate('readCompareGraphSettings().min_importance')==manual
        page.locator('.compare-main-panel').screenshot(path='results/ui/compare-count-desktop.png')
        page.set_viewport_size({'width':390,'height':844})
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.locator('.compare-main-panel').screenshot(path='results/ui/compare-count-mobile.png')
        assert not errors,errors
        success=True
    finally:
        if not success:
            page.evaluate('(s)=>setCompareGraphSettings(s)',original['settings'])
            previous=page.evaluate('C.data.id')
            page.evaluate('() => { runInputComparison(false); }')
            page.wait_for_function('(id)=>!C.busy && C.data.id!==id',arg=previous,timeout=240000)
        browser.close()

result=dict(page_errors=errors,counts=records,analysis_ids_preserved=True,manual_cutoff_restored=True,
    manual_displayed=manual_count,export_and_reload=True,mobile_overflow=False,
    url='http://localhost:8765/?mode=compare&ui='+revision)
Path('results/ui/compare-count-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False),flush=True)
