"""Browser/GPU QA for exact multi-node selection and simultaneous ablation."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

errors=[];posts=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1500,'height':1050})
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:posts.append(r.post_data_json) if r.method=='POST' and r.url.endswith('/api/graph/ablate-nodes') else None)
    response=page.goto('http://127.0.0.1:8765/',wait_until='networkidle',timeout=240000)
    revision=response.headers['x-neuron-ui-version']
    page.wait_for_selector('.graph-node',timeout=240000)
    page.wait_for_function('!S.busy && !G.loading',timeout=240000)
    original=page.evaluate('({settings:readGraphSettings(),graph:G.graph,analysisId:S.analysis.id,prompt:S.analysis.prompt})')
    candidates=original['graph']['baseline']['nodes']
    last=next(n for n in candidates if n['layer']==35 and n['neuron']==5526 and n['position']==4)
    first=next(n for n in candidates if n['layer']<35 and n['position']<4)
    other=next(n for n in candidates if n['id'] not in (first['id'],last['id']))
    targets=[first,other,last]
    keys={n['id'] for n in targets}

    def node(n):return page.locator('[data-node="'+n['id']+'"]')
    def pick(n,**kwargs):
        node(n).click(**kwargs);page.keyboard.press('Escape')
    def selected():return set(page.evaluate('selectedSingleNodes().map(n=>nodeKey(n.layer,n.neuron,n.position))'))
    def wait_history(previous):page.wait_for_function('(n)=>!S.busy && S.history.length===n+1',arg=previous,timeout=240000)

    try:
        page.check('#graphMultiSelect');page.click('#graphClearSelection')
        assert selected()==set() and page.locator('#graphAblate').is_disabled()
        pick(first);pick(other)
        assert len(selected())==2
        pick(other);assert len(selected())==1
        page.uncheck('#graphMultiSelect')
        pick(other,modifiers=['Control']);assert len(selected())==2
        pick(last);assert selected()=={last['id']}
        page.check('#graphMultiSelect');pick(first);pick(other)
        assert selected()==keys
        assert page.locator('.graph-node.batch-selected').count()==3
        assert page.locator('.graph-node[aria-pressed="true"]').count()==3
        assert page.locator('#scope').is_disabled()
        page.locator('#tokens [data-position="2"]').click()
        page.wait_for_function('S.position===2')
        assert selected()==keys
        page.locator('[data-focus-node]').first.click();page.keyboard.press('Escape')
        assert selected()==keys
        page.locator('#graphPanel').screenshot(path='results/ui/multi-selection-desktop.png')
        history=page.evaluate('S.history.length')
        page.click('#graphAblate');wait_history(history)
        assert len(posts)==1 and len(posts[0]['nodes'])==3
        record=page.evaluate('G.comparison.intervention')
        assert record['scope']=='exact_nodes' and record['node_count']==3 and record['source_layer'] is None
        assert {f"L{n['layer']}:n{n['neuron']}:p{n['position']}" for n in record['nodes']}==keys
        assert record['hook_restored']
        assert page.locator('.graph-node.ablated').count()==3
        assert all(n['activation']==0 for n in page.evaluate('G.comparison.after.nodes') if n['id'] in keys)
        assert [n['id'] for n in page.evaluate('G.graph.baseline.nodes')]==[n['id'] for n in page.evaluate('G.comparison.after.nodes')]
        assert '3ノード同時' in page.locator('#history tr').first.inner_text()
        assert 'None' not in page.locator('#history tr').first.inner_text()
        for view in ('delta','before','after'):
            page.click('[data-graph-view="'+view+'"]')
            assert selected()==keys
            assert page.locator('.graph-node.ablated').count()==(0 if view=='before' else 3)
        print('PASS: checkbox/Control selection, exact joint GPU ablation, markers, history and all views',flush=True)

        # The detail-panel action must use the same exact selection.
        page.click('[data-mode="scale"]');assert page.locator('#intervene').is_disabled()
        page.click('[data-mode="ablate"]');assert not page.locator('#intervene').is_disabled()
        history=page.evaluate('S.history.length')
        page.click('#intervene');wait_history(history)
        assert len(posts)==2
        assert {tuple(n[k] for k in ('layer','neuron','position')) for n in posts[1]['nodes']}=={tuple(n[k] for k in ('layer','neuron','position')) for n in posts[0]['nodes']}
        assert abs(page.evaluate('G.comparison.intervention.after.log_probability')-record['after']['log_probability'])<.02
        saved=page.request.get('http://127.0.0.1:8765/api/export/'+original['analysisId']).json()
        assert saved['graph']['comparison']['intervention']['nodes']==page.evaluate('G.comparison.intervention.nodes')

        # A narrower view must preserve the basket and pin missing targets for ablation.
        page.check('#graphFocus')
        page.locator('#graphBudget').evaluate('(el)=>{el.value=1;el.dispatchEvent(new Event("input",{bubbles:true}))}')
        page.click('#buildGraph')
        page.wait_for_function('!S.busy && !G.loading && G.graph.settings.max_nodes===1',timeout=240000)
        assert selected()==keys and '未表示' in page.locator('#graphSelectionCount').inner_text()
        if not page.locator('.graph-node.batch-selected').count():
            assert page.locator('#graphFocus').is_disabled()
            assert page.locator('.graph-node[opacity="0.15"]').count()==0
        history=page.evaluate('S.history.length');page.click('#graphAblate');wait_history(history)
        assert page.evaluate('G.graph.settings.max_nodes')==3
        assert {n['id'] for n in page.evaluate('G.graph.baseline.nodes')}==keys
        assert all(n['activation']==0 for n in page.evaluate('G.comparison.after.nodes'))
        print('PASS: detail-panel batch action, repeatability, export and automatic inclusion of hidden selections',flush=True)

        # Remove one chip, clear, select all, and use keyboard modifiers.
        page.locator('[data-remove-node]').first.click();assert len(selected())==2
        page.click('#graphSelectAll');assert len(selected())==3
        page.click('#graphClearSelection');assert not selected()
        page.uncheck('#graphMultiSelect')
        visible=page.evaluate('G.graph.baseline.nodes')
        node(visible[0]).focus();page.keyboard.press('Enter');page.keyboard.press('Escape')
        assert len(selected())==1
        node(visible[1]).focus();page.keyboard.press('Control+Enter');page.keyboard.press('Escape')
        assert len(selected())==2
        page.fill('#prompt','The capital of Italy is')
        assert page.locator('#graphAblate').is_disabled() and page.locator('#intervene').is_disabled()
        page.fill('#prompt',original['prompt'])
        page.set_viewport_size({'width':390,'height':844})
        page.wait_for_timeout(250)
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.locator('#graphPanel').screenshot(path='results/ui/multi-selection-mobile.png')
        assert not errors,errors
    finally:
        page.evaluate('(settings)=>{MS.nodes.clear();MS.multi=false;setGraphSettings(settings);}',original['settings'])
        page.evaluate('() => { buildGraph(false); }')
        page.wait_for_function('!S.busy && !G.loading',timeout=240000)
        browser.close()

report=dict(page_errors=errors,exact_joint_targets=[{k:n[k] for k in ('layer','neuron','position')} for n in targets],
    control_and_checkbox_selection=True,keyboard=True,remove_and_clear=True,select_all=True,
    exact_batch_ablation=True,detail_action=True,hidden_targets_added=True,scope_preserved=True,
    hooks_restored=True,before_after_delta=True,export=True,mobile_overflow=False,
    original_settings_restored=True,url='http://localhost:8765/?ui='+revision)
Path('results/ui/multi-selection-browser-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False),flush=True)
