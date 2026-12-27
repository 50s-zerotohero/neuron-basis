"""Browser/GPU regression: select all, ablate, clear selection, restore and reload."""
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
    page.wait_for_function('S.analysis && G.graph && !S.busy && !G.loading',timeout=240000)
    analysis_id=page.evaluate('S.analysis.id')
    original_probability=page.evaluate('S.analysis.baseline.probability')

    def wait_idle():
        page.wait_for_function('!S.busy && !MS.operation && !MS.restoring && !G.loading',timeout=240000)

    def check_normal():
        assert page.evaluate('G.phase==="before" && G.comparison===null')
        assert page.locator('.graph-node.ablated').count()==0
        assert '通常時を表示中' in page.locator('#interventionViewStatus').inner_text()
        assert '介入後 · 次トークン上位候補' not in page.locator('#predictions').inner_text()
        assert page.locator('#graphRestore').is_disabled()
        assert page.locator('[data-graph-view="after"]').is_disabled()
        saved=page.request.get('http://127.0.0.1:8765/api/export/'+analysis_id).json()
        assert saved['graph']['comparison'] is None
        assert saved['intervention_reset_at']>max(r['created_at'] for r in saved['interventions'])

    try:
        page.click('#graphSelectAll')
        count=page.evaluate('MS.nodes.size');assert count>1
        history=page.evaluate('S.history.length')
        page.click('#graphAblate');wait_idle()
        assert page.evaluate('S.history.length')==history+1
        assert page.evaluate('G.comparison.intervention.node_count')==count
        assert all(n['activation']==0 for n in page.evaluate('G.comparison.after.nodes'))
        assert page.locator('.graph-node.ablated').count()==count
        page.click('#graphClearSelection')
        assert page.evaluate('MS.nodes.size===0 && S.selected===null')
        assert page.locator('.graph-node.selected,.graph-node.batch-selected').count()==0
        assert page.locator('.graph-node.ablated').count()==count
        assert not page.locator('#graphRestore').is_disabled()
        # A failed restore must remain retryable and must retain the experiment result.
        page.route('**/api/interventions/reset',lambda r:r.fulfill(status=503,json={'detail':'テスト用の復元確認エラー'}),times=1)
        page.click('#graphRestore');wait_idle()
        assert 'テスト用' in page.locator('#graphStatus').inner_text()
        assert page.evaluate('G.comparison!==null') and not page.locator('#graphRestore').is_disabled()
        page.click('#graphRestore');wait_idle();check_normal()
        assert page.evaluate('MS.nodes.size===0 && S.selected===null')
        assert page.evaluate('S.history.length')==history+1
        page.locator('#graphPanel').screenshot(path='results/ui/ablation-restored-desktop.png')
        print(f'PASS: all {count} displayed nodes ablated, selection cleared, restore retried and normal prediction recovered',flush=True)

        page.reload(wait_until='networkidle')
        page.wait_for_function('G.graph && !S.busy && S.history.length>0',timeout=240000)
        check_normal()
        assert page.evaluate('S.history.length')==history+1

        # Hold a request to reliably exercise the return-to-normal action while busy.
        held=[]
        page.route('**/api/graph/ablate-nodes',lambda r:held.append(r),times=1)
        page.click('#graphSelectAll');page.click('#graphAblate')
        page.wait_for_function('MS.operation!==null && S.busy')
        assert held and not page.locator('#graphRestore').is_disabled()
        assert '完了後' in page.locator('#graphRestore').inner_text()
        assert '処理中' in page.locator('#graphStatus').inner_text()
        assert not page.locator('#graphClearSelection').is_disabled()
        page.click('#graphClearSelection')
        assert page.evaluate('MS.nodes.size===0 && S.busy')
        page.wait_for_timeout(1100)
        assert '1秒経過' in page.locator('#graphStatus').inner_text()
        page.click('#graphRestore')
        assert page.evaluate('MS.operation.restoreRequested && S.busy')
        assert page.locator('#graphRestore').is_disabled()
        assert '予約済み' in page.locator('#graphStatus').inner_text()
        page.locator('#graphPanel').screenshot(path='results/ui/ablation-return-queued.png')
        held[0].continue_();wait_idle();check_normal()
        assert page.evaluate('S.history.length')==history+2
        assert len(posts)==2 and all(len(body['nodes'])==count for body in posts)
        page.wait_for_timeout(1200);check_normal()  # no late response resurrects ablation
        print('PASS: busy selection clear, elapsed-time display, queued restore, history and reload persistence',flush=True)

        # A queued restore failure must show the completed result and allow retry.
        held=[]
        page.route('**/api/graph/ablate-nodes',lambda r:held.append(r),times=1)
        page.route('**/api/interventions/reset',lambda r:r.fulfill(status=503,json={'detail':'予約した復帰のテストエラー'}),times=1)
        page.click('#graphSelectAll');page.click('#graphAblate');page.click('#graphRestore')
        held[0].continue_();wait_idle()
        assert page.evaluate('G.phase==="after" && G.comparison!==null')
        assert page.evaluate('S.history.length')==history+3
        assert '予約した復帰' in page.locator('#graphStatus').inner_text()
        assert not page.locator('#graphRestore').is_disabled()
        page.click('#graphRestore');wait_idle();check_normal()
        print('PASS: queued restore error retains completed history and allows retry',flush=True)

        page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(250)
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.locator('#graphPanel').screenshot(path='results/ui/ablation-restored-mobile.png')
        assert not errors,errors
    finally:
        browser.close()

report=dict(revision=revision,analysis_id=analysis_id,node_count=count,
    all_nodes_zero=True,clear_selection=True,clear_focused_node=True,restore=True,
    restore_error_retry=True,queued_restore_error_retry=True,history_preserved=True,reload_persistence=True,
    busy_selection_clear=True,elapsed_time=True,queued_restore=True,
    original_probability=original_probability,page_errors=errors)
Path('results/ui/ablation-reset-browser-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False),flush=True)
