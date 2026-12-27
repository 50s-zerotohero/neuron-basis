"""Browser QA for graph-local J-Lens previews against the running GPU app."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

errors = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=['--no-sandbox'])
    page = browser.new_page(viewport={'width':1440, 'height':1000})
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto('http://127.0.0.1:8765', wait_until='networkidle', timeout=240000)
    if page.evaluate('S.analysis===null'):
        page.click('#analyze')
    page.wait_for_selector('.graph-node', timeout=240000)
    page.wait_for_function('!S.busy && !G.loading', timeout=240000)
    node = page.locator('.graph-node').last
    node_id = node.get_attribute('data-node')
    selected = page.evaluate('JSON.stringify([S.selected,S.position])')
    node.hover()
    card = page.locator('#graphLensPreview')
    page.wait_for_selector('#graphLensPreview tbody tr', timeout=240000)
    assert card.locator('tbody tr').count() == 10
    assert selected == page.evaluate('JSON.stringify([S.selected,S.position])')
    assert node.get_attribute('aria-expanded') == 'true'
    # The displayed tokens must be the actual signed J-Lens results.
    expected = page.evaluate('''async () => {
        const n=G.graph.baseline.nodes.find(n=>n.id===graphLens.node);
        const r=await fetchNeuronLens(S.analysis.id,n.layer,n.neuron);
        return [...r.positive.slice(0,5),...r.negative.slice(0,5)].map(t=>visible(t.text));
    }''')
    assert card.locator('tbody tr td:first-child').all_text_contents() == expected
    print('PASS: hover Top5 matches J-Lens and preserves selection', flush=True)
    box = card.bounding_box()
    assert box['x'] >= 0 and box['x'] + box['width'] <= 1440
    assert box['y'] >= 0 and box['y'] + box['height'] <= 1000
    page.screenshot(path='results/ui/graph-jlens-preview.png')
    # Hover closes on exit; keyboard focus also opens it, Escape closes it.
    page.mouse.move(0, 0)
    card.wait_for(state='hidden')
    node.focus()
    card.wait_for(state='visible')
    page.keyboard.press('Escape')
    card.wait_for(state='hidden')
    # Clicking preserves the preview through graph redraw and pointer exit.
    node.click()
    page.wait_for_function('(id)=>selectedGraphNode()===id', arg=node_id)
    page.wait_for_function('graphLens.mode==="selected" && !graphLensCard.hidden')
    page.mouse.move(0, 0)
    page.wait_for_timeout(300)
    assert card.is_visible()
    page.click('.graph-lens-close')
    card.wait_for(state='hidden')
    print('PASS: focus, Escape, click persistence and close', flush=True)
    # A delayed reply for an old neuron must never replace the current preview.
    page.evaluate('''() => {
        window.originalFetchNeuronLens=fetchNeuronLens;
        window.releaseOldLens=null;
        fetchNeuronLens=(id,l,n)=>new Promise(resolve=>{
            window.releaseOldLens=()=>resolve({positive:[{text:'STALE',cosine:1}],negative:[]});
        });
    }''')
    page.locator('.graph-node').first.focus()
    page.wait_for_function('window.releaseOldLens!==null')
    page.evaluate('() => { fetchNeuronLens=window.originalFetchNeuronLens; }')
    page.locator('.graph-node').last.focus()
    page.wait_for_selector('#graphLensPreview tbody tr', timeout=240000)
    page.evaluate('window.releaseOldLens()')
    page.wait_for_timeout(100)
    assert 'STALE' not in card.inner_text()
    assert card.locator('tbody tr').count() == 10
    print('PASS: stale reply ignored', flush=True)
    # At a narrow viewport, preview the first visible node without page overflow.
    page.keyboard.press('Escape')
    page.set_viewport_size({'width':390, 'height':844})
    page.wait_for_timeout(300)
    node = page.locator('.graph-node').first
    node.hover()
    page.wait_for_selector('#graphLensPreview tbody tr', timeout=240000)
    box = card.bounding_box()
    assert box['x'] >= 0 and box['x'] + box['width'] <= 390
    assert box['y'] >= 0 and box['y'] + box['height'] <= 844
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
    page.keyboard.press('Escape')
    assert not errors, errors
    browser.close()

Path('results/ui/graph-jlens-browser-verification.json').write_text(json.dumps({
    'page_errors':errors, 'signed_top5':True, 'hover_preserves_selection':True,
    'keyboard_focus':True, 'click_persists':True, 'stale_reply_ignored':True,
    'mobile_overflow':False,
}, indent=2))
print('PASS: graph J-Lens Top5, hover, focus, click, dismissal, stale reply and mobile layout')
