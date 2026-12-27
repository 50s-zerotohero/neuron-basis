/* Baseline A/B comparison. All deltas are B minus A; never an ablation view. */
const C={data:null,view:'both',column:0,selected:null,busy:false,request:0,cellRequest:0,neuronRequest:0,rankingRequest:0,cell:null,catalog:null,catalogPole:1,catalogRequest:0};
const comparePanel=$('inputComparePanel');
comparePanel.innerHTML=`
<section class="panel compare-form-panel"><form id="compareForm">
 <div class="compare-inputs"><label><span class="compare-tag a">A</span><input id="comparePromptA" value="The capital of Japan is" required maxlength="1000" aria-label="入力文A"></label><label><span class="compare-tag b">B</span><input id="comparePromptB" value="The capital of France is" required maxlength="1000" aria-label="入力文B"></label></div>
 <div class="compare-controls"><label>評価対象<select id="compareTargetMode"><option value="separate" selected>それぞれの続きを評価</option><option value="common">同じ続きを評価</option></select></label><label><span id="compareTargetALabel">Aの続き</span><input id="compareTargetA" value=" Tokyo" required maxlength="200"></label><label id="compareTargetBField">Bの続き<input id="compareTargetB" value=" Paris" required maxlength="200"></label><button type="submit" class="primary" id="runCompare">2文を比較</button><a id="compareExport" hidden>JSON保存</a></div>
</form><p id="compareStatus" class="caption" role="status" aria-live="polite">AとBを入力して「2文を比較」を押してください。先頭の空白を含めて続きを評価します。</p></section>
<div id="compareResults" hidden>
 <div id="compareScope" class="compare-scope"></div><div id="comparePredictions" class="compare-predictions"></div>
 <section class="panel compare-main-panel"><div class="section-heading"><h2>入力A / B · ニューロンと推定経路</h2><button type="button" id="rebuildCompareGraph" class="secondary">経路を再計算</button><div class="view-tabs" role="group" aria-label="入力比較の表示"><button type="button" data-compare-view="both" class="active">並べて</button><button type="button" data-compare-view="a">A</button><button type="button" data-compare-view="b">B</button><button type="button" data-compare-view="delta">差分 B − A</button></div></div>
 <div id="compareGraphSettings" class="compare-graph-settings">
  <label>選抜モード<select id="compareSelectionMode"><option value="threshold" selected>スコア比優先（手動）</option><option value="count">表示数優先（自動）</option></select></label>
  <label>重要度の範囲<select id="comparePreset"><option value="high">高のみ</option><option value="medium" selected>中以上</option><option value="low">低も含める</option><option value="tiny">微小も含める</option><option value="custom">カスタム</option><option value="auto" disabled>自動調整</option></select></label>
  <label>表示する層<select id="compareLayers"><option value="6">代表6層</option><option value="12">12層</option><option value="36" selected>全36層</option><option value="custom">個別に選択</option></select></label>
  <details id="compareLayerPicker"><summary>層を個別選択</summary><div class="compare-layer-options"><div class="layer-actions"><button type="button" id="compareSelectAllLayers" class="secondary">全選択</button><button type="button" id="compareClearLayers" class="secondary">選択解除</button></div><div id="compareLayerChecks"></div></div></details>
  <label>選抜指標<select id="compareMetric"><option value="contribution">|推定寄与度|</option><option value="activation">|Activation|</option></select></label>
  <label class="compare-slider">最低スコア比<input id="compareThreshold" type="range" min="0" max="100" step="1" value="10"><output id="compareThresholdValue" for="compareThreshold">10%</output></label>
  <label class="compare-slider"><span id="compareBudgetLabel">描画上限</span><input id="compareBudget" type="range" min="1" max="128" step="1" value="32"><output id="compareBudgetValue" for="compareBudget">32</output></label>
  <label class="inline-control"><input type="checkbox" id="compareHideEmpty" checked>候補なしの層を省略</label><span id="compareSettingsSummary"></span><span id="compareSettingsState" class="pending">未計算</span>
 </div>
 <p id="compareSelectionHint" class="caption" role="status" aria-live="polite"></p>
 <div class="compare-controls compare-display-controls"><label>表示値<select id="compareDisplayMetric"><option value="activation">Activation</option><option value="contribution">推定寄与度</option></select></label><label>線の選抜<select id="compareEdgeMode"><option value="individual">各入力で重要な線</option><option value="shared">A/B共通の線集合</option></select></label><label>対応位置<select id="comparePosition"></select></label><label>円の大きさ<select id="compareNodeSize"><option value="display">表示値に連動</option><option value="contribution">推定寄与度</option><option value="activation">Activation</option></select></label><label class="inline-control"><input type="checkbox" id="compareGraphFocus">選択ノードの経路を強調</label><label class="compare-slider">拡大<input id="compareZoom" type="range" min="60" max="160" step="10" value="100"><output id="compareZoomValue" for="compareZoom">100%</output></label><span class="caption">A/B: 青緑＋ / 赤− · 差分: 青＋ / 橙− · 同じ配置・尺度</span></div>
 <div id="compareOverview" class="compare-pair"></div><p id="compareGraphSummary" class="caption"></p><div id="compareGraphs" class="compare-pair"></div>
 <p class="caption">ノードは対応位置・層・ニューロン番号の組です。線は途中の計算を含む総微分からの推定で、直接の接続や加算可能な寄与分解ではありません。ノードに重ねるとJ-Lens ±Top5、選択するとA/Bの値を表示します。円の大きさは選択した指標、数値と色は表示値、線と出力箱は各文の評価する続きに対応します。線の選抜は各行き先の絶対値上位2本です。「Aのみ／Bのみ」は選抜上の違いで、もう一方に影響がないことを意味しません。</p>
 </section>
 <div class="compare-detail-layout"><section class="panel"><div class="section-heading"><h2>全ニューロンから差を探す</h2><select id="compareRankOrder" aria-label="ニューロンの比較順"><option value="activation_delta">|ΔActivation|</option><option value="contribution_delta">|Δ推定寄与度|</option><option value="activation">A/B最大 |Activation|</option><option value="contribution">A/B最大 |推定寄与度|</option></select></div><p class="caption">対応位置の全36層・350,208ニューロンから上位80件。経路図の描画上限とは独立です。</p><div class="compare-rank-scroll"><table><thead><tr><th>ニューロン</th><th>A</th><th>B</th><th>Δ B−A</th></tr></thead><tbody id="compareRanking"></tbody></table></div></section><section class="panel"><h2 id="compareNeuronTitle">ニューロンを選択</h2><div id="compareNeuronDetail" class="caption">グラフまたは表から選択してください。</div><div id="compareNeuronLens"></div><div id="compareCatalog" class="catalog" role="region" aria-label="Neuron Lens 外部カタログ" aria-live="polite"><p class="caption">ニューロンを選択すると外部カタログを表示します。</p></div></section></div>
 <section class="panel"><div class="section-heading"><h2>J-Lens · 残差ストリームの比較</h2><span class="caption">全36層 × 対応トークン位置</span></div><p class="caption">各セルにJ-Lensの語彙Top1を表示。背景の濃さはA/Bの残差距離です。差分ではA→Bと実際の残差ベクトルのコサイン距離を表示します。セルを選ぶと、共通語彙の読み出し値をA/Bで比較できます。</p><div class="compare-residual-layout"><div id="compareResiduals" class="compare-residual-scroll"></div><div id="compareResidualDetail"><p class="caption">セルを選択してください。</p></div></div><p class="caption">中間層のlens softmaxは診断用の読み出し分布です。最終層は通常予測との一致を両文で検証します。残差の距離は0が同方向、2が逆方向です。未対応の位置の差分は計算しません。</p></section>
 <details class="panel compare-method"><summary>対応付け・差分・保存について</summary><p>同一トークンIDの共通列を優先して整列し、置換部分は順に対応付けます。JapanとFranceのような置換は意味が等しいことを保証する対応ではありません。余分なトークンは未対応として残します。経路図は両文に位置がある候補だけを測定し、未対応の入力からの線は片側のみ表示します。</p><p>ニューロンの出力方向はモデル重みによって固定されるため、J-Lensの±Top5自体はA/B共通です。入力によって変わるActivation、推定寄与度、残差ストリームと分けて表示します。2文の比較は通常時同士で、無効化前後の比較とは独立です。</p><p>比較結果と閲覧した残差セルはJSONに保存されます。モデルを追加でロードせず、A/Bの活性・勾配・残差をCPUに保持します。メモリ内の比較履歴は直近2件です。</p></details>
</div>`;

function setInputMode(mode){
    document.body.classList.toggle('compare-mode',mode==='compare');comparePanel.hidden=mode!=='compare';
    document.querySelectorAll('[data-input-mode]').forEach(b=>{b.classList.toggle('active',b.dataset.inputMode===mode);b.setAttribute('aria-pressed',String(b.dataset.inputMode===mode))});
    if(typeof hideGraphLens==='function')hideGraphLens();
    window.hideComparePreview?.();
}
document.querySelectorAll('[data-input-mode]').forEach(b=>b.onclick=()=>setInputMode(b.dataset.inputMode));
if(new URLSearchParams(location.search).get('mode')==='compare')setInputMode('compare');
function compareNotice(text,error=false){$('compareStatus').textContent=text;$('compareStatus').classList.toggle('neg',error)}
function compareBusy(value){C.busy=value;$('compareForm').querySelectorAll('input,select,button').forEach(el=>el.disabled=value);$('runCompare').textContent=value?'解析・経路・残差を計算中…':'2文を比較';window.syncCompareControls?.()}
function compareToken(side,column){const p=C.data.alignment[column]?.[side];return p==null?'未対応':visible(C.data[side].tokens[p].text)}
function compareColumnLabel(column){return `#${column} A:${compareToken('a',column)} / B:${compareToken('b',column)}`}
function compareNum(value,digits=3){return value==null?'—':fmt(value,digits)}
function comparePP(value){return value==null?'—':(value>=0?'+':'')+(value*100).toFixed(3)+' pp'}
function compareColor(value,delta=C.view==='delta'){return value>=0?(delta?'#256fbb':'#087f79'):(delta?'#b76b24':'#bd4a54')}
function comparisonLayers(){return [...document.querySelectorAll('.compare-layer-check:checked')].map(el=>Number(el.value))}
function compareInputValues(){return {prompt_a:$('comparePromptA').value,prompt_b:$('comparePromptB').value,target_a:$('compareTargetA').value,target_b:$('compareTargetMode').value==='common'?$('compareTargetA').value:$('compareTargetB').value}}
function compareInputsDirty(){if(!C.data)return false;const v=compareInputValues();return v.prompt_a!==C.data.a.prompt||v.prompt_b!==C.data.b.prompt||v.target_a!==C.data.a.target||v.target_b!==C.data.b.target}
function compareFormBody(){return {...compareInputValues(),...readCompareGraphSettings()}}
function targetModeChanged(){const separate=$('compareTargetMode').value==='separate';$('compareTargetBField').hidden=!separate;$('compareTargetALabel').textContent=separate?'Aの続き':'共通の続き'}
$('compareTargetMode').onchange=targetModeChanged;
$('compareForm').addEventListener('input',()=>{if(C.data)compareNotice(compareInputsDirty()?'入力を変更しました。表示は前回の比較です。「2文を比較」で更新してください。':'解析済みの入力に戻しました。経路の表示条件を変更できます。');window.syncCompareControls?.()});
async function runInputComparison(graphOnly=false){
    if(C.busy)return;
    if(graphOnly&&(!C.data||compareInputsDirty())){compareNotice('入力を変更しています。「2文を比較」で入力も更新してください。',true);return}
    let body;try{body=compareFormBody();if(!body.layers.length)throw Error('表示する層を1つ以上選んでください。')}catch(e){compareNotice(e.message,true);return}
    const request=++C.request;
    compareBusy(true);compareNotice(graphOnly?'保持中のA/B解析を使い、変更した条件で推定経路を再計算しています。':'同じモデルで指定した続きをA/Bそれぞれ評価し、共通候補の経路と全層のJ-Lens残差を計算しています。');
    try{const data=await api('/api/compare',body);if(request!==C.request)return;applyComparison(data);compareNotice(`比較完了 · ${data.elapsed_seconds}秒 · 差分は B − A · 最終層と通常予測の一致を両文で確認済み`)}catch(e){compareNotice(e.message,true)}finally{if(request===C.request)compareBusy(false)}
}
$('compareForm').onsubmit=event=>{event.preventDefault();runInputComparison(false)};
$('rebuildCompareGraph').onclick=()=>runInputComparison(true);
function applyComparison(data){
    window.hideComparePreview?.();C.scroll=null;
    C.cellRequest++;C.neuronRequest++;C.rankingRequest++;C.catalogRequest++;C.catalog=null;C.data=data;C.selected=null;C.cell=null;window.setCompareGraphSettings?.(data.selection);
    $('compareCatalog').textContent='ニューロンを選択すると外部カタログを表示します。';
    const paired=data.alignment.filter(c=>c.a!=null&&c.b!=null);C.column=(paired.at(-1)||data.alignment.at(-1)).column;
    $('compareResults').hidden=false;$('compareExport').hidden=false;$('compareExport').href='/api/compare/export/'+data.id;
    $('compareScope').textContent=data.same_target?`共通の評価対象「${visible(data.a.target)}」に対する比較 · 通常時のAとB · 差分は B − A`:`評価対象が異なります：A「${visible(data.a.target)}」 / B「${visible(data.b.target)}」。寄与・経路の差には目的関数の違いも含まれます。Activationと残差は文ごとの状態です。`;
    $('compareScope').classList.toggle('mixed-targets',!data.same_target);
    $('comparePredictions').innerHTML=['a','b'].map(side=>{const s=data[side],p=s.baseline;return `<div class="panel compare-prediction"><div class="section-heading"><strong><span class="compare-tag ${side}">${side.toUpperCase()}</span> ${esc(s.prompt)}</strong><span>${s.tokens.length} tokens</span></div><div class="compare-prediction-main">次トークンTop1 <strong>${esc(visible(p.top_tokens[0].text))}</strong> <span>${pct(p.top_tokens[0].probability)}</span></div><p class="caption">評価する続き ${esc(visible(s.target))} · P ${pct(p.probability)} · log P ${fmt(p.log_probability)} · ${p.top_tokens.slice(1,3).map(t=>`${esc(visible(t.text))} ${pct(t.probability)}`).join(' / ')}</p></div>`}).join('');
    $('comparePosition').innerHTML=data.alignment.map(c=>`<option value="${c.column}">${esc(compareColumnLabel(c.column))}</option>`).join('');$('comparePosition').value=C.column;
    renderCompareVisuals();loadCompareRanking();readCompareCell(35,C.column);
}
function compareSides(){return C.view==='both'?['a','b']:[C.view]}
function renderCompareVisuals(){if(!C.data)return;document.querySelectorAll('[data-compare-view]').forEach(b=>b.classList.toggle('active',b.dataset.compareView===C.view));renderCompareOverview();renderCompareGraphs();renderCompareResiduals()}
function renderCompareOverview(){
    const d=C.data,metric=$('compareDisplayMetric').value,field=metric==='activation'?'layer_token_activation_rms':'layer_token_importance';
    const both=[d.graph.a[field].flat(),d.graph.b[field].flat()].flat();let max=Math.max(...both.map(Math.abs),1e-20);
    if(C.view==='delta')max=Math.max(...d.alignment.flatMap(c=>c.a==null||c.b==null?[]:Array.from({length:36},(_,l)=>Math.abs(d.graph.b[field][l][c.b]-d.graph.a[field][l][c.a]))),1e-20);
    $('compareOverview').innerHTML=compareSides().map(side=>{let svg=`<svg viewBox="0 0 760 ${28+d.alignment.length*16}" style="min-width:650px;width:100%" aria-label="${side} 全36層の概観">`;for(let l=0;l<36;l++)svg+=`<text x="${76+l*18.6}" y="12" font-size="9" fill="#677987">${l}</text>`;
        d.alignment.forEach(c=>{svg+=`<text x="65" y="${27+c.column*16}" text-anchor="end" font-size="9" fill="#677987">#${c.column}</text>`;for(let l=0;l<36;l++){const av=c.a==null?null:d.graph.a[field][l][c.a],bv=c.b==null?null:d.graph.b[field][l][c.b];const value=side==='delta'?(av==null||bv==null?null:bv-av):side==='a'?av:bv;svg+=`<rect class="compare-overview-cell" data-layer="${l}" data-column="${c.column}" x="${74+l*18.6}" y="${17+c.column*16}" width="16" height="12" rx="2" fill="${value==null?'#e7e9ec':compareColor(value,side==='delta')}" fill-opacity="${value==null?1:.08+.92*Math.sqrt(Math.abs(value)/max)}"><title>L${l} / ${esc(compareColumnLabel(c.column))}: ${value==null?'未対応':fmt(value,5)}</title></rect>`}});
        return `<div class="compare-overview-box"><strong>${side==='delta'?'差分 B − A':side.toUpperCase()} · ${metric==='activation'?'Activation RMS':'|推定寄与| 合計'}</strong><div class="scroll-plot">${svg}</svg></div></div>`}).join('');
    $('compareOverview').querySelectorAll('[data-column]').forEach(el=>el.onclick=()=>{setCompareColumn(+el.dataset.column);readCompareCell(+el.dataset.layer,+el.dataset.column)});
}
function compareVisibleEdges(){
    const a=C.data.graph.a.edges,b=C.data.graph.b.edges,key=e=>`${e.source}>${e.target}`;
    const strongest=edges=>{const keys=new Set(),groups=new Map();for(const e of edges){if(!groups.has(e.target))groups.set(e.target,[]);groups.get(e.target).push(e)}for(const group of groups.values())group.filter(e=>Math.abs(e.score)>1e-10).sort((x,y)=>Math.abs(y.score)-Math.abs(x.score)).slice(0,2).forEach(e=>keys.add(key(e)));return keys};
    const selectedA=strongest(a),selectedB=strongest(b),keys=new Set([...selectedA,...selectedB]);
    const shared=$('compareEdgeMode').value==='shared';
    if(shared&&C.selected)for(const e of [...a,...b])if(e.source===C.selected||e.target===C.selected)keys.add(key(e));
    const am=new Map(a.map(e=>[key(e),e])),bm=new Map(b.map(e=>[key(e),e]));
    return [...keys].map(k=>({a:am.get(k),b:bm.get(k),id:k,
        visible_a:shared?am.has(k):selectedA.has(k),visible_b:shared?bm.has(k):selectedB.has(k),
        strongest_a:selectedA.has(k),strongest_b:selectedB.has(k)}));
}
function renderCompareGraphs(){
    const previousPlot=$('compareGraphs').querySelector('.compare-graph-scroll');
    if(previousPlot)C.scroll={left:previousPlot.scrollLeft,top:previousPlot.scrollTop};
    const d=C.data,metric=$('compareDisplayMetric').value,na=new Map(d.graph.a.nodes.map(n=>[n.id,n])),nb=new Map(d.graph.b.nodes.map(n=>[n.id,n]));
    const nodes=d.graph.a.nodes,layers=$('compareHideEmpty').checked?d.selection.layers.filter(l=>nodes.some(n=>n.layer===l)):d.selection.layers;
    const step=165,width=Math.max(750,(layers.length+1)*step+140),count=Math.max(1,...layers.map(l=>nodes.filter(n=>n.layer===l).length));
    const height=Math.max(260,Math.min(1200,count*44+65),d.alignment.length*34+65),coords=new Map();
    const y=(i,n)=>n===1?height/2:52+i*(height-92)/(n-1);
    d.alignment.forEach((c,i)=>coords.set('input:'+c.column,{x:58,y:y(i,d.alignment.length)}));
    layers.forEach((l,i)=>{const col=nodes.filter(n=>n.layer===l);col.forEach((n,j)=>coords.set(n.id,{x:step*(i+1)+12,y:y(j,col.length)}))});coords.set('output',{x:width-64,y:y(d.alignment.length-1,d.alignment.length)});
    const sizeMetric=$('compareNodeSize').value==='display'?metric:$('compareNodeSize').value;
    const edges=compareVisibleEdges(),values=nodes.flatMap(n=>[na.get(n.id)[sizeMetric],nb.get(n.id)[sizeMetric]]),max=Math.max(...values.map(Math.abs),1e-20),maxDelta=Math.max(...nodes.map(n=>Math.abs(nb.get(n.id)[sizeMetric]-na.get(n.id)[sizeMetric])),1e-20);
    const zoom=Number($('compareZoom').value)/100,focus=$('compareGraphFocus').checked&&nodes.some(n=>n.id===C.selected);
    const edgeMax=Math.max(...edges.flatMap(p=>[Math.abs(p.a?.score||0),Math.abs(p.b?.score||0)]),1e-20),edgeDeltaMax=Math.max(...edges.map(p=>p.a&&p.b?Math.abs(p.b.score-p.a.score):0),1e-20);
    const onlyA=edges.filter(e=>e.strongest_a&&!e.strongest_b).length,onlyB=edges.filter(e=>e.strongest_b&&!e.strongest_a).length,common=edges.filter(e=>e.strongest_a&&e.strongest_b).length;
    const automatic=d.selection.selection_mode==='count',cutoff=d.selection.effective_min_importance??(automatic?null:d.selection.min_importance);
    const selectionText=automatic?`表示数優先 · 目標${d.selection.max_nodes} / 表示${nodes.length} · 自動スコア比 ${compareThresholdLabel(cutoff)}${d.selection.shortfall_count?' · 非ゼロ候補不足 '+d.selection.shortfall_count+'個':''}`:`選抜 ${d.selection.metric==='activation'?'|Activation|':'|推定寄与|'} 各文最大比 ${compareThresholdLabel(cutoff)}以上`;
    $('compareGraphSummary').textContent=`${d.selection.layers.length}層 · ${selectionText} · 共通配置 ${nodes.length}ノード / 条件一致 ${d.selection.eligible_count}件${d.selection.truncated_count?' · 上限で '+d.selection.truncated_count+'件省略':''} · 強い線: 共通 ${common} / Aのみ ${onlyA} / Bのみ ${onlyB} · 未対応 ${d.selection.unmatched_columns}列 · 同じノード配置は同じ経路を意味しません`;
    $('compareGraphs').innerHTML=compareSides().map(side=>{
        const connected=focus?connectedNodes(edges.filter(p=>side==='delta'?p.a&&p.b:p['visible_'+side]).map(p=>({before:p.a||p.b})),C.selected):null;
        let svg=`<svg viewBox="0 0 ${width} ${height}" style="width:${width*zoom}px;height:${height*zoom}px" aria-label="入力比較 ${side} の推定経路"><defs><marker id="compareEdgeHead${side}" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto"><path d="M 0 0 L 6 3 L 0 6 z" fill="context-stroke"/></marker></defs><text x="15" y="24" class="graph-col-title">INPUT</text>`;
        layers.forEach((l,i)=>{const x=step*(i+1)+12;svg+=`<rect x="${x-25}" y="40" width="148" height="${height-50}" rx="7" fill="${i%2?'#f3f6f8':'#f8fafb'}"/><text x="${x}" y="24" class="graph-col-title">L${l}</text>`});
        for(const pair of edges){const e=pair.a||pair.b,src=coords.get(e.source),dst=coords.get(e.target);if(!src||!dst)continue;
            if(side!=='delta'&&!pair['visible_'+side])continue;
            const value=side==='delta'?(pair.a&&pair.b?pair.b.score-pair.a.score:null):pair[side]?.score;
            if(value==null)continue;const sx=src.x+(e.kind==='input'?50:12),dx=dst.x-(e.kind==='output'?24:10),mid=(sx+dx)/2;
            svg+=`<path class="compare-edge" data-source="${esc(e.source)}" data-target="${esc(e.target)}" d="M ${sx} ${src.y} C ${mid} ${src.y}, ${mid} ${dst.y}, ${dx} ${dst.y}" fill="none" stroke="${compareColor(value,side==='delta')}" stroke-width="${.7+3*Math.sqrt(Math.min(1,Math.abs(value)/(side==='delta'?edgeDeltaMax:edgeMax)))}" opacity="${focus&&(!connected.has(e.source)||!connected.has(e.target))?.06:Math.abs(value)<1e-10?.1:.55}" stroke-dasharray="5 3" marker-end="url(#compareEdgeHead${side})"><title>A ${pair.a?fmt(pair.a.score,6):'未対応'} / B ${pair.b?fmt(pair.b.score,6):'未対応'} / Δ ${pair.a&&pair.b?signed(pair.b.score-pair.a.score):'未対応'}</title></path>`;
        }
        d.alignment.forEach(c=>{const p=coords.get('input:'+c.column),text=side==='delta'?compareToken('a',c.column)+' → '+compareToken('b',c.column):compareToken(side,c.column);svg+=`<g><rect x="8" y="${p.y-16}" width="104" height="32" rx="6" fill="white" stroke="${c.kind==='equal'?'#d5e0e7':'#bea8d7'}"/><text x="16" y="${p.y-2}" font-size="11">${esc(text.slice(0,17))}</text><text x="16" y="${p.y+11}" font-size="9" fill="#778995">対応 #${c.column}</text><title>${esc(text)}</title></g>`});
        nodes.forEach(n=>{const a=na.get(n.id),b=nb.get(n.id),value=side==='delta'?b[metric]-a[metric]:(side==='a'?a:b)[metric],sizeValue=side==='delta'?b[sizeMetric]-a[sizeMetric]:(side==='a'?a:b)[sizeMetric],p=coords.get(n.id),r=5+12*Math.sqrt(Math.abs(sizeValue)/(side==='delta'?maxDelta:max));
            svg+=`<g class="compare-graph-node ${C.selected===n.id?'selected':''}" data-compare-node="${esc(n.id)}" tabindex="0" role="button" aria-label="L${n.layer} n${n.neuron} 対応位置${n.position}" opacity="${focus&&!connected.has(n.id)?.15:1}"><rect x="${p.x-22}" y="${p.y-18}" width="145" height="36" fill="transparent" pointer-events="all"/>${C.selected===n.id?`<circle cx="${p.x}" cy="${p.y}" r="${r+4}" fill="none" stroke="#20394b" stroke-width="2"/>`:''}<circle cx="${p.x}" cy="${p.y}" r="${r}" fill="${compareColor(value,side==='delta')}" fill-opacity=".15" stroke="${compareColor(value,side==='delta')}" stroke-width="2"/><text x="${p.x+23}" y="${p.y-3}" font-size="11" font-weight="600" fill="#203548">n${n.neuron} · #${n.position}</text><text x="${p.x+23}" y="${p.y+11}" font-size="10" fill="${compareColor(value,side==='delta')}">${side==='delta'?'Δ ':''}${signed(value)}</text><title>A ${metric}: ${fmt(a[metric],5)} / B: ${fmt(b[metric],5)} / Δ: ${signed(b[metric]-a[metric])}</title></g>`;
        });
        const out=coords.get('output'),pred=side==='delta'?null:d[side].baseline;
        svg+=`<g class="compare-output"><rect x="${out.x-28}" y="${out.y-24}" width="92" height="50" rx="7" fill="#e5f4f1" stroke="#8ec8bf"/><text x="${out.x+17}" y="${out.y-5}" text-anchor="middle" font-size="12">${side==='delta'?'Δ log P':esc(visible(d[side].target).slice(0,10))}</text><text x="${out.x+17}" y="${out.y+14}" text-anchor="middle" font-size="11">${side==='delta'?signed(d.b.baseline.log_probability-d.a.baseline.log_probability):pct(pred.probability)}</text><title>評価する続きの確率。線は同じ評価対象のlog Pへの影響推定。</title></g></svg>`;
        return `<div class="compare-graph-box" data-side="${side}"><strong>${side==='delta'?'差分 B − A':side.toUpperCase()+' · '+esc(d[side].prompt)}</strong><div class="compare-graph-scroll">${svg}</div></div>`;
    }).join('');
    let syncing=false;const plots=[...$('compareGraphs').querySelectorAll('.compare-graph-scroll')];plots.forEach(plot=>plot.onscroll=()=>{if(syncing)return;syncing=true;plots.filter(p=>p!==plot).forEach(p=>{p.scrollLeft=plot.scrollLeft;p.scrollTop=plot.scrollTop});requestAnimationFrame(()=>syncing=false)});
    if(C.scroll)plots.forEach(plot=>{plot.scrollLeft=C.scroll.left;plot.scrollTop=C.scroll.top});
    $('compareGraphs').querySelectorAll('[data-compare-node]').forEach(el=>{el.onclick=()=>{const node=nodes.find(n=>n.id===el.dataset.compareNode);setCompareColumn(node.position,false);selectCompareNeuron(node.layer,node.neuron,node.position);readCompareCell(node.layer,node.position)};el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();el.click()}}});
    window.repositionComparePreview?.();
    window.syncCompareControls?.();
}
function setCompareColumn(column,syncNeuron=true){C.column=column;$('comparePosition').value=column;loadCompareRanking();if(syncNeuron&&C.selected){const m=C.selected.match(/^L(\d+):n(\d+):/);if(m)selectCompareNeuron(+m[1],+m[2],column)}}
async function loadCompareRanking(){
    if(!C.data)return;const request=++C.rankingRequest,id=C.data.id,order=$('compareRankOrder').value;
    try{const result=await api('/api/compare/ranking?'+new URLSearchParams({comparison_id:id,column:C.column,order}));if(request!==C.rankingRequest||C.data.id!==id)return;
        const metric=order.startsWith('contribution')?'contribution':'activation';$('compareRanking').innerHTML=result.rows.length?result.rows.map(r=>`<tr tabindex="0" data-layer="${r.layer}" data-neuron="${r.neuron}"><td>L${r.layer} / n${r.neuron}</td><td>${compareNum(r.a?.[metric])}</td><td>${compareNum(r.b?.[metric])}</td><td style="color:${compareColor(r.delta?.[metric]??0,true)}">${r.delta?signed(r.delta[metric]):'—'}</td></tr>`).join(''):`<tr><td colspan="4">${esc(result.note||'候補がありません。')}</td></tr>`;
        $('compareRanking').querySelectorAll('[data-neuron]').forEach(el=>{el.onclick=()=>selectCompareNeuron(+el.dataset.layer,+el.dataset.neuron,C.column);el.onkeydown=e=>{if(e.key==='Enter'){el.click()}}});
        if(!C.selected&&result.rows.length){const r=result.rows[0];selectCompareNeuron(r.layer,r.neuron,C.column)}
    }catch(e){if(request===C.rankingRequest)$('compareRanking').innerHTML=`<tr><td colspan="4">${esc(e.message)}</td></tr>`}
}
async function selectCompareNeuron(layer,neuron,column){
    if(!C.data)return;const request=++C.neuronRequest,id=C.data.id;C.selected=nodeKey(layer,neuron,column);
    $('compareNeuronTitle').textContent=`L${layer} / n${neuron} · 対応 #${column}`;$('compareNeuronDetail').textContent='A/Bの活性を取得中…';$('compareNeuronLens').textContent='J-Lensを読み出し中…';renderCompareGraphs();
    C.catalog=null;C.catalogPole=1;loadCompareCatalog(layer,neuron);
    try{const data=await api('/api/compare/neuron?'+new URLSearchParams({comparison_id:id,layer,neuron,column}));if(request!==C.neuronRequest||C.data.id!==id)return;
        const row=data.series[column];$('compareNeuronDetail').innerHTML=`<p class="caption">${esc(compareColumnLabel(column))} · 通常時同士の比較</p><table><thead><tr><th>指標</th><th>A</th><th>B</th><th>Δ B−A</th></tr></thead><tbody>${['activation','contribution'].map(metric=>`<tr><th>${metric==='activation'?'Activation':'推定寄与度'}</th><td>${compareNum(row.a?.[metric],4)}</td><td>${compareNum(row.b?.[metric],4)}</td><td>${row.a&&row.b?signed(row.b[metric]-row.a[metric]):'—'}</td></tr>`).join('')}</tbody></table><details><summary>入力位置ごとのActivation</summary><table><thead><tr><th>対応位置</th><th>A</th><th>B</th></tr></thead><tbody>${data.series.map(r=>`<tr><td>#${r.column}</td><td>${compareNum(r.a?.activation)}</td><td>${compareNum(r.b?.activation)}</td></tr>`).join('')}</tbody></table></details>`;
        const lens=await fetchNeuronLens(C.data.a.id,layer,neuron);if(request!==C.neuronRequest||C.data.id!==id)return;
        $('compareNeuronLens').innerHTML=`<h3>J-Lens · A/B共通の出力方向</h3><div class="jlens-poles"><div><h3>＋ Top5</h3>${lensTable(lens.positive.slice(0,5),'cosine')}</div><div><h3>− Top5</h3>${lensTable(lens.negative.slice(0,5),'cosine')}</div></div><p class="caption">固定の出力方向とのコサイン類似度。入力で変わる活性・寄与度とは別の値です。</p>`;
    }catch(e){if(request===C.neuronRequest)$('compareNeuronLens').textContent=e.message}
}
function renderCompareCatalog(){
    const c=C.catalog;if(!c)return;
    renderNeuronCatalog($('compareCatalog'),c,C.catalogPole,pole=>{C.catalogPole=pole;renderCompareCatalog()},{
        context:'A/B共通の外部資料 · ＋/−は活性の正負に対応します。入力ごとの活性・寄与度は上の表で比較できます。',
        onRetry:()=>loadCompareCatalog(c.layer,c.neuron)
    });
}
async function loadCompareCatalog(layer,neuron){
    const request=++C.catalogRequest,id=C.data?.id,selected=C.selected;
    $('compareCatalog').innerHTML=`<h3>Neuron Lens · 外部カタログ</h3><p class="caption">L${layer} / n${neuron} の説明・R/S-lensを取得中… 初めて見る層は取得に時間がかかる場合があります。</p>`;
    try{
        const catalog=await api('/api/catalog?'+new URLSearchParams({layer,neuron}));
        if(request!==C.catalogRequest||C.data?.id!==id||C.selected!==selected)return;
        C.catalog=catalog;renderCompareCatalog();
    }catch(error){
        if(request===C.catalogRequest&&C.data?.id===id&&C.selected===selected)renderCatalogError($('compareCatalog'),error,()=>loadCompareCatalog(layer,neuron));
    }
}
function renderCompareResiduals(){
    const d=C.data,max=Math.max(...d.residuals.flat().map(c=>c.distance||0),1e-20);
    $('compareResiduals').innerHTML=`<table class="compare-residual-grid" style="min-width:${Math.max(500,d.alignment.length*125+58)}px"><thead><tr><th>層</th>${d.alignment.map(c=>`<th title="${esc(compareColumnLabel(c.column))}" class="${c.kind==='equal'?'':'changed'}">#${c.column}<span>A ${esc(compareToken('a',c.column))}</span><span>B ${esc(compareToken('b',c.column))}</span></th>`).join('')}</tr></thead><tbody>${d.residuals.map((row,l)=>`<tr><th>L${l}</th>${row.map(c=>{const at=c.a?esc(visible(c.a.top.text)):'未対応',bt=c.b?esc(visible(c.b.top.text)):'未対応';let text=C.view==='both'?`<span>A ${at}</span><span>B ${bt}</span>`:C.view==='a'?at:C.view==='b'?bt:`<span>${at} → ${bt}</span><small>距離 ${compareNum(c.distance,4)}</small>`;return `<td><button type="button" data-layer="${l}" data-column="${c.column}" class="${C.cell?.layer===l&&C.cell?.column===c.column?'selected':''}" style="background:rgba(87,72,163,${c.distance==null?.025:.035+.24*Math.sqrt(c.distance/max)})" title="${c.distance==null?'未対応':`残差のコサイン距離 ${fmt(c.distance,6)}`} / L${l}">${text}</button></td>`}).join('')}</tr>`).join('')}</tbody></table>`;
    $('compareResiduals').querySelectorAll('button').forEach(el=>el.onclick=()=>{setCompareColumn(+el.dataset.column);readCompareCell(+el.dataset.layer,+el.dataset.column)});
}
async function readCompareCell(layer,column){
    if(!C.data)return;const request=++C.cellRequest,id=C.data.id;C.cell={layer,column};renderCompareResiduals();$('compareResidualDetail').innerHTML=`<h3>L${layer} / 対応 #${column}</h3><p class="caption">A/Bの語彙分布を取得中…</p>`;
    try{const result=await api('/api/compare/cell?'+new URLSearchParams({comparison_id:id,layer,column}));if(request!==C.cellRequest||C.data.id!==id)return;
        const watch=C.data.watched_tokens.map(t=>{const a=result.watched.a?.find(v=>v.id===t.id),b=result.watched.b?.find(v=>v.id===t.id);return `<tr><td>${esc(visible(t.text))}</td><td>${a?pct(a.probability)+' / #'+a.rank:'—'}</td><td>${b?pct(b.probability)+' / #'+b.rank:'—'}</td></tr>`}).join('');
        $('compareResidualDetail').innerHTML=`<h3>L${layer} / ${esc(compareColumnLabel(column))}</h3><p class="caption">残差距離 ${compareNum(result.residual_distance,5)} · 語彙分布JS ${compareNum(result.js_divergence,5)}<br>残差RMS A ${compareNum(result.a?.rms)} / B ${compareNum(result.b?.rms)}</p><table class="compare-watched"><thead><tr><th>注目トークン</th><th>A 値 / 順位</th><th>B 値 / 順位</th></tr></thead><tbody>${watch}</tbody></table><p class="caption">両文のTop10と注目語の和集合を、同じ語彙上で読み出します。</p><div class="compare-cell-tokens"><table><thead><tr><th>トークン</th><th>A</th><th>B</th><th>Δ B−A</th></tr></thead><tbody>${result.tokens.map(t=>`<tr><td title="token ID ${t.id}">${esc(visible(t.text))}</td><td>${t.a==null?'—':pct(t.a)}</td><td>${t.b==null?'—':pct(t.b)}</td><td style="color:${compareColor(t.delta??0,true)}">${comparePP(t.delta)}</td></tr>`).join('')}</tbody></table></div><p class="caption">${layer===35?'最終層：通常の次トークン予測と一致。':'中間層のlens softmaxは診断用です。'} JSは読み出し分布全体のJensen–Shannon divergence（自然対数）。</p>`;
    }catch(e){if(request===C.cellRequest)$('compareResidualDetail').textContent=e.message}
}
document.querySelectorAll('[data-compare-view]').forEach(b=>b.onclick=()=>{C.view=b.dataset.compareView;renderCompareVisuals()});
$('compareDisplayMetric').onchange=renderCompareVisuals;$('compareHideEmpty').onchange=renderCompareGraphs;
$('compareEdgeMode').onchange=renderCompareGraphs;
$('compareRankOrder').onchange=loadCompareRanking;$('comparePosition').onchange=()=>{setCompareColumn(+$('comparePosition').value);readCompareCell(C.cell?.layer??35,C.column)};
window.addEventListener('DOMContentLoaded',async()=>{try{const data=await api('/api/compare');if(data){$('comparePromptA').value=data.a.prompt;$('comparePromptB').value=data.b.prompt;$('compareTargetA').value=data.a.target;if(!data.same_target)$('compareTargetB').value=data.b.target;$('compareTargetMode').value=data.same_target?'common':'separate';targetModeChanged();applyComparison(data);compareNotice('保存済みのA/B比較を表示しています。')}}catch(e){compareNotice(e.message,true)}});
