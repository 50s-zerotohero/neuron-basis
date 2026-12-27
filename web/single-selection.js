/* Exact layer/neuron/position selections, independent of the focused detail card. */
const MS={analysisId:null,nodes:new Map(),multi:false,operation:null,restoring:false};
function ensureSingleSelection(){if(MS.analysisId!==S.analysis?.id){MS.analysisId=S.analysis?.id;MS.nodes.clear()}}
window.selectedSingleNodes=()=>{ensureSingleSelection();return [...MS.nodes.values()].map(n=>({...n}))};
window.singleNodeIsSelected=(layer,neuron,position)=>MS.analysisId===S.analysis?.id&&MS.nodes.has(nodeKey(layer,neuron,position));
window.isGraphMultiSelect=()=>MS.multi;
window.singleNodePickAction=event=>event?.ctrlKey||event?.metaKey||MS.multi?'toggle':'replace';
function pickSingleNode(node,action){
    ensureSingleSelection();const key=nodeKey(node.layer,node.neuron,node.position);
    if(action==='replace')MS.nodes.clear();
    if(action==='toggle'&&MS.nodes.has(key))MS.nodes.delete(key);
    else{
        if(MS.nodes.size>=128&&!MS.nodes.has(key)){notice('同時に選べるノードは128個までです。',true);return}
        MS.nodes.set(key,{layer:node.layer,neuron:node.neuron,position:node.position});
    }
}
function focusSingleNode(node){
    if(S.busy)return;
    S.position=node.position;$('layerFilter').value=String(node.layer);renderTokens();renderHeatmap();
    selectNeuron(node.layer,node.neuron,{preserveBatch:true});loadRanking();
}
window.pickGraphNode=(node,event)=>{
    if(S.busy)return;pickSingleNode(node,window.singleNodePickAction(event));focusSingleNode(node);
};
function clearSingleSelection(){
    MS.nodes.clear();S.selected=null;S.detailRequest++;S.catalog=null;
    $('neuronTitle').textContent='ニューロンを選択';$('neuronDetail').innerHTML='<p class="caption">グラフまたは一覧から選択してください。</p>';
    $('catalog').innerHTML='';$('catalogLink').hidden=true;$('interventionControls').hidden=true;$('jlensNeuron').hidden=true;
    document.querySelectorAll('#ranking tr.selected').forEach(row=>row.classList.remove('selected'));
    window.dispatchEvent(new CustomEvent('lab:selection',{detail:{preserveBatch:true}}));
}
function updateAblationProgress(){
    const op=MS.operation;if(!op)return;
    const seconds=Math.floor((Date.now()-op.startedAt)/1000);
    const text=op.restoreRequested?`通常時への復帰を予約済み · 計算完了後に戻します（${seconds}秒経過）。`:`処理中 · ${op.count}ノードを同時無効化して経路を計算しています（${seconds}秒経過）。`;
    graphStatus(text);$('interventionViewStatus').textContent=text;
}
async function restoreSingleBaseline(queued=false){
    if(!S.analysis||MS.restoring)return;
    if(MS.operation&&!queued){
        MS.operation.restoreRequested=true;clearSingleSelection();updateAblationProgress();window.syncMultiSelection();
        notice('通常時への復帰を予約しました。実行中の計算が終わると、結果表示を解除します。');return;
    }
    if((S.busy||G.loading)&&!queued)return;
    const id=S.analysis.id;MS.restoring=true;busy(true,'通常時の予測を確認し、無効化後の表示を解除しています…');
    graphStatus('通常時の予測を確認しています…');
    try{
        const result=await api('/api/interventions/reset',{analysis_id:id});
        if(S.analysis?.id!==id)return;
        S.interventionResetAt=result.reset_at;G.comparison=null;clearSingleSelection();setGraphPhase('before');renderHistory();
        graphStatus('通常時に戻しました · 無効化後の表示とノード選択を解除 · 実験履歴は保持しています。');
        notice(`通常時に戻しました · P(${S.analysis.target.trim()}) ${pct(result.prediction.probability)} · 履歴は保存されています。`);
    }catch(e){
        if(queued){setGraphPhase(G.comparison?'after':'before');renderHistory()}
        graphStatus(e.message,true);notice(e.message,true);
    }finally{MS.restoring=false;busy(false)}
}
window.syncMultiSelection=()=>{
    ensureSingleSelection();const nodes=[...MS.nodes.values()],count=nodes.length;
    const blocked=S.busy||G.loading||!!isDirty(),usable=G.graph?.analysis_id===S.analysis?.id;
    const displayed=new Set((G.graph?.baseline.nodes||[]).map(n=>n.id));
    const hidden=nodes.filter(n=>!displayed.has(nodeKey(n.layer,n.neuron,n.position))).length;
    $('graphFocus').disabled=S.busy||G.loading||count===hidden;
    $('graphFocus').title=count===hidden?'図に表示されたノードを選択すると経路を強調できます':'';
    $('graphMultiSelect').checked=MS.multi;$('graphMultiSelect').disabled=S.busy||G.loading;
    $('graphSelectionCount').textContent=`${count}ノード選択${hidden?' · 図に未表示 '+hidden+'個':''}`;
    $('graphClearSelection').disabled=(S.busy&&!MS.operation)||MS.restoring||G.loading||!count;
    $('graphSelectAll').disabled=blocked||!usable||!displayed.size;
    $('graphAblate').disabled=blocked||!usable||!count;
    $('graphAblate').textContent=count>1?`選択した${count}ノードをまとめて無効化`:'選択ノードを無効化して比較';
    const last=S.history[0],hasResult=!!G.comparison||!!(last&&last.created_at>S.interventionResetAt);
    $('graphRestore').disabled=MS.restoring||G.loading||(!MS.operation&&(S.busy||!hasResult))||!!MS.operation?.restoreRequested;
    $('graphRestore').textContent=MS.restoring?'通常時を確認中…':MS.operation?(MS.operation.restoreRequested?'通常時への復帰を予約済み':'完了後に通常時へ戻す'):'通常時に戻す';
    $('graphAblate').setAttribute('aria-busy',String(!!MS.operation));
    if(MS.operation)updateAblationProgress();
    else $('interventionViewStatus').textContent=MS.restoring?'通常時の予測を確認中…':hasResult?'介入後の計算結果を表示中 · モデル自体は復元済み · 「通常時に戻す」で表示を解除できます。':'通常時を表示中 · 実験履歴は下に保存されています。';
    $('graphPickedNodes').innerHTML=nodes.map(n=>`<span class="picked-node"><button type="button" data-focus-node="${nodeKey(n.layer,n.neuron,n.position)}" title="詳細を見る">L${n.layer} / n${n.neuron} · #${n.position}</button><button type="button" data-remove-node="${nodeKey(n.layer,n.neuron,n.position)}" aria-label="L${n.layer} n${n.neuron} 位置${n.position}を選択解除">×</button></span>`).join('');
    $('graphPickedNodes').querySelectorAll('[data-focus-node]').forEach(el=>{el.disabled=S.busy||G.loading;el.onclick=()=>focusSingleNode(MS.nodes.get(el.dataset.focusNode))});
    $('graphPickedNodes').querySelectorAll('[data-remove-node]').forEach(el=>{el.disabled=S.busy||G.loading;el.onclick=()=>{MS.nodes.delete(el.dataset.removeNode);renderGraph();window.syncMultiSelection()}});
    document.querySelectorAll('#ranking tr[data-neuron]').forEach(el=>{const selected=window.singleNodeIsSelected(+el.dataset.layer,+el.dataset.neuron,S.position);el.classList.toggle('batch-selected',selected);el.setAttribute('aria-selected',String(selected))});
    const multi=count>1;
    $('scope').disabled=S.busy||(multi&&S.mode==='ablate');
    $('scope').title=multi?'複数ノードは、それぞれ選択した位置で無効化します':'';
    $('intervene').disabled=blocked||!count||(multi&&(S.mode!=='ablate'||!usable));
    $('intervene').textContent=multi&&S.mode==='ablate'?`選択した${count}ノードをまとめて無効化`:'介入して比較する';
    if(multi)$('modeHelp').textContent=S.mode==='ablate'?'選択した層・ニューロン・入力位置の組を同時に0にし、予測の変化を実測します。':'複数選択時は「無効化」を選んでください。強化・抑制とステアリングは単一選択で実行できます。';
    else $('modeHelp').textContent=S.mode==='ablate'?'選択したニューロンの活性だけを0にします。':S.mode==='scale'?'0.5で半分、2で2倍、負の倍率で符号を反転します。':'＋出力方向を残差ノルムの指定％だけ加算。負の値で逆向き。元のニューロンは残します。';
};
window.ablateSelectedSingleNodes=async()=>{
    const nodes=window.selectedSingleNodes();
    if(!nodes.length||S.busy||G.loading||isDirty()||G.graph?.analysis_id!==S.analysis?.id)return;
    const analysisId=S.analysis.id,settingsPending=JSON.stringify(readGraphSettings())!==JSON.stringify(G.graph.settings);
    const operation=MS.operation={analysisId,count:nodes.length,startedAt:Date.now(),restoreRequested:false};
    busy(true,`${nodes.length}ノードを同時に無効化して、変化と復元を確認しています…`);
    updateAblationProgress();const progressTimer=setInterval(updateAblationProgress,1000);
    try{
        const result=await api('/api/graph/ablate-nodes',{analysis_id:analysisId,graph_id:G.graph.id,nodes});
        if(S.analysis?.id!==analysisId)return;
        G.graph=result.graph;G.comparison=result.comparison;
        if(settingsPending)updateGraphSettings(false);else setGraphSettings(G.graph.settings);
        S.history.unshift(result.comparison.intervention);
        if(!operation.restoreRequested){
            setGraphPhase('after');renderHistory();
            graphStatus(`${nodes.length}ノードの同時無効化結果を表示中 · モデルは復元済み · 「通常時に戻す」で表示を解除できます。`);
            notice(`同時無効化完了 · ${nodes.length}ノード · Δ log P ${signed(result.comparison.intervention.delta_log_probability)} · 元の予測へ復元済み`);
        }
    }catch(e){graphStatus(e.message,true);notice(e.message,true)}finally{
        clearInterval(progressTimer);MS.operation=null;
        if(operation.restoreRequested&&S.analysis?.id===analysisId)await restoreSingleBaseline(true);
        else busy(false);
    }
};
$('graphMultiSelect').onchange=()=>{MS.multi=$('graphMultiSelect').checked;window.syncMultiSelection()};
$('graphClearSelection').onclick=()=>{clearSingleSelection();window.syncMultiSelection()};
$('graphRestore').onclick=()=>restoreSingleBaseline();
$('graphSelectAll').onclick=()=>{
    if(S.busy||G.loading||G.graph?.analysis_id!==S.analysis?.id)return;
    MS.nodes.clear();for(const n of G.graph.baseline.nodes)pickSingleNode(n,'add');renderGraph();window.syncMultiSelection();
};
$('graphAblate').onclick=window.ablateSelectedSingleNodes;
window.addEventListener('lab:selection',event=>{
    ensureSingleSelection();if(!event.detail?.preserveBatch&&S.selected)pickSingleNode({...S.selected,position:S.position},event.detail?.batchAction||(MS.multi?'add':'replace'));
    renderGraph();window.syncMultiSelection();
});
window.addEventListener('lab:analysis',()=>{ensureSingleSelection();window.syncMultiSelection()});
window.syncMultiSelection();
