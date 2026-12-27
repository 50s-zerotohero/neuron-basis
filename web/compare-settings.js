/* Calculation settings stay pending until rebuild; visual controls render immediately. */
let compareManualThreshold=10;
function compareThresholdLabel(ratio){
    if(ratio==null)return '—';
    const value=ratio*100;
    return (value>0&&value<.01?value.toPrecision(3):Number(value.toFixed(2)))+'%';
}
function readCompareGraphSettings(){return {
    layers:comparisonLayers(),metric:$('compareMetric').value,
    min_importance:($('compareSelectionMode').value==='count'?compareManualThreshold:Number($('compareThreshold').value))/100,
    max_nodes:Number($('compareBudget').value),selection_mode:$('compareSelectionMode').value
}}
function appliedCompareSettings(){const s=C.data?.selection;return s?{
    layers:s.layers,metric:s.metric,min_importance:s.min_importance,max_nodes:s.max_nodes,selection_mode:s.selection_mode||'threshold'
}:null}
function compareSettingsValid(){const s=readCompareGraphSettings();return s.layers.length>0&&s.max_nodes>=1&&s.max_nodes<=128&&s.min_importance>=0&&s.min_importance<=1}
window.syncCompareControls=()=>{
    const valid=compareSettingsValid(),blocked=C.busy||S.busy;
    $('runCompare').disabled=blocked||!valid;
    $('rebuildCompareGraph').disabled=blocked||!valid||!C.data||compareInputsDirty();
    document.querySelectorAll('#compareGraphSettings input,#compareGraphSettings select,#compareGraphSettings button,.compare-display-controls input,.compare-display-controls select,[data-compare-view]').forEach(el=>el.disabled=blocked);
    const automatic=$('compareSelectionMode').value==='count';
    $('compareThreshold').disabled=blocked||automatic;$('comparePreset').disabled=blocked||automatic;
    $('compareThreshold').title=automatic?'目標ノード数からスコア比を自動で決めます':'各文の最大スコアに対する最低比率';
    const plotted=C.data?.graph.a.nodes.some(n=>n.id===C.selected);
    $('compareGraphFocus').disabled=blocked||!plotted;
    $('compareGraphFocus').parentElement.title=plotted?'選択ノードにつながる上流・下流の経路を強調':'経路図のノードを選択すると使えます';
};
function updateCompareGraphSettings(changed=true){
    if($('compareSelectionMode').value==='threshold')compareManualThreshold=Number($('compareThreshold').value);
    const s=readCompareGraphSettings(),same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
    const automatic=s.selection_mode==='count',dirty=!same(s,appliedCompareSettings());
    if(automatic){
        const cutoff=!dirty?C.data.selection.effective_min_importance:null;
        $('compareThresholdValue').textContent=dirty?'自動（再計算後）':'自動 '+compareThresholdLabel(cutoff);
        if(!dirty)$('compareThreshold').value=cutoff==null?0:Math.round(cutoff*100);
    }else $('compareThresholdValue').textContent=compareThresholdLabel(s.min_importance);
    $('compareBudgetValue').textContent=s.max_nodes;
    $('compareBudgetLabel').textContent=automatic?'目標ノード数':'描画上限';
    $('comparePreset').value=automatic?'auto':Object.keys(GRAPH_THRESHOLDS).find(key=>GRAPH_THRESHOLDS[key]===s.min_importance)||'custom';
    $('compareLayers').value=same(s.layers,GRAPH_LAYER_SETS.six)?'6':same(s.layers,GRAPH_LAYER_SETS.twelve)?'12':s.layers.length===36?'36':'custom';
    $('compareSettingsSummary').textContent=automatic?`${s.layers.length}層 · 上位${s.max_nodes}ノード`:`${s.layers.length}層 · 各文最大比 ${compareThresholdLabel(s.min_importance)}以上`;
    $('compareSettingsState').textContent=dirty?'未適用':'適用済み';
    $('compareSettingsState').classList.toggle('pending',dirty);
    if(automatic&&!dirty){
        const stats=C.data.selection;
        $('compareSelectionHint').textContent=`表示 ${stats.displayed_count} / 目標 ${s.max_nodes} · 自動スコア比 ${compareThresholdLabel(stats.effective_min_importance)}`+
            (stats.shortfall_count?` · 非ゼロ候補が不足しているため ${stats.shortfall_count}個少なく表示しています。`:' · 重要度の高い順に選択。')+
            (stats.cutoff_tie_omitted_count?` 同率の候補は層・位置・番号の順で選び、上限を守ります（${stats.cutoff_tie_omitted_count}件省略）。`:'');
    }else $('compareSelectionHint').textContent=automatic?'重要度の高い順に目標数まで選び、スコア比を自動調整します。「経路を再計算」で適用。スコア0と未対応位置で数を埋めません。':'最低スコア比を満たす候補を描画上限まで表示します。上限に合わせて数を増減する場合は「表示数優先（自動）」を選んでください。';
    if(changed&&C.data)compareNotice(s.layers.length?'条件を変更しました。「経路を再計算」でA/B両方に適用します。':'表示する層を1つ以上選んでください。',!s.layers.length);
    window.syncCompareControls();
}
window.setCompareGraphSettings=settings=>{
    const selected=new Set(settings.layers);
    document.querySelectorAll('.compare-layer-check').forEach(el=>el.checked=selected.has(Number(el.value)));
    $('compareMetric').value=settings.metric||'contribution';
    $('compareSelectionMode').value=settings.selection_mode||'threshold';
    compareManualThreshold=(settings.min_importance??.1)*100;
    $('compareThreshold').value=Math.round((settings.min_importance??.1)*100);
    $('compareBudget').value=settings.max_nodes??32;
    updateCompareGraphSettings(false);
};
$('compareLayerChecks').innerHTML=Array.from({length:36},(_,l)=>`<label><input type="checkbox" class="compare-layer-check" value="${l}">L${l}</label>`).join('');
$('comparePreset').onchange=()=>{const value=GRAPH_THRESHOLDS[$('comparePreset').value];if(value!==undefined){$('compareThreshold').value=value*100;updateCompareGraphSettings()}};
$('compareLayers').onchange=()=>{
    const value=$('compareLayers').value;
    if(value==='custom'){$('compareLayerPicker').open=true;return}
    const layers=value==='36'?GRAPH_LAYER_SETS.all:value==='12'?GRAPH_LAYER_SETS.twelve:GRAPH_LAYER_SETS.six;
    window.setCompareGraphSettings({...readCompareGraphSettings(),layers});updateCompareGraphSettings();
};
$('compareThreshold').oninput=()=>updateCompareGraphSettings();$('compareBudget').oninput=()=>updateCompareGraphSettings();$('compareMetric').onchange=()=>updateCompareGraphSettings();
$('compareSelectionMode').onchange=()=>{if($('compareSelectionMode').value==='threshold')$('compareThreshold').value=compareManualThreshold;updateCompareGraphSettings()};
document.querySelectorAll('.compare-layer-check').forEach(el=>el.onchange=()=>updateCompareGraphSettings());
$('compareSelectAllLayers').onclick=()=>{document.querySelectorAll('.compare-layer-check').forEach(el=>el.checked=true);updateCompareGraphSettings()};
$('compareClearLayers').onclick=()=>{document.querySelectorAll('.compare-layer-check').forEach(el=>el.checked=false);updateCompareGraphSettings()};
$('compareZoom').oninput=()=>{$('compareZoomValue').textContent=$('compareZoom').value+'%';if(C.data)renderCompareGraphs()};
$('compareNodeSize').onchange=()=>{if(C.data)renderCompareGraphs()};
$('compareGraphFocus').onchange=()=>{if(C.data)renderCompareGraphs()};
window.setCompareGraphSettings({layers:GRAPH_LAYER_SETS.all,metric:'contribution',min_importance:.1,max_nodes:32});
