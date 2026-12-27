/* Shared external R/S-lens evidence, independent of local J-Lens requests. */
function renderNeuronCatalog(container,c,pole,onPoleChange,{context='',onRetry=null}={}){
    const select=kind=>(c.evidence[kind]||[]).find(row=>row.pole===pole)||{};
    const label=select('labels'),reads=select('reads'),acts=select('acts');
    const errors=c.errors||[];
    const field=(tag,text,confidence)=>`<div class="label-row"><span class="label-tag">${tag}</span><div>${esc(text||'未取得')}${confidence!=null?` <span class="caption">確信度 ${Math.round(confidence*100)}%</span>`:''}</div></div>`;
    container.innerHTML=`<div class="section-heading"><h3>Neuron Lens · 外部カタログ</h3><a href="${esc(c.url)}" target="_blank" rel="noopener">Neuron Lens で開く ↗</a></div>
        ${context?`<p class="caption">${esc(context)}</p>`:''}
        <div class="pole-switch" role="group" aria-label="外部カタログの活性方向"><button type="button" data-pole="1" aria-pressed="${pole===1}" class="${pole===1?'active':''}">+ 方向</button><button type="button" data-pole="-1" aria-pressed="${pole===-1}" class="${pole===-1?'active':''}">− 方向</button></div>
        ${field('発火条件',label.fires,label.fires_conf)}${field('出力の説明',label.writes,label.writes_conf)}
        <div class="caption">R-lens · 出力方向の読み出し</div><div class="readout">${esc(reads.write_R_str||'未取得')}</div>
        <div class="caption">S-lens · 入力方向の読み出し</div><div class="readout">${esc(reads.read_S_str||'未取得')}</div>
        <details><summary class="caption">発火例・補足を見る</summary><ul class="firings">${(acts.contexts||[]).map(text=>`<li>${esc(text)}</li>`).join('')||'<li>発火例は未取得です。</li>'}</ul>
        <div class="caption">R-lens 入力方向</div><div class="readout">${esc(reads.read_R_str||'未取得')}</div>
        <div class="caption">典型的な高活性: ${acts.act_top==null?'—':fmt(acts.act_top,3)} · 発火率: ${acts.rate==null?'—':pct(acts.rate)}</div></details>
        <p class="caption">R-lens / S-lens の外部資料です。自動説明は仮説で、厳密な重みrevisionは未照合。<a href="${esc(c.dataset)}" target="_blank" rel="noopener">出典 ${esc(c.revision.slice(0,8))}</a> · CC BY 4.0</p>
        ${errors.length?`<p class="caption neg">一部データを取得できませんでした: ${esc(errors.join('; '))}</p>${onRetry?'<button type="button" class="secondary" data-catalog-retry>カタログを再取得</button>':''}`:''}`;
    container.querySelectorAll('[data-pole]').forEach(button=>button.onclick=()=>onPoleChange(+button.dataset.pole));
    const retry=container.querySelector('[data-catalog-retry]');if(retry)retry.onclick=onRetry;
}
function renderCatalogError(container,error,onRetry){
    container.innerHTML=`<h3>Neuron Lens · 外部カタログ</h3><p class="caption neg">外部カタログの取得に失敗しました。${esc(error.message)}</p><button type="button" class="secondary" data-catalog-retry>カタログを再取得</button>`;
    container.querySelector('[data-catalog-retry]').onclick=onRetry;
}
