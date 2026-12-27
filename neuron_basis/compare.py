"""Aligned, baseline-to-baseline comparisons using one shared model."""
from collections import OrderedDict
from difflib import SequenceMatcher
from itertools import zip_longest
import json
import math
import time
import uuid

import torch

from .engine import ROOT
from .graph import node_id


def align_tokens(tokens_a, tokens_b):
    """Preserve equal token IDs; pair substitutions in order, never zero-pad gaps."""
    result=[]
    matcher=SequenceMatcher(a=[t['id'] for t in tokens_a],b=[t['id'] for t in tokens_b],autojunk=False)
    for kind,i,j,k,l in matcher.get_opcodes():
        for pa,pb in zip_longest(range(i,j),range(k,l)):
            result.append(dict(column=len(result),a=pa,b=pb,
                               kind='equal' if kind=='equal' else 'replace' if pa is not None and pb is not None else 'unmatched'))
    return result


def select_pair_nodes(a,b,alignment,layers=None,min_importance=.1,max_nodes=32,metric='contribution',selection_mode='threshold'):
    layers=list(range(a.activations.shape[0])) if layers is None else sorted(set(layers))
    if not layers or any(not isinstance(l,int) or not 0<=l<a.activations.shape[0] for l in layers):
        raise ValueError('有効な表示層を1つ以上選んでください。')
    if not 0<=min_importance<=1 or not 1<=max_nodes<=128 or metric not in ('contribution','activation') or selection_mode not in ('threshold','count'):
        raise ValueError('候補の選抜設定が不正です。')
    paired=[c for c in alignment if c['a'] is not None and c['b'] is not None]
    if not paired: raise ValueError('比較できる対応位置がありません。')
    values=[]
    for side,analysis in [('a',a),('b',b)]:
        x=analysis.activations if metric=='activation' else analysis.activations*analysis.gradients
        values.append(x[layers][:,[c[side] for c in paired]].abs())
    if not all(bool(torch.isfinite(v).all()) for v in values):
        raise ValueError('非有限の活性・寄与度があります。再解析してください。')
    references=[float(v.max()) for v in values]
    # Union of each input's relative-threshold candidates, then one shared cap.
    scores=torch.maximum(values[0]/max(references[0],1e-30),values[1]/max(references[1],1e-30))
    flat=scores.flatten();positive=flat>0;available_count=int(positive.sum())
    effective=min_importance
    if selection_mode=='count':
        k=min(max_nodes,available_count)
        # Top-k determines the cutoff without sorting every nonzero neuron.
        effective=float(flat.topk(k).values[-1]) if k else None
    eligible=positive&(flat>=effective) if effective is not None else torch.zeros_like(positive)
    indices=torch.nonzero(eligible).flatten()
    # Stable ordering resolves ties without privileging one input.
    indices=indices[torch.argsort(flat[indices],descending=True,stable=True)][:max_nodes]
    width=a.activations.shape[-1]; nodes=[]
    for index in indices.tolist():
        li,rem=divmod(index,len(paired)*width); ci,n=divmod(rem,width)
        column=paired[ci]
        nodes.append(dict(id=node_id(layers[li],n,column['column']),layer=layers[li],neuron=n,
                          position=column['column'],a_position=column['a'],b_position=column['b'],
                          selection_score=float(flat[index])))
    return sorted(nodes,key=lambda n:(n['layer'],n['position'],n['neuron'])),dict(
        metric=metric,layers=layers,min_importance=min_importance,max_nodes=max_nodes,selection_mode=selection_mode,
        effective_min_importance=effective,available_count=available_count,
        requested_count=max_nodes if selection_mode=='count' else None,
        shortfall_count=max_nodes-len(nodes) if selection_mode=='count' else 0,
        cutoff_tie_count=int((positive&(flat==effective)).sum()) if effective is not None else 0,
        cutoff_tie_omitted_count=int(eligible.sum())-len(nodes) if selection_mode=='count' else 0,
        tie_breaker='score descending, then layer/aligned-position/neuron ascending',
        references=dict(a=references[0],b=references[1]),eligible_count=int(eligible.sum()),
        displayed_count=len(nodes),truncated_count=int(eligible.sum())-len(nodes),
        paired_columns=len(paired),unmatched_columns=len(alignment)-len(paired),
        rule=('top nonzero nodes by max(A/maxA, B/maxB); auto cutoff at the requested count; strict cap with deterministic ties' if selection_mode=='count' else
              'union of per-input relative-threshold candidates; rank by max(A/maxA, B/maxB); one total cap, no layer quota'))


def residual_distance(a,b):
    """Cosine distance of actual block residuals; absent pairs stay absent."""
    if torch.equal(a,b):return 0.0
    a,b=a.double(),b.double()
    denom=a.norm()*b.norm()
    if float(denom)==0: return None
    return float((1-(a@b)/denom).clamp(0,2))


class CompareService:
    def __init__(self,engine,graphs,jlens):
        self.engine=engine;self.graphs=graphs;self.jlens=jlens
        self.comparisons=OrderedDict()
        self.cells=OrderedDict()

    def require(self,comparison_id):
        result=self.comparisons.get(comparison_id)
        if not result: raise ValueError('比較がメモリにありません。「2文を比較」を実行してください。')
        return result,self.engine.require(result['a']['id']),self.engine.require(result['b']['id'])

    def latest(self):
        with self.engine.lock:
            if not self.comparisons:return None
            key=next(reversed(self.comparisons))
            try:return self.require(key)[0]
            except ValueError:return None

    def measure(self,a,nodes,alignment,side):
        actual=[{**n,'position':n[f'{side}_position']} for n in nodes]
        measured=self.graphs.measure(a,actual)
        positions={c[side]:c['column'] for c in alignment if c[side] is not None}
        for node in measured['nodes']:
            node['source_position']=node['position']
            node['position']=positions[node['position']]
        for edge in measured['edges']:
            if edge['kind']=='input':edge['source']='input:'+str(positions[int(edge['source'].split(':')[1])])
        for token in measured['inputs']:
            token['source_position']=token['position'];token['position']=positions[token['position']]
            token['id']='input:'+str(token['position'])
        if abs(measured['prediction']['log_probability']-a.summary['baseline']['log_probability'])>.02:
            raise RuntimeError('比較グラフの予測が基準と一致しません。再比較してください。')
        return measured

    def create(self,prompt_a,prompt_b,target_a=' Tokyo',target_b=' Paris',layers=None,
               min_importance=.1,max_nodes=32,metric='contribution',selection_mode='threshold'):
        with self.engine.lock:
            e=self.engine;started=time.time();original=e.analysis
            key=(prompt_a,prompt_b,target_a,target_b)
            old=None
            for candidate in reversed(self.comparisons.values()):
                if tuple(candidate['input_key'])==key:
                    try:_,a,b=self.require(candidate['id']);old=candidate;break
                    except ValueError:pass
            try:
                e.load()
                if any(not 0<len(e.tokenizer.encode(p,add_special_tokens=False))<=32 for p in (prompt_a,prompt_b)):
                    raise ValueError('2入力比較は各文1〜32入力トークンまで対応しています。')
                if old is None:
                    a=e.require(e.analyze(prompt_a,target_a)['id'])
                    # Keep the user's active single-input analysis in the bounded store too.
                    if original:e.retain(original)
                    b=e.require(e.analyze(prompt_b,target_b)['id'])
                alignment=align_tokens(a.summary['tokens'],b.summary['tokens'])
                nodes,selection=select_pair_nodes(a,b,alignment,layers,min_importance,max_nodes,metric,selection_mode)
                ga=self.measure(a,nodes,alignment,'a');gb=self.measure(b,nodes,alignment,'b')
                grid_a=self.jlens.residual_grid(a.id);grid_b=self.jlens.residual_grid(b.id)
                residuals=[]
                for layer in range(len(e.layers)):
                    row=[]
                    for c in alignment:
                        pa,pb=c['a'],c['b']
                        row.append(dict(column=c['column'],
                            a=grid_a['rows'][layer][pa] if pa is not None else None,
                            b=grid_b['rows'][layer][pb] if pb is not None else None,
                            distance=residual_distance(a.residuals[layer,pa],b.residuals[layer,pb]) if pa is not None and pb is not None else None))
                    residuals.append(row)
                watched=list(dict.fromkeys([a.target_ids[0],b.target_ids[0],
                    a.summary['baseline']['top_tokens'][0]['id'],b.summary['baseline']['top_tokens'][0]['id']]))
                result=dict(id=uuid.uuid4().hex[:12],input_key=list(key),a=a.summary,b=b.summary,
                    alignment=alignment,alignment_method='token-ID SequenceMatcher; substitutions paired in order; insertion/deletion gaps are null',
                    same_target=a.target_ids==b.target_ids,
                    selection=selection,graph=dict(a=ga,b=gb),residuals=residuals,
                    watched_tokens=[dict(id=t,text=e.tokenizer.decode([t])) for t in watched],
                    lens=grid_a['lens'],final_layer_checks=dict(a=grid_a['final_layer_check'],b=grid_b['final_layer_check']),
                    elapsed_seconds=round(time.time()-started,2),
                    interpretation='Baseline input A vs baseline input B. Edges are total derivative estimates, not direct wiring. Delta is B minus A. Different targets imply different objectives.')
                folder=ROOT/'results/comparisons'/result['id'];folder.mkdir(parents=True,exist_ok=True)
                (folder/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
                self.comparisons[result['id']]=result
                while len(self.comparisons)>2:self.comparisons.popitem(last=False)
                return result
            finally:
                # Pair analysis never replaces the single-input UI's active state.
                e.analysis=original
                if original:e.retain(original)

    def cell(self,comparison_id,layer,column):
        with self.engine.lock,torch.inference_mode():
            result,a,b=self.require(comparison_id)
            if not 0<=layer<len(self.engine.layers) or not 0<=column<len(result['alignment']):
                raise ValueError('残差の比較位置が範囲外です。')
            key=(comparison_id,layer,column)
            if key in self.cells:return self.cells[key]
            alignment=result['alignment'][column];self.jlens.load()
            distributions={};top=set(t['id'] for t in result['watched_tokens']);summaries={}
            for side,analysis in [('a',a),('b',b)]:
                position=alignment[side]
                if position is None:
                    summaries[side]=None;continue
                logits=self.jlens.logits(analysis,layer,[position])[0]
                log_probs=logits.log_softmax(-1)
                distributions[side]=log_probs
                top.update(logits.topk(10).indices.tolist())
                summaries[side]=dict(position=position,rms=float(analysis.residuals[layer,position].square().mean().sqrt()))
            ids=sorted(top);values={};watch={}
            for side,lp in distributions.items():
                values[side]=lp[ids].exp().cpu().tolist()
                watch[side]=[dict(id=t['id'],text=t['text'],probability=float(lp[t['id']].exp()),
                                 rank=int((lp>lp[t['id']]).sum())+1) for t in result['watched_tokens']]
            rows=[]
            for i,token in enumerate(ids):
                va=values['a'][i] if 'a' in values else None;vb=values['b'][i] if 'b' in values else None
                rows.append(dict(id=token,text=self.engine.tokenizer.decode([token]),a=va,b=vb,
                                 delta=vb-va if va is not None and vb is not None else None))
            rows.sort(key=lambda r:max(r['a'] or 0,r['b'] or 0),reverse=True)
            js=None
            if 'a' in distributions and 'b' in distributions:
                la,lb=distributions['a'],distributions['b'];lm=torch.logaddexp(la,lb)-math.log(2)
                js=0.0 if torch.equal(la,lb) else float((.5*((la.exp()*(la-lm)).sum()+(lb.exp()*(lb-lm)).sum())).clamp(0,math.log(2)))
            payload=dict(comparison_id=comparison_id,layer=layer,column=column,a=summaries['a'],b=summaries['b'],
                tokens=rows,watched=watch,js_divergence=js,
                residual_distance=result['residuals'][layer][column]['distance'],
                metric='J-Lens softmax, exact scores for union of top10 from each side and watched tokens; absent side is null',
                context='baseline A vs baseline B; intermediate lens probabilities are diagnostic readouts')
            self.cells[key]=payload
            while len(self.cells)>64:self.cells.popitem(last=False)
            (ROOT/'results/comparisons'/comparison_id/f'residual-L{layer:02d}-C{column}.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
            return payload

    def neuron(self,comparison_id,layer,neuron,column):
        with self.engine.lock:
            result,a,b=self.require(comparison_id)
            if not 0<=layer<len(self.engine.layers) or not 0<=neuron<a.activations.shape[-1] or not 0<=column<len(result['alignment']):
                raise ValueError('ニューロンの比較位置が範囲外です。')
            series=[]
            for c in result['alignment']:
                row=dict(column=c['column'])
                for side,analysis in [('a',a),('b',b)]:
                    p=c[side]
                    row[side]=None if p is None else dict(activation=float(analysis.activations[layer,p,neuron]),
                        contribution=float(analysis.activations[layer,p,neuron]*analysis.gradients[layer,p,neuron]))
                series.append(row)
            return dict(comparison_id=comparison_id,layer=layer,neuron=neuron,column=column,series=series)

    def ranking(self,comparison_id,column,order='activation_delta',limit=80):
        with self.engine.lock:
            result,a,b=self.require(comparison_id)
            if not 0<=column<len(result['alignment']):raise ValueError('比較位置が範囲外です。')
            c=result['alignment'][column]
            paired=c['a'] is not None and c['b'] is not None
            values={}
            for side,analysis in [('a',a),('b',b)]:
                if c[side] is not None:
                    acts=analysis.activations[:,c[side]]
                    values[side]=dict(activation=acts,contribution=acts*analysis.gradients[:,c[side]])
            metric='contribution' if order.startswith('contribution') else 'activation'
            if order.endswith('_delta') and not paired:
                return dict(rows=[],paired=False,note='未対応の位置では差分を計算しません。')
            scores=(values['b'][metric]-values['a'][metric]).abs() if order.endswith('_delta') else torch.stack([v[metric].abs() for v in values.values()]).amax(0)
            indices=torch.argsort(scores.flatten(),descending=True,stable=True)[:limit]
            rows=[]
            for index in indices.tolist():
                l,n=divmod(index,scores.shape[-1]);row=dict(layer=l,neuron=n,column=column)
                for side in ('a','b'):
                    row[side]={k:float(v[l,n]) for k,v in values[side].items()} if side in values else None
                row['delta']={k:row['b'][k]-row['a'][k] for k in ('activation','contribution')} if paired else None
                rows.append(row)
            return dict(rows=rows,paired=paired,order=order,scope='all layers and neurons at the aligned position; independent of graph rendering cap')

    def export(self,comparison_id):
        result,_,_=self.require(comparison_id)
        cells=[json.loads(p.read_text()) for p in sorted((ROOT/'results/comparisons'/comparison_id).glob('residual-*.json'))]
        return dict(comparison=result,residual_cells=cells)
