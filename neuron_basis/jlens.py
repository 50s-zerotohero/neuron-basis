"""Pinned J-lens readouts for block residuals and MLP output directions.

Residual transport follows anthropics/jacobian-lens (Apache-2.0): h @ J.T,
then the model's final norm and LM head. Direction readouts instead use cosine
against rows of (unembedding * final-norm gain) @ J, as in neuron-basis theory.
"""
from collections import OrderedDict
import json
from pathlib import Path

import torch

from .engine import ROOT, MODEL

REPO='neuronpedia/jacobian-lens'
REVISION='725c0b375bb3b5a8b3a2883744c59ab34bd7145a'
FILENAME='qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt'
LENS_PATH=ROOT/'data/jlens'/FILENAME
REFERENCE_COMMIT='581d398613e5602a5af361e1c34d3a92ea82ba8e'


def transport(residual,jacobian):
    return residual.float() if jacobian is None else residual.float() @ jacobian.float().T


def cosine_direction_scores(folded_unembedding,jacobian,direction):
    """Small/dense reference expression, also used in unit tests."""
    rows=folded_unembedding.float()
    if jacobian is not None: rows=rows @ jacobian.float()
    unit=torch.nn.functional.normalize(direction.float(),dim=-1)
    return (rows @ unit)/rows.norm(dim=-1).clamp_min(1e-20)


class JLensService:
    def __init__(self,engine):
        self.engine=engine
        self.checkpoint=None
        self.matrices=OrderedDict()
        self.token_norms={}
        self.neuron_cache=OrderedDict()
        self.grids=OrderedDict()
        self.cells=OrderedDict()

    @staticmethod
    def remember(cache,key,value,limit):
        cache[key]=value
        cache.move_to_end(key)
        while len(cache)>limit: cache.popitem(last=False)
        return value

    def load(self):
        if self.checkpoint is not None: return
        if not LENS_PATH.exists():
            raise RuntimeError('J-Lensが未取得です。scripts/download_jlens.py を実行してください。')
        e=self.engine
        payload=torch.load(LENS_PATH,map_location='cpu',weights_only=True,mmap=True)
        width=e.model.config.hidden_size
        expected=set(range(len(e.layers)-1))
        if payload.get('d_model')!=width or set(payload.get('J',{}))!=expected or set(payload.get('source_layers',[]))!=expected:
            raise RuntimeError('J-Lensの幅・層がモデルと一致しません。')
        for layer,matrix in payload['J'].items():
            if matrix.shape!=(width,width) or not matrix.is_floating_point() or not bool(torch.isfinite(matrix).all()):
                raise RuntimeError(f'J-Lens L{layer}の行列が不正です。')
        self.checkpoint=payload

    def metadata(self):
        return dict(repository=REPO,revision=REVISION,filename=FILENAME,
                    url=f'https://huggingface.co/{REPO}/blob/{REVISION}/{FILENAME}',
                    reference_url=f'https://github.com/anthropics/jacobian-lens/tree/{REFERENCE_COMMIT}',
                    n_prompts=self.checkpoint['n_prompts'],d_model=self.checkpoint['d_model'],
                    source_layers=self.checkpoint['source_layers'],final_layer_identity=len(self.engine.layers)-1,
                    model=MODEL,model_revision=self.engine.revision,
                    compatibility='model ID/shape matched; fit metadata does not record the exact model weight revision',
                    layer_location='block output, before final model norm',
                    attribution='Anthropic J-lens reference method; Qwen3-4B fit published by Neuronpedia',
                    license='Apache-2.0 (see fit config and reference repository)')

    def status(self):
        return dict(available=LENS_PATH.exists(),loaded=self.checkpoint is not None,repository=REPO,revision=REVISION)

    def matrix(self,layer):
        if layer==len(self.engine.layers)-1: return None
        if layer not in self.matrices:
            value=self.checkpoint['J'][layer].to(self.engine.model.device,dtype=torch.float32)
            self.remember(self.matrices,layer,value,2)
        self.matrices.move_to_end(layer)
        return self.matrices[layer]

    def unembed(self,residual):
        e=self.engine
        # Match HFLensModel.unembed: cast to model dtype, then final norm + head.
        return e.model.lm_head(e.model.model.norm(residual.to(e.model.lm_head.weight.dtype))).float()

    def validate_location(self,a,layer,position=None):
        if not 0<=layer<len(self.engine.layers) or (position is not None and not 0<=position<a.prompt_length):
            raise ValueError('J-Lensの層または入力位置が範囲外です。')
        if a.residuals is None:
            raise ValueError('残差が保存されていません。「解析する」で再解析してください。')

    def logits(self,a,layer,positions):
        self.validate_location(a,layer)
        h=a.residuals[layer,positions].to(self.engine.model.device,dtype=torch.float32)
        return self.unembed(transport(h,self.matrix(layer)))

    def decode(self,logits,target_id,k):
        values,ids=logits.topk(k,dim=-1)
        lse=logits.logsumexp(-1)
        probs=(values-lse[:,None]).exp()
        target_scores=logits[:,target_id]
        ranks=(logits>target_scores[:,None]).sum(-1)+1
        target_probs=(target_scores-lse).exp()
        values,ids,probs=values.cpu().tolist(),ids.cpu().tolist(),probs.cpu().tolist()
        ranks,target_scores,target_probs=ranks.cpu().tolist(),target_scores.cpu().tolist(),target_probs.cpu().tolist()
        rows=[]
        for i in range(len(values)):
            rows.append(dict(top=[dict(id=token,text=self.engine.tokenizer.decode([token]),logit=score,lens_probability=p)
                                       for token,score,p in zip(ids[i],values[i],probs[i])],
                             target=dict(id=target_id,text=self.engine.tokenizer.decode([target_id]),rank=ranks[i],
                                         logit=target_scores[i],lens_probability=target_probs[i])))
        return rows

    def save(self,a,name,payload):
        (ROOT/'results/ui'/a.id/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2))

    def residual_grid(self,analysis_id):
        with self.engine.lock,torch.inference_mode():
            a=self.engine.require(analysis_id)
            if a.id in self.grids: return self.grids[a.id]
            self.load()
            self.validate_location(a,0)
            rows=[]
            for layer in range(len(self.engine.layers)):
                decoded=[]
                for start in range(0,a.prompt_length,16):
                    decoded.extend(self.decode(self.logits(a,layer,list(range(start,min(start+16,a.prompt_length)))),a.target_ids[0],1))
                rows.append([dict(layer=layer,position=p,top=row['top'][0],target=row['target']) for p,row in enumerate(decoded)])
            expected=a.summary['baseline']['first_token_probability']
            final=rows[-1][-1]['target']['lens_probability']
            error=abs(final-expected)
            if error>2e-5: raise RuntimeError('最終層の読み出しが通常予測と一致しません。')
            result=dict(analysis_id=a.id,lens=self.metadata(),rows=rows,
                        target_tokens=a.summary['target_tokens'],
                        metric='softmax(final_norm(J_l h_l) @ unembedding.T); intermediate lens readout, not model output probability',
                        final_layer_check=dict(probability_error=error,passed=True))
            self.save(a,'jlens-residual-grid.json',result)
            return self.remember(self.grids,a.id,result,2)

    def residual_cell(self,analysis_id,layer,position):
        with self.engine.lock,torch.inference_mode():
            a=self.engine.require(analysis_id); self.load();self.validate_location(a,layer,position)
            key=(a.id,layer,position)
            if key in self.cells: return self.cells[key]
            read=self.decode(self.logits(a,layer,[position]),a.target_ids[0],20)[0]
            result=dict(analysis_id=a.id,layer=layer,position=position,readout=read,lens=self.metadata(),
                        rms=float(a.residuals[layer,position].square().mean().sqrt()),
                        transport='identity (final layer)' if layer==len(self.engine.layers)-1 else 'J_l @ h_l',
                        context='baseline prompt residual; no intervention applied')
            self.save(a,f'jlens-cell-L{layer:02d}-P{position}.json',result)
            return self.remember(self.cells,key,result,128)

    def neuron(self,analysis_id,layer,neuron):
        with self.engine.lock,torch.inference_mode():
            a=self.engine.require(analysis_id); self.load()
            if not 0<=layer<len(self.engine.layers) or not 0<=neuron<a.activations.shape[-1]:
                raise ValueError('J-Lensのニューロン指定が範囲外です。')
            key=(layer,neuron)
            if key in self.neuron_cache:
                cached={**self.neuron_cache[key], 'analysis_id':a.id}
                self.save(a,f'jlens-neuron-L{layer:02d}-N{neuron}.json',cached)
                return cached
            e=self.engine
            w=e.layers[layer].mlp.down_proj.weight[:,neuron].float()
            norm=float(w.norm())
            if not norm: raise ValueError('出力ベクトルが0で、方向を読み出せません。')
            unit=w/norm
            J=self.matrix(layer)
            projected=transport(unit,J)
            norms=self.token_norms.get(layer)
            all_norms=[];scores=[]
            gain=e.model.model.norm.weight.float()
            for start in range(0,e.model.config.vocab_size,4096):
                folded=e.model.lm_head.weight[start:start+4096].float()*gain
                if norms is None:
                    rows=folded if J is None else folded @ J
                    denominator=rows.norm(dim=-1)
                    all_norms.append(denominator.cpu())
                else:
                    denominator=norms[start:start+len(folded)].to(w.device)
                scores.append(((folded @ projected)/denominator.clamp_min(1e-20)).cpu())
            if norms is None: self.token_norms[layer]=torch.cat(all_norms)
            scores=torch.cat(scores).clamp(-1,1)
            poles={}
            for sign,label in [(1,'positive'),(-1,'negative')]:
                vals,ids=(scores*sign).topk(20)
                poles[label]=[dict(id=int(t),text=e.tokenizer.decode([int(t)]),cosine=float(v)) for t,v in zip(ids,vals)]
            result=dict(analysis_id=a.id,layer=layer,neuron=neuron,output_norm=norm,lens=self.metadata(),**poles,
                        metric='cosine(signed down-projection column, token row of (unembedding * final-norm gain) @ J_l)',
                        context='fixed output direction; independent of prompt activation magnitude')
            self.save(a,f'jlens-neuron-L{layer:02d}-N{neuron}.json',result)
            self.remember(self.neuron_cache,key,{k:v for k,v in result.items() if k!='analysis_id'},64)
            return result
