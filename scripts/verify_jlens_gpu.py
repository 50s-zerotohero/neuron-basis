"""Compare local readouts with the pinned Anthropic reference implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from neuron_basis.engine import Engine,ROOT
from neuron_basis.jlens import JLensService,LENS_PATH,REFERENCE_COMMIT,REPO,REVISION,FILENAME

parser=argparse.ArgumentParser()
parser.add_argument('--reference-path',type=Path,default=Path('/tmp/neuron-basis-jlens-reference'))
args=parser.parse_args()
commit=subprocess.check_output(['git','-C',str(args.reference_path),'rev-parse','HEAD'],text=True).strip()
assert commit==REFERENCE_COMMIT,commit
sys.path.insert(0,str(args.reference_path))
import jlens as reference

old=Path('/tmp/neuron-lab-current.json')
inputs=json.loads(old.read_text()) if old.exists() else dict(prompt='The capital of Japan is',target=' Tokyo')
e=Engine(); summary=e.analyze(inputs['prompt'],inputs['target']); a=e.analysis
service=JLensService(e)
grid=service.residual_grid(a.id)
print('loaded lens',grid['lens']['n_prompts'],'contexts, final check',grid['final_layer_check'],flush=True)
lens=reference.JacobianLens.load(str(LENS_PATH))
model=reference.from_hf(e.model,e.tokenizer,force_bos=False,compile=False)
assert torch.equal(model.encode(a.prompt),a.ids[:,:a.prompt_length])
layers=[0,8,17,34]
ref_logits,_,_=lens.apply(model,a.prompt,layers=layers,positions=None)
errors={}
with torch.inference_mode():
    for l in layers:
        actual=service.logits(a,l,list(range(a.prompt_length))).cpu()
        errors[str(l)]=float((actual-ref_logits[l]).abs().max())
        torch.testing.assert_close(actual,ref_logits[l],atol=1e-5,rtol=1e-5)
        assert [x['top']['id'] for x in grid['rows'][l]]==ref_logits[l].argmax(-1).tolist()
    final_ref,_,_=lens.apply(model,a.prompt,layers=[35],positions=None,use_jacobian=False)
    final=service.logits(a,35,list(range(a.prompt_length))).cpu()
    torch.testing.assert_close(final,final_ref[35],atol=1e-5,rtol=1e-5)
    direction_errors={}
    for l,n in [(8,5808),(35,5526)]:
        result=service.neuron(a.id,l,n)
        J=None if l==35 else lens.jacobians[l].to(e.model.device)
        w=e.layers[l].mlp.down_proj.weight[:,n].float()
        for key,sign in [('positive',1),('negative',-1)]:
            ids=torch.tensor([x['id'] for x in result[key]],device=e.model.device)
            rows=e.model.lm_head.weight[ids].float()*e.model.model.norm.weight.float()
            if J is not None: rows=rows@J
            expected=torch.nn.functional.cosine_similarity(rows,sign*w[None,:],dim=-1).cpu()
            actual=torch.tensor([x['cosine'] for x in result[key]])
            torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-4)
            direction_errors[f'{l}:{n}:{key}']=float((actual-expected).abs().max())
        print('neuron',l,n,'+',[x['text'] for x in result['positive'][:5]],'-',[x['text'] for x in result['negative'][:5]],flush=True)
with LENS_PATH.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
provenance=dict(repository=REPO,revision=REVISION,filename=FILENAME,size=LENS_PATH.stat().st_size,sha256=sha,
                reference_commit=commit,fit_prompts=grid['lens']['n_prompts'],model_revision=e.revision,
                note='Fit metadata omits exact fitting model revision; model ID/shape and functional reference agreement verified.')
(ROOT/'data/jlens-provenance.json').write_text(json.dumps(provenance,indent=2))
record=dict(analysis_id=a.id,residual_max_abs_errors=errors,direction_max_abs_errors=direction_errors,
            final_layer_check=grid['final_layer_check'],source=provenance)
(ROOT/'results/ui/jlens-verification.json').write_text(json.dumps(record,indent=2))
print('PASS: reference residual logits/top tokens, final-layer identity, signed direction cosines',flush=True)
