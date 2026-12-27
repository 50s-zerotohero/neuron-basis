from pathlib import Path
from typing import Literal
from contextlib import asynccontextmanager
import hashlib
import json
import re

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import Engine, ROOT
from .catalog import get_neuron
from .graph import GraphService
from .jlens import JLensService
from .compare import CompareService

engine = Engine()
graphs = GraphService(engine)
jlens = JLensService(engine)
comparisons = CompareService(engine,graphs,jlens)
app = FastAPI(title='Neuron Basis Lab', docs_url='/api/docs')


class AnalyzeRequest(BaseModel):
    prompt: str = Field(default='The capital of Japan is', min_length=1, max_length=1000)
    target: str = Field(default=' Tokyo', min_length=1, max_length=200)


class InterventionRequest(BaseModel):
    analysis_id: str
    layer: int = Field(ge=0,le=35)
    neurons: list[int] = Field(min_length=1,max_length=32)
    mode: Literal['ablate','scale','steer']
    strength: float = Field(default=1,ge=-10,le=10,allow_inf_nan=False)
    positions: list[int] = Field(min_length=1,max_length=128)
    destination: int | None = Field(default=None,ge=0,le=35)


class ResetInterventionsRequest(BaseModel):
    model_config={"extra":"forbid"}
    analysis_id: str


class GraphRequest(BaseModel):
    model_config = {"extra":"forbid"}
    analysis_id: str
    layers: list[int] | None = Field(default=None,min_length=1,max_length=36)
    min_importance: float = Field(default=.1,ge=0,le=1,allow_inf_nan=False)
    max_nodes: int = Field(default=64,ge=1,le=128)
    layer: int | None = Field(default=None,ge=0,le=35)
    neuron: int | None = Field(default=None,ge=0,le=9727)
    position: int | None = Field(default=None,ge=0,le=127)


class GraphAblationRequest(BaseModel):
    analysis_id: str
    graph_id: str
    layer: int = Field(ge=0,le=35)
    neuron: int = Field(ge=0,le=9727)
    positions: list[int] = Field(min_length=1,max_length=128)


class NodeTarget(BaseModel):
    model_config={"extra":"forbid"}
    layer: int = Field(ge=0,le=35)
    neuron: int = Field(ge=0,le=9727)
    position: int = Field(ge=0,le=127)


class GraphBatchAblationRequest(BaseModel):
    model_config={"extra":"forbid"}
    analysis_id: str
    graph_id: str
    nodes: list[NodeTarget] = Field(min_length=1,max_length=128)


class CompareRequest(BaseModel):
    model_config = {"extra":"forbid"}
    prompt_a: str = Field(default='The capital of Japan is',min_length=1,max_length=1000)
    prompt_b: str = Field(default='The capital of France is',min_length=1,max_length=1000)
    target_a: str = Field(default=' Tokyo',min_length=1,max_length=200)
    target_b: str = Field(default=' Paris',min_length=1,max_length=200)
    layers: list[int] | None = Field(default=None,min_length=1,max_length=36)
    min_importance: float = Field(default=.1,ge=0,le=1,allow_inf_nan=False)
    max_nodes: int = Field(default=32,ge=1,le=128)
    metric: Literal['contribution','activation'] = 'contribution'
    selection_mode: Literal['threshold','count'] = 'threshold'


def execute(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503,str(exc)) from exc


@app.get('/api/status')
def status(): return engine.status()


@app.get('/api/analysis')
def latest(): return engine.analysis.summary if engine.analysis else None


@app.post('/api/analyze')
def analyze(req: AnalyzeRequest): return execute(engine.analyze,req.prompt,req.target)


@app.get('/api/ranking')
def ranking(analysis_id: str, position:int=Query(ge=0), layer:int|None=Query(default=None,ge=0,le=35),
            order:Literal['support','suppress','absolute','activation']='support'):
    return execute(engine.ranking,analysis_id,position,layer,order)


@app.get('/api/neuron')
def neuron(analysis_id:str, layer:int=Query(ge=0,le=35), neuron:int=Query(ge=0,le=9727)):
    return execute(engine.neuron,analysis_id,layer,neuron)


@app.get('/api/catalog')
def catalog(layer:int=Query(ge=0,le=35), neuron:int=Query(ge=0,le=9727)):
    return get_neuron(layer,neuron)


@app.get('/api/jlens/status')
def jlens_status():
    return jlens.status()


@app.get('/api/jlens/residuals')
def jlens_residuals(analysis_id:str):
    return execute(jlens.residual_grid,analysis_id)


@app.get('/api/jlens/residual')
def jlens_residual(analysis_id:str,layer:int=Query(ge=0,le=35),position:int=Query(ge=0,le=127)):
    return execute(jlens.residual_cell,analysis_id,layer,position)


@app.get('/api/jlens/neuron')
def jlens_neuron(analysis_id:str,layer:int=Query(ge=0,le=35),neuron:int=Query(ge=0,le=9727)):
    return execute(jlens.neuron,analysis_id,layer,neuron)


@app.post('/api/intervene')
def intervene(req: InterventionRequest):
    result = execute(engine.intervene,req.analysis_id,req.layer,req.neurons,req.mode,req.strength,req.positions,req.destination)
    graphs.invalidate_comparisons(req.analysis_id,result['created_at'])
    return result


@app.get('/api/graph')
def latest_graph(analysis_id:str):
    return execute(graphs.latest,analysis_id)


@app.post('/api/interventions/reset')
def reset_interventions(req:ResetInterventionsRequest):
    with engine.lock:
        result=execute(engine.reset_interventions,req.analysis_id)
        graphs.invalidate_comparisons(req.analysis_id,result['reset_at'])
        return result


@app.post('/api/graph')
def build_graph(req:GraphRequest):
    values=(req.layer,req.neuron,req.position)
    if any(x is not None for x in values) and not all(x is not None for x in values):
        raise HTTPException(400,'追加ノードの層・番号・位置をすべて指定してください。')
    return execute(graphs.build,req.analysis_id,values if req.layer is not None else None,
                   req.layers,req.min_importance,req.max_nodes)


@app.post('/api/graph/ablate')
def ablate_graph(req:GraphAblationRequest):
    return execute(graphs.ablate,req.analysis_id,req.graph_id,req.layer,req.neuron,req.positions)


@app.post('/api/graph/ablate-nodes')
def ablate_graph_nodes(req:GraphBatchAblationRequest):
    return execute(graphs.ablate_nodes,req.analysis_id,req.graph_id,[n.model_dump() for n in req.nodes])


@app.get('/api/export/{analysis_id}')
def export(analysis_id:str):
    a = execute(engine.require,analysis_id)
    files = sorted((ROOT/'results/ui'/a.id).glob('intervention-*.json'), key=lambda p:p.stat().st_mtime_ns)
    data = dict(analysis=a.summary, interventions=[json.loads(p.read_text()) for p in files],
                intervention_reset_at=a.intervention_reset_at,
                graph=graphs.latest(a.id),
                jlens=dict(status=jlens.status(),results=[json.loads(p.read_text()) for p in sorted((ROOT/'results/ui'/a.id).glob('jlens-*.json'))]),
                ranked_neurons={str(pos):engine.ranking(a.id,pos,limit=100) for pos in range(a.prompt_length)})
    return Response(json.dumps(data,ensure_ascii=False,indent=2),media_type='application/json',
                    headers={'Content-Disposition':f'attachment; filename="neuron-lab-{a.id}.json"'})


@app.post('/api/compare')
def compare_inputs(req:CompareRequest):
    return execute(comparisons.create,**req.model_dump())


@app.get('/api/compare')
def latest_input_comparison():return execute(comparisons.latest)


@app.get('/api/compare/cell')
def compare_residual_cell(comparison_id:str,layer:int=Query(ge=0,le=35),column:int=Query(ge=0,le=63)):
    return execute(comparisons.cell,comparison_id,layer,column)


@app.get('/api/compare/neuron')
def compare_neuron(comparison_id:str,layer:int=Query(ge=0,le=35),neuron:int=Query(ge=0,le=9727),column:int=Query(ge=0,le=63)):
    return execute(comparisons.neuron,comparison_id,layer,neuron,column)


@app.get('/api/compare/ranking')
def compare_ranking(comparison_id:str,column:int=Query(ge=0,le=63),
                    order:Literal['activation_delta','contribution_delta','activation','contribution']='activation_delta'):
    return execute(comparisons.ranking,comparison_id,column,order)


@app.get('/api/compare/export/{comparison_id}')
def export_input_comparison(comparison_id:str):
    data=execute(comparisons.export,comparison_id)
    return Response(json.dumps(data,ensure_ascii=False,indent=2),media_type='application/json',
                    headers={'Content-Disposition':f'attachment; filename="input-comparison-{comparison_id}.json"'})


@app.get('/')
def index():
    # Every page load names the exact frontend bundle, bypassing old asset caches.
    html=(ROOT/'web/index.html').read_text()
    asset_pattern=r'/static/[A-Za-z0-9._/-]+\.(?:css|js)'
    assets=sorted(set(re.findall(asset_pattern,html)))
    fingerprint=hashlib.sha256(html.encode())
    for asset in assets:
        fingerprint.update(asset.encode()+b'\0'+(ROOT/'web'/asset.removeprefix('/static/')).read_bytes())
    revision=fingerprint.hexdigest()[:12]
    html=re.sub(asset_pattern,lambda match:match.group(0)+'?v='+revision,html)
    html=html.replace('<html lang="ja">',f'<html lang="ja" data-ui-version="{revision}">',1)
    return HTMLResponse(html,headers={'Cache-Control':'no-store','X-Neuron-UI-Version':revision})


class RevalidatingStaticFiles(StaticFiles):
    async def get_response(self,path,scope):
        response=await super().get_response(path,scope)
        response.headers['Cache-Control']='no-cache, max-age=0, must-revalidate'
        return response


app.mount('/static',RevalidatingStaticFiles(directory=ROOT/'web'),name='static')
