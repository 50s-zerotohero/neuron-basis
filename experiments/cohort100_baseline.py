"""Unedited ordinary-answer measurement for the approved 100-person cohort."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import torch
from transformers import GenerationConfig

from neuron_basis.answer_scoring import AliasTrie, classify_answer
from .factual_recall_pilot import ROOT, Pilot, digest, read_json, write_json, subject_positions
from .review_factual_recall_pilot import Review

PROTOCOL=ROOT/'data/factual_recall/cohort100-baseline-protocol.json'
OUTPUT=ROOT/'results/factual_recall/cohort100-baseline-v1'


class Baseline:
    def __init__(self,protocol,output):
        self.protocol_path=protocol;self.config=read_json(protocol);self.output=output
        self.data_path=ROOT/self.config['roster_path'];self.dataset=read_json(self.data_path)
        self.people=self.dataset['people'];self.templates=self.config['templates']
        assert len(self.people)==100 and len({p['qid'] for p in self.people})==100
        assert digest(self.data_path)==self.config['roster_sha256']
        assert digest(ROOT/self.config['scorer_path'])==self.config['scorer_sha256']
        assert self.config['authorization']['ordinary_answers_approved']
        assert not self.config['authorization']['interventions_approved_this_stage']
        self.engine=None;self.trie=None
        self.signature={'dataset_sha256':digest(self.data_path),'protocol_sha256':digest(protocol),
                        'scorer_sha256':self.config['scorer_sha256'],'runner_sha256':digest(__file__)}
        output.mkdir(parents=True,exist_ok=True)
        self.manifest=read_json(output/'manifest.json') if (output/'manifest.json').exists() else {
            'signature':self.signature,'status':'created','created_at':datetime.now(timezone.utc).isoformat(),
            'records':{},'interventions_run':False,'candidate_extraction_run':False}
        if self.manifest['signature']!=self.signature:raise ValueError('Inputs/code changed; use a new output directory')

    def save_manifest(self):write_json(self.output/'manifest.json',self.manifest)

    def load_model(self):
        engine=Pilot.load_model(self)
        if self.trie is None:
            self.trie=AliasTrie(engine.tokenizer,self.config['aliases'])
            write_json(self.output/'alias-events.json',self.trie.metadata())
        return engine

    def score(self,record):
        # The reviewed scorer's gradients=False branch does no capture or edits.
        with torch.inference_mode():return Review.forward(self,record,gradients=False)[0]

    def generate(self,record):
        e=self.engine
        ids=torch.tensor([record['input_ids'][:record['prompt_length']]],device='cuda')
        config=e.model.generation_config.to_dict()
        config.update(do_sample=False,temperature=1.0,top_p=1.0,top_k=0)
        with torch.inference_mode():
            output=e.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                generation_config=GenerationConfig.from_dict(config),
                max_new_tokens=self.config['generation_max_new_tokens'],pad_token_id=e.tokenizer.eos_token_id)
        new_ids=output[0,ids.shape[1]:].tolist()
        eos=e.model.generation_config.eos_token_id
        eos_set=set(eos if isinstance(eos,list) else [eos])
        return {'text':e.tokenizer.decode(new_ids,skip_special_tokens=True),'token_ids':new_ids,
                'new_tokens':len(new_ids),'ended_with_eos':bool(new_ids and new_ids[-1] in eos_set),
                'hit_max_new_tokens':len(new_ids)>=self.config['generation_max_new_tokens']}

    def probe(self):
        records=[]
        for pid in self.config['probe_reference_people']:
            source=ROOT/'results/factual_recall/pilot10-v2/baseline'/pid/'eval_1.json'
            old=read_json(source)
            reference=ROOT/self.config['probe_reference']/'baseline'/pid/'eval_1.json'
            ref=read_json(reference)
            scores=self.score(old);generation=self.generate(old)
            gaps={key:abs(scores[key]-ref['scores'][key]) for key in ['canonical','alias_logmass','margin']}
            matches=generation['text']==ref['generation']
            records.append({'person_id':pid,'reference_sha256':digest(reference),
                'input_reference_sha256':digest(source),'score_gaps':gaps,'generation_matches':matches})
            if max(gaps.values())>self.config['probe_absolute_tolerance'] or not matches:
                write_json(self.output/'numerical-probe.json',records)
                raise RuntimeError(f'Pilot replication failed: {pid}')
        write_json(self.output/'numerical-probe.json',records)
        self.manifest['probe_complete']=True;self.save_manifest()
        print('Numerical/generation probe: exact pilot replication',flush=True)

    def run(self):
        with (self.output/'.stage.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            write_json(self.output/'dataset.json',self.dataset)
            write_json(self.output/'protocol.json',self.config)
            snapshots=self.output/'code';snapshots.mkdir(exist_ok=True)
            for path in [Path(__file__),ROOT/'experiments/factual_recall_pilot.py',
                         ROOT/'experiments/review_factual_recall_pilot.py',ROOT/'neuron_basis/answer_scoring.py',
                         ROOT/'neuron_basis/engine.py']:
                (snapshots/f'{path.stem}-{digest(path)}.py').write_bytes(path.read_bytes())
            self.manifest.update(status='running',started_at=datetime.now(timezone.utc).isoformat())
            self.save_manifest();started=time.perf_counter()
            try:
                e=self.load_model();self.probe()
                for person in self.people:
                    for template in self.templates:
                        key=person['qid']+'/'+template['id']
                        path=self.output/'baseline'/person['qid']/f'{template["id"]}.json'
                        if path.exists() and self.manifest['records'].get(key)==digest(path):
                            assert read_json(path)['signature']==self.signature
                            continue
                        assert all(not layer.mlp.down_proj._forward_pre_hooks for layer in e.layers)
                        prompt=template['text'].format(name=person['name'])
                        ids=e.tokenizer.encode(prompt,add_special_tokens=False)
                        positions=subject_positions(e.tokenizer,prompt,person['name'])
                        input_record={'input_ids':ids,'prompt_length':len(ids),
                                      'subject_positions':positions,'sport':person['sport']}
                        scores=self.score(input_record);generated=self.generate(input_record)
                        label=classify_answer(generated['text'])
                        record=dict(signature=self.signature,person_id=person['qid'],name=person['name'],
                            fame_stratum=person['fame_stratum'],fame_log1p=person['fame_log1p'],
                            template_id=template['id'],split=template['split'],prompt=prompt,**input_record,
                            generation=generated['text'],generation_details=generated,generated_label=label,
                            correct=label==person['sport'],classification_status='recognized' if label is not None else 'unclassified',
                            scores=scores,interventions_run=False,candidate_extraction_run=False)
                        write_json(path,record);self.manifest['records'][key]=digest(path);self.save_manifest()
                    print(f'baseline {len(self.manifest["records"])}/400 {person["name"]} {person["fame_stratum"]}',flush=True)
                assert len(self.manifest['records'])==400
                self.manifest.update(status='complete',finished_at=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds_this_invocation=time.perf_counter()-started,
                    peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3)
                self.save_manifest()
            except BaseException as exc:
                self.manifest.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                                     error=f'{type(exc).__name__}: {exc}')
                self.save_manifest();raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,default=PROTOCOL)
    p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args()
    Baseline(a.protocol,a.output).run()
