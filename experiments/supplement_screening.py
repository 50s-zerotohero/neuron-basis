"""Screen the fixed 320-person Q1/Q4 frame on selection prompts only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

import torch

from neuron_basis.answer_scoring import classify_answer
from .cohort100_baseline import Baseline
from .factual_recall_pilot import ROOT, digest, read_json, write_json, subject_positions

PROTOCOL=ROOT/'data/factual_recall/supplement-screening-v1/protocol.json'
OUTPUT=ROOT/'results/factual_recall/supplement-screening-v1'


class Screening(Baseline):
    def __init__(self,protocol,output):
        self.protocol_path=protocol;self.config=read_json(protocol);self.output=output
        self.data_path=ROOT/self.config['roster_path'];self.dataset=read_json(self.data_path)
        self.people=self.dataset['people'];self.templates=self.config['templates']
        assert len(self.people)==320 and len({p['qid'] for p in self.people})==320
        assert {t['id'] for t in self.templates}=={'select_1','select_2'}
        assert all(t['split']=='selection' for t in self.templates)
        assert self.config['authorization']['screening_approved']
        assert not self.config['authorization']['heldout_evaluation_approved_this_stage']
        assert digest(self.data_path)==self.config['roster_sha256']
        assert digest(ROOT/self.config['scorer_path'])==self.config['scorer_sha256']
        self.preserved_path=protocol.parent/'preserved-original.json'
        self.verify_original()
        prior=read_json(ROOT/'results/factual_recall/cohort100-baseline-v1/manifest.json')
        assert not {p['qid'] for p in self.people}.intersection(k.split('/')[0] for k in prior['records'])
        self.engine=None;self.trie=None
        self.signature={'dataset_sha256':digest(self.data_path),'protocol_sha256':digest(protocol),
            'scorer_sha256':self.config['scorer_sha256'],'runner_sha256':digest(__file__),
            'baseline_backend_sha256':digest(ROOT/'experiments/cohort100_baseline.py'),
            'review_backend_sha256':digest(ROOT/'experiments/review_factual_recall_pilot.py'),
            'pilot_backend_sha256':digest(ROOT/'experiments/factual_recall_pilot.py')}
        output.mkdir(parents=True,exist_ok=True)
        self.manifest=read_json(output/'manifest.json') if (output/'manifest.json').exists() else {
            'signature':self.signature,'status':'created','created_at':datetime.now(timezone.utc).isoformat(),
            'records':{},'heldout_inputs_run':0,'interventions_run':False,'candidate_extraction_run':False}
        if self.manifest['signature']!=self.signature:raise ValueError('Frozen inputs/code changed')

    def verify_original(self):
        for path,expected in read_json(self.preserved_path).items():
            if digest(ROOT/path)!=expected:raise ValueError(f'Original data changed: {path}')

    def run(self):
        with (self.output/'.stage.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            write_json(self.output/'dataset.json',self.dataset);write_json(self.output/'protocol.json',self.config)
            write_json(self.output/'preserved-original.json',read_json(self.preserved_path))
            snapshots=self.output/'code';snapshots.mkdir(exist_ok=True)
            for path in [Path(__file__),ROOT/'experiments/cohort100_baseline.py',
                ROOT/'experiments/review_factual_recall_pilot.py',ROOT/'experiments/factual_recall_pilot.py',
                ROOT/'neuron_basis/answer_scoring.py',ROOT/'neuron_basis/supplement_screening.py']:
                (snapshots/f'{path.stem}-{digest(path)}.py').write_bytes(path.read_bytes())
            self.manifest.update(status='running',started_at=datetime.now(timezone.utc).isoformat())
            self.save_manifest();started=time.perf_counter()
            try:
                engine=self.load_model();self.probe()
                for number,person in enumerate(self.people,1):
                    for template in self.templates:
                        key=person['qid']+'/'+template['id']
                        path=self.output/'screening'/person['qid']/f'{template["id"]}.json'
                        if path.exists() and self.manifest['records'].get(key)==digest(path):
                            assert read_json(path)['signature']==self.signature
                            continue
                        assert all(not layer.mlp.down_proj._forward_pre_hooks for layer in engine.layers)
                        prompt=template['text'].format(name=person['name'])
                        ids=engine.tokenizer.encode(prompt,add_special_tokens=False)
                        positions=subject_positions(engine.tokenizer,prompt,person['name'])
                        inputs=dict(input_ids=ids,prompt_length=len(ids),subject_positions=positions,sport=person['sport'])
                        scores=self.score(inputs);generated=self.generate(inputs)
                        label=classify_answer(generated['text'])
                        record={**inputs,'signature':self.signature,'person_id':person['qid'],'name':person['name'],
                            'fame_stratum':person['fame_stratum'],'fame_log1p':person['fame_log1p'],
                            'template_id':template['id'],'split':'selection','prompt':prompt,
                            'generation':generated['text'],'generation_details':generated,'generated_label':label,
                            'correct':label==person['sport'],'classification_status':'recognized' if label is not None else 'unclassified',
                            'scores':scores,'interventions_run':False,'candidate_extraction_run':False}
                        write_json(path,record);self.manifest['records'][key]=digest(path);self.save_manifest()
                    if number%10==0:print(f'screening {number}/320 people; {len(self.manifest["records"])}/640 responses',flush=True)
                assert len(self.manifest['records'])==640
                self.verify_original()
                self.manifest.update(status='complete',finished_at=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds_this_invocation=time.perf_counter()-started,
                    peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3,original_data_unchanged=True)
                self.save_manifest()
            except BaseException as exc:
                self.manifest.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                    error=f'{type(exc).__name__}: {exc}')
                self.save_manifest();raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,default=PROTOCOL)
    p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args()
    Screening(a.protocol,a.output).run()
