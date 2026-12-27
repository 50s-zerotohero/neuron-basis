"""Portable entry point for a NEW run of the fixed 16-person experiment.

Reuses the historical capture/ranking/mapping/intervention methods unchanged.
Replaces only the historical archive-dependent initialization with verification
of the small publication dataset. Running a model requires --run-model.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json

from .exploratory_intervention import ExploratoryPilot
from .factual_recall_pilot import ROOT,digest,read_json


class ReproductionPilot(ExploratoryPilot):
    def __init__(self,output=None):
        self.protocol_path=ROOT/'published/inputs/protocol.json'
        self.data_path=ROOT/'published/inputs/dataset.json'
        self.config=read_json(self.protocol_path)
        self.dataset=read_json(self.data_path)
        self.people=self.dataset['people'];self.templates=self.config['templates']
        self.output=Path(output or ROOT/'results/reproductions/exploratory-v5').resolve()
        if not self.output.is_relative_to((ROOT/'results/reproductions').resolve()):
            raise ValueError('Use a new output directory under results/reproductions/')
        self.engine=self.trie=None
        assert len(self.people)==16 and len(self.dataset['pairs'])==8
        assert digest(ROOT/self.config['scorer_path'])==self.config['scorer_sha256']
        self.signature=dict(dataset_sha256=digest(self.data_path),protocol_sha256=digest(self.protocol_path),
            scorer_sha256=self.config['scorer_sha256'],runner_sha256=digest(__file__),
            historical_runner_sha256=digest(ROOT/'experiments/exploratory_intervention.py'),
            score_backend_sha256=digest(ROOT/'experiments/review_factual_recall_pilot.py'),
            model_backend_sha256=digest(ROOT/'experiments/factual_recall_pilot.py'),
            baseline_backend_sha256=digest(ROOT/'experiments/cohort100_baseline.py'))
        self.output.mkdir(parents=True,exist_ok=True)
        self.manifest=read_json(self.output/'manifest.json') if (self.output/'manifest.json').exists() else dict(
            signature=self.signature,status='created',stages={},baseline_records={},interventions={})
        if self.manifest['signature']!=self.signature:
            raise ValueError('Code/inputs changed; choose a new reproduction output directory')
        self.verify_original()

    def verify_original(self):
        for relative,expected in read_json(ROOT/'published/manifest.json').items():
            assert digest(ROOT/relative)==expected,f'Publication artifact changed: {relative}'
        for person in self.people:
            for tid,path in person['selection_references'].items():
                record=read_json(ROOT/path)
                assert record['split']=='selection' and record['correct']
                assert record['name']==person['name'] and record['sport']==person['sport']

    def run(self,stages):
        snapshot=self.output/'code'/f'{Path(__file__).stem}-{digest(__file__)}.py'
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(Path(__file__).read_bytes())
        return super().run(stages)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Verify bundled inputs without loading a model')
    parser.add_argument('--run-model',action='store_true',help='Explicitly run a NEW GPU experiment')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--stages',nargs='+',choices=['evaluation','extract','mapping','intervene'],
                        default=['evaluation','extract','mapping','intervene'])
    args=parser.parse_args()
    pilot=ReproductionPilot(args.output)
    if not args.run_model:
        print(json.dumps(dict(status='inputs_verified',people=16,pairs=8,model_loaded=False,
            output=str(pilot.output.relative_to(ROOT)),next='Use --run-model only when intentionally starting a new GPU experiment'),indent=2))
        return
    pilot.run(args.stages)


if __name__=='__main__':main()
