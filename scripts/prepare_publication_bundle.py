#!/usr/bin/env python3
"""Create the small publication dataset from existing local results, offline.

This preparation utility does not run a model or modify original experiments.
End users can verify/reaggregate the prepared dataset without this utility.
English documentation is maintained separately and is never regenerated here.
"""
from pathlib import Path
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/factual_recall/exploratory-intervention-v5'
PUBLIC=ROOT/'published'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    provenance={}
    def copy(source,destination):
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            assert digest(destination)==digest(source),str(destination)
        else:
            shutil.copyfile(source,destination)
        provenance[str(destination.relative_to(ROOT))]=dict(source=str(source.relative_to(ROOT)),
                                                          source_sha256=digest(source),transformation='none')
    dest=PUBLIC/'exploratory-v5'
    for name in ['dataset.json','protocol.json','candidates.json','summary.json','environment.json',
                 'checks.json','validation.json','alias-events.json',
                 'baseline64.csv','intervention-conditions.csv','effects-by-input.csv',
                 'effects-by-person.csv','effects-by-pair.csv','group-descriptive.csv',
                 'answer-effects.csv','secondary-margin-effects.csv','neuron-lens-mapping.csv']:
        copy(SOURCE/name,dest/name)
    for folder in ['baseline','interventions','restoration','figures']:
        for source in sorted((SOURCE/folder).rglob('*')):
            if source.is_file():copy(source,dest/source.relative_to(SOURCE))
    for source in sorted((SOURCE/'mapping').glob('*.json')):
        card=json.loads(source.read_text())
        card['evidence'].pop('acts',None)
        card['publication_note']='Activation-context excerpts omitted; labels, readouts and observations retained.'
        card['original_card_sha256']=digest(source)
        target=dest/'mapping'/source.name
        write(target,card)
        provenance[str(target.relative_to(ROOT))]=dict(source=str(source.relative_to(ROOT)),
            source_sha256=digest(source),transformation='evidence.acts omitted; publication metadata added')
    dataset=json.loads((SOURCE/'dataset.json').read_text())
    for person in dataset['people']:
        for template,reference in person['selection_references'].items():
            target=PUBLIC/'inputs/reference-selection'/person['qid']/f'{template}.json'
            copy(ROOT/reference,target)
            person['selection_references'][template]=str(target.relative_to(ROOT))
    dataset['publication_note']='Same 16 people/order/pairs; only selection-reference paths changed for distribution.'
    write(PUBLIC/'inputs/dataset.json',dataset)
    provenance['published/inputs/dataset.json']=dict(source='results/factual_recall/exploratory-intervention-v5/dataset.json',
        source_sha256=digest(SOURCE/'dataset.json'),transformation='selection_references paths rewritten; note added')
    copy(SOURCE/'protocol.json',PUBLIC/'inputs/protocol.json')
    histories={
        'cohort100-baseline-v1/answers400.csv':'cohort100-answers400.csv',
        'cohort100-baseline-v1/person-summary.csv':'cohort100-person-summary.csv',
        'cohort100-baseline-v1/by-sport-fame.csv':'cohort100-by-sport-fame.csv',
        'supplement-title-audit-v2/summary.json':'title-audit-summary.json',
        'supplement-expansion-screening-v4/answers204.csv':'additional-answers204.csv',
        'supplement-expansion-screening-v4/summary.json':'additional-screening-summary.json'}
    for source,target in histories.items():copy(ROOT/'results/factual_recall'/source,PUBLIC/'history'/target)
    figprov=json.loads((ROOT/'images/neuron-basis-recall/image-edit-provenance-v2.json').read_text())
    figprov.pop('original_attachment',None)
    figprov['original_reference']='images/neuron-basis-recall/original-reference.png'
    write(PUBLIC/'figure-provenance.json',figprov)
    write(PUBLIC/'source-provenance.json',provenance)
    write(PUBLIC/'manifest.json',{str(p.relative_to(ROOT)):digest(p) for p in sorted(PUBLIC.rglob('*'))
                                if p.is_file() and p.name!='manifest.json'})
    # Keep curated English documents independent of raw-data export. In
    # particular, rerunning this utility must not overwrite translations with
    # the Japanese historical report or Zenn source.
    print(json.dumps(dict(files=len(provenance),public_bytes=sum(p.stat().st_size for p in PUBLIC.rglob('*') if p.is_file()),
                          new_model_experiments=0),ensure_ascii=False))


if __name__=='__main__':main()
