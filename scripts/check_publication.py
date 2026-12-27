#!/usr/bin/env python3
"""Inspect the explicit file list for the private publication-preparation commit."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[1]
DOCS=['AGENT_GUIDE.md','REPRODUCIBILITY.md','DATA.md','RESULTS.md','ARTICLE.md','PUBLICATION_REVIEW.md',
      'publication-file-list.csv','publication-checks.json','local-lab-guide.md']


def files():
    result={ROOT/x for x in ['.gitattributes','.gitignore','AGENTS.md','CLAUDE.md','README.md','LICENSE','THIRD_PARTY_NOTICES.md','pyproject.toml','pytest.ini','uv.lock']}
    for folder,pattern in [('neuron_basis','*.py'),('experiments','*.py'),('scripts','*.py'),('scripts','*.sh'),('tests','*.py')]:
        result.update((ROOT/folder).glob(pattern))
    result.update(p for p in (ROOT/'web').rglob('*') if p.is_file())
    result.update(p for p in (ROOT/'published').rglob('*') if p.is_file())
    result.update(ROOT/'docs'/x for x in DOCS)
    result.add(ROOT/'experiments/README.md')
    result.update(ROOT/'data'/x for x in ['README.md','JLENS.md'])
    result.update(ROOT/'data/factual_recall'/x for x in ['pilot10.json','pilot10-protocol.json',
        'pilot10-protocol-v2.json','pilot10-protocol-v3.json','pilot10-errata.json'])
    result.add(ROOT/'articles/neuron-basis-recall.md')
    result.add(ROOT/'exports/neuron-basis-recall.pdf')
    result.update(ROOT/'images/neuron-basis-recall'/x for x in ['README.md','residual-workspace-v2.png',
        'swiglu-jlens-v2.png','fixed-output-direction.png','fixed-output-direction.svg',
        'original-reference.png','image-edit-prompts-v2.json'])
    return sorted(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list',action='store_true')
    args=parser.parse_args();planned=files()
    if args.list:
        print('\n'.join(str(p.relative_to(ROOT)) for p in planned));return
    members={str(p.relative_to(ROOT)) for p in planned}
    bad=[];links=[];total=0
    tokens=re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}|-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----)')
    for p in planned:
        if p.name in ['publication-file-list.csv','publication-checks.json']:continue
        assert p.is_file(),p
        relative=str(p.relative_to(ROOT));size=p.stat().st_size;total+=size
        if size>10_000_000 or p.suffix in ['.pt','.pth','.safetensors','.parquet','.bin','.gguf','.onnx','.ttf','.ttc']:
            bad.append(relative+': forbidden type/size')
        if p.suffix not in ['.png','.pdf']:
            text=p.read_text()
            if tokens.search(text):bad.append(relative+': credential-like content')
            if re.search(r'/(?:home|Users)/[^/\s)]+/',text) or re.search(r'/mnt/[a-z]/\x55sers/[^/\s)]+/',text):
                bad.append(relative+': personal absolute path')
            if p.suffix=='.md':
                for target in re.findall(r'\]\(([^)]+)\)',text):
                    if '://' in target or target.startswith('#'):continue
                    dest=(ROOT/target.lstrip('/')) if target.startswith('/') else (p.parent/target)
                    dest=dest.resolve()
                    if not dest.is_relative_to(ROOT) or str(dest.relative_to(ROOT)) not in members:
                        links.append(dict(source=relative,target=target))
    if bad or links:
        print(json.dumps(dict(file_issues=bad,missing_local_links=links),ensure_ascii=False,indent=2))
        raise SystemExit(1)
    rows=[]
    for p in planned:
        if p.name in ['publication-file-list.csv','publication-checks.json']:continue
        rows.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    with (ROOT/'docs/publication-file-list.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);writer.writeheader();writer.writerows(rows)
    result=dict(status='passed',payload_files=len(rows),payload_bytes=total,
        maximum_file_bytes=max(r['bytes'] for r in rows),
        excluded=['model weights','all-layer tensors','complete catalog','J-Lens fit binary',
                  'full frozen archives','API caches','personal local previews','activation-context excerpts'],
        local_links_valid=True,credential_patterns_found=0,personal_absolute_paths_found=0,
        repository_visibility_expected='private',license='MIT for original code; third-party terms retained',
        additional_model_experiments=0)
    (ROOT/'docs/publication-checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
