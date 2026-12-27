"""Download only the pinned Qwen3-4B J-lens and fit metadata."""
from pathlib import Path
from huggingface_hub import hf_hub_download
root=Path(__file__).resolve().parents[1]/'data/jlens'
repo='neuronpedia/jacobian-lens';revision='725c0b375bb3b5a8b3a2883744c59ab34bd7145a'
for file in ['config.yaml','Qwen3-4B_jacobian_lens.pt']:
    print(hf_hub_download(repo,'qwen3-4b/jlens/Salesforce-wikitext/'+file,revision=revision,local_dir=root))
