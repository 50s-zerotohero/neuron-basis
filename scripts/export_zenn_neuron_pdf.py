#!/usr/bin/env python3
"""Export the current Zenn draft as a Japanese A4 PDF; no model calls.

Requires the local archived Japanese draft (excluded from Git), MarkdownIt,
BeautifulSoup, PyYAML, fontTools, Playwright/Chromium and PyMuPDF. PDF verification
and page previews are written alongside the output.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re

from bs4 import BeautifulSoup
from fontTools.ttLib import TTFont
from markdown_it import MarkdownIt
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
import pymupdf
import yaml

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'articles/neuron-basis-recall.md'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_html(output):
    raw=SOURCE.read_text()
    _,front,body=raw.split('---',2)
    meta=yaml.safe_load(front)
    assert meta['published'] is False
    body=body.lstrip('\n')
    equation=r'\text{ニューロンの寄与} = a(x)\,\mathbf{w}'
    expressions=re.findall(r'\$\$(.*?)\$\$',body,re.S)
    assert [x.strip() for x in expressions]==[equation], expressions
    body=re.sub(r'\$\$.*?\$\$', '\n\nPDFDISPLAYEQUATION\n\n', body, flags=re.S)
    formulas={r'a(x)':'<span class="variable">a</span>(<span class="variable">x</span>)',
              r'\mathbf{w}':'<span class="vector">w</span>'}
    def inline(match):
        assert match[1] in formulas,match[1]
        return formulas[match[1]]
    body=re.sub(r'\$([^$\n]+)\$',inline,body)
    rendered=MarkdownIt('commonmark',{'html':True}).enable('table').render(body)
    rendered=rendered.replace('<p>PDFDISPLAYEQUATION</p>',
        '<div class="math">ニューロンの寄与 = '+formulas['a(x)']+' '+formulas[r'\mathbf{w}']+'</div>')
    soup=BeautifulSoup(rendered,'html.parser')
    image_sources=[]
    for img in list(soup.find_all('img')):
        path=ROOT/img['src'].lstrip('/')
        assert path.is_file(),path
        image_sources.append({'path':str(path.relative_to(ROOT)),'sha256':digest(path)})
        img['src']='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
        img['decoding']='sync'
        parent=img.parent
        caption=parent.find('em')
        assert parent.name=='p' and caption is not None
        fig=soup.new_tag('figure')
        fig.append(img.extract())
        caption=caption.extract();caption.name='figcaption'
        fig.append(caption)
        parent.replace_with(fig)
    assert len(image_sources)==3
    fonts=Path('/tmp/neuron-pdf-fonts');fonts.mkdir(exist_ok=True)
    for source,name in [('/mnt/c/Windows/Fonts/meiryo.ttc','regular'),('/mnt/c/Windows/Fonts/meiryob.ttc','bold')]:
        target=fonts/f'{name}.ttf'
        if not target.exists():
            font=TTFont(source,fontNumber=0);font.save(target);font.close()
    css='''
@font-face {font-family:PdfJapanese;src:url("REGULARFONT");font-weight:400}
@font-face {font-family:PdfJapanese;src:url("BOLDFONT");font-weight:700}
* {box-sizing:border-box}
html {font-family:PdfJapanese,sans-serif;color:#203044;background:white;font-size:10.4pt}
body {margin:0;line-height:1.78;line-break:strict;overflow-wrap:anywhere}
.eyebrow {font-size:9pt;color:#607185;letter-spacing:.06em;margin:0 0 12px}
h1 {font-size:21pt;line-height:1.5;margin:0 0 24px;padding-bottom:16px;border-bottom:3px solid #3476ad}
h2 {font-size:14pt;line-height:1.55;border-bottom:1px solid #b9c9d9;margin:27px 0 12px;padding-bottom:6px}
h3 {font-size:11.5pt;line-height:1.6;margin:22px 0 10px}
h1,h2,h3 {break-after:avoid;page-break-after:avoid}
p {margin:0 0 11px;orphans:3;widows:3}
strong {font-weight:700;color:#162e47}
a {color:#17669c;text-decoration:underline;text-underline-offset:2px;overflow-wrap:anywhere}
ul,ol {padding-left:1.6em;margin:9px 0 16px}
li {padding-left:.15em;margin:5px 0;orphans:2;widows:2}
li p {margin-bottom:6px}
figure {margin:18px 0 20px;break-inside:avoid;page-break-inside:avoid;text-align:center}
figure img {max-width:100%;max-height:158mm;width:auto;height:auto;display:block;margin:0 auto}
figcaption {font-size:8.5pt;line-height:1.65;text-align:left;color:#536378;margin-top:9px}
table {width:100%;border-collapse:collapse;margin:14px 0 19px;font-size:8.9pt;line-height:1.65;break-inside:avoid;page-break-inside:avoid}
thead {display:table-header-group}
tr {break-inside:avoid;page-break-inside:avoid}
th,td {border:1px solid #c8d2dc;padding:7px 9px;vertical-align:top;overflow-wrap:anywhere}
th {background:#edf3f9;font-weight:700;text-align:left}
tbody tr:nth-child(even) {background:#f8fafc}
code {font-family:PdfJapanese,monospace;font-size:.92em;background:#eef2f6;padding:1px 3px;border-radius:3px;white-space:normal}
pre {font-family:PdfJapanese,monospace;font-size:9.5pt;background:#f0f4f8;border-left:3px solid #7c9ebc;padding:12px 16px;break-inside:avoid;white-space:pre-wrap}
pre code {padding:0;background:none;white-space:pre-wrap}
.math {font-size:15pt;text-align:center;margin:20px 0 23px;break-inside:avoid}
.variable {font-family:serif;font-style:italic}
.vector {font-family:serif;font-weight:bold;font-style:italic}
@media print {body {-webkit-print-color-adjust:exact;print-color-adjust:exact}}
'''.replace('REGULARFONT',(fonts/'regular.ttf').as_uri()).replace('BOLDFONT',(fonts/'bold.ttf').as_uri())
    doc='<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>'+html.escape(meta['title'])+'</title><style>'+css+'</style></head><body>'
    doc+='<div class="eyebrow">Zenn 記事下書き</div><h1>'+html.escape(meta['title'])+'</h1>'+str(soup)+'</body></html>'
    path=output.with_suffix('.html');path.write_text(doc)
    return path,meta,image_sources


def normalize(text):
    import unicodedata
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',text))


def validate(pdf,html_path,source_hash,image_sources,browser_version):
    doc=pymupdf.open(pdf)
    pages=list(doc)
    assert len(pages)>=2
    # Page-number footers can interrupt paragraphs continued on the next page.
    # Remove only those standalone footer lines before checking text continuity.
    text='\n'.join(re.sub(r'(?m)^\s*\d+\s*/\s*\d+\s*$','',p.get_text()) for p in pages)
    full=normalize(text)
    soup=BeautifulSoup(html_path.read_text(),'html.parser')
    checked=0;missing=[]
    for block in soup.body.find_all(['h1','h2','h3','p','li','td','th','figcaption','pre','div']):
        if block.name=='div' and block.get('class')!=['math']:continue
        expected=normalize(block.get_text())
        if len(expected)>7:
            checked+=1
            if expected not in full:missing.append(block.get_text()[:150])
    assert not missing,missing
    assert '\ufffd' not in text
    image_refs={im[0] for p in pages for im in p.get_images()}
    assert len(image_refs)>=3
    links=[link for p in pages for link in p.get_links() if link.get('uri')]
    assert len(links)>10
    qa=pdf.parent/(pdf.stem+'-preview');qa.mkdir(exist_ok=True)
    thumbs=[]
    figure_pages=[]
    for i,page in enumerate(pages):
        page_text=normalize(page.get_text())
        pix=page.get_pixmap(matrix=pymupdf.Matrix(.52,.52),alpha=False)
        thumb=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
        thumbs.append(thumb)
        if page.get_images():figure_pages.append(i+1)
        if i==0 or page.get_images():
            page.get_pixmap(matrix=pymupdf.Matrix(1.25,1.25),alpha=False).save(qa/f'page-{i+1:02d}.png')
    w=max(im.width for im in thumbs);h=max(im.height for im in thumbs)+26
    cols=3;sheet=Image.new('RGB',(cols*(w+16)+16,((len(thumbs)+cols-1)//cols)*(h+16)+16),'#d8dfe7')
    draw=ImageDraw.Draw(sheet)
    for i,im in enumerate(thumbs):
        x=16+(i%cols)*(w+16);y=16+(i//cols)*(h+16)
        draw.text((x+4,y+4),f'Page {i+1}',fill='#182638')
        sheet.paste(im,(x,y+23))
    sheet.save(qa/'contact-sheet.png')
    (qa/'extracted-text.txt').write_text(text)
    result=dict(status='passed',created_at=datetime.now(timezone.utc).isoformat(),
        source=str(SOURCE.relative_to(ROOT)),source_sha256=source_hash,pdf_sha256=digest(pdf),
        pages=len(pages),pdf_bytes=pdf.stat().st_size,source_text_blocks_verified=checked,
        image_xobjects=len(image_refs),figure_pages=figure_pages,external_pdf_links=len(links),
        browser_version=browser_version,source_images=image_sources,new_model_experiments=0)
    pdf.with_suffix('.checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    doc.close()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'exports/neuron-basis-recall.pdf')
    args=parser.parse_args();output=args.output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    source_hash=digest(SOURCE)
    html_path,meta,images=build_html(output)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
        page=browser.new_page(viewport={'width':900,'height':1200})
        page.route('http://**/*',lambda route:route.abort())
        page.route('https://**/*',lambda route:route.abort())
        page.goto(html_path.as_uri(),wait_until='load')
        page.evaluate('document.fonts.ready')
        assert page.locator('img').evaluate_all('(imgs)=>imgs.every(i=>i.complete&&i.naturalWidth>0)')
        loaded=page.evaluate('Array.from(document.fonts).filter(f=>f.family==="PdfJapanese").map(f=>f.status)')
        assert len(loaded)==2 and all(x=='loaded' for x in loaded),loaded
        page.emulate_media(media='print')
        page.pdf(path=str(output),format='A4',print_background=True,
                 margin={'top':'16mm','bottom':'18mm','left':'18mm','right':'18mm'},
                 display_header_footer=True,header_template='<span></span>',
                 footer_template='<div style="width:100%;font-size:8px;color:#687589;text-align:center"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
                 tagged=True,outline=True)
        version=browser.version;browser.close()
    assert digest(SOURCE)==source_hash
    result=validate(output,html_path,source_hash,images,version)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
