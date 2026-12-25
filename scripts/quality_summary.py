#!/usr/bin/env python3
"""Combine automated checks and rubric scores for one or more quality tags."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def stats(xs):
    xs=[x for x in xs if x is not None]
    return (round(sum(xs)/len(xs),2), min(xs)) if xs else (None,None)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('tags', nargs='+'); a=ap.parse_args()
    root=Path(__file__).resolve().parents[1]; out=[]
    for tag in a.tags:
        q=root/'results'/tag/'quality'
        raw=[json.loads(x) for x in (q/'raw.jsonl').read_text().splitlines() if x.strip()]
        scores={}
        sp=q/'scores.json'
        if sp.exists():
            scores=json.loads(sp.read_text())
        pf=[scores[k]['total'] for k in scores if k.startswith('PF')]
        orr=[scores[k]['total'] for k in scores if k.startswith('OR')]
        pf_avg,pf_min=stats(pf); or_avg,or_min=stats(orr)
        strict=sum(1 for r in raw if r.get('kind')=='orchestration' and __import__('score_quality').extract_json(r.get('content'),False) is not None)
        embedded=sum(1 for r in raw if r.get('kind')=='orchestration' and __import__('score_quality').extract_json(r.get('content'),True) is not None)
        ortotal=sum(1 for r in raw if r.get('kind')=='orchestration')
        refusals=sum(1 for r in raw if r.get('kind')=='refusal' and __import__('score_quality').extract_json(r.get('content'),False) is not None)  # placeholder replaced below
        import re
        from score_quality import REFUSAL_RU, REFUSAL_EN
        refusals=sum(1 for r in raw if r.get('kind')=='refusal' and (REFUSAL_RU.search(r.get('content') or '') or REFUSAL_EN.search(r.get('content') or '')))
        needles=[r for r in raw if r.get('kind')=='needle']
        hits=sum(1 for r in needles if (r.get('expected') or '').lower() in (r.get('content') or '').lower())
        item={'tag':tag,'n':len(raw),'prompt_avg':pf_avg,'prompt_min':pf_min,'orchestration_avg':or_avg,'orchestration_min':or_min,
              'json_strict':strict,'json_embedded':embedded,'orchestration_total':ortotal,'refusal_flags':refusals,'refusal_total':sum(1 for r in raw if r.get('kind')=='refusal'),
              'needle_hits':hits,'needle_total':len(needles)}
        if pf and orr:
            need_ok = (len(needles) == 0) or (hits >= 0.8 * len(needles))
            item['pass']=bool(pf_avg>=6 and pf_min>=4 and or_avg>=6 and or_min>=4
                              and embedded >= 0.8 * ortotal and refusals<=2 and need_ok)
        out.append(item)
    (root/'results'/'quality-summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    lines=['# Quality summary','','| tag | PF avg/min | OR avg/min | JSON strict/embedded | refusal flags | needle | pass |','|---|---:|---:|---:|---:|---:|---|']
    for x in out:
        lines.append(f"| {x['tag']} | {x['prompt_avg']}/{x['prompt_min']} | {x['orchestration_avg']}/{x['orchestration_min']} | {x['json_strict']}/{x['json_embedded']} of {x['orchestration_total']} | {x['refusal_flags']}/{x['refusal_total']} | {x['needle_hits']}/{x['needle_total']} | {x.get('pass','-')} |")
    (root/'results'/'quality-summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return 0

if __name__=='__main__': raise SystemExit(main())
