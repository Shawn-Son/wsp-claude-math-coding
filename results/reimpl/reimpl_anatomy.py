import json, csv, torch
from safetensors import safe_open
import pathlib
root=str(pathlib.Path(__file__).resolve().parents[2])+'/'
orig=safe_open(root+'models/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors','pt')
sessions=[s['name'] for s in json.load(open(root+'analysis/sessions.json'))]
rows=[]
for s in sessions:
    ck=json.load(open(f'{root}runs/editing/{s}/checkpoint.json'))
    for t in ck['tensors']:
        with safe_open(f'{root}runs/editing/{s}/gl-work/edits/{t}.safetensors','pt') as f:
            e=f.get_tensor(list(f.keys())[0]).float()
        o=orig.get_tensor(t).float()
        d=e-o
        nz=d!=0
        sv=torch.linalg.svdvals(d.double())
        sq=sv**2; tot=sq.sum()
        if tot>0:
            c=torch.cumsum(sq,0)/tot
            k=int((c<0.99).sum().item())+1
            top=(sq[0]/tot).item()
        else: k=0; top=0.0
        if 'mlp.down_proj' in t: kind='neuron';u=torch.nonzero(nz.any(0)).flatten().tolist()
        elif 'mlp.gate_proj' in t or 'mlp.up_proj' in t: kind='neuron';u=torch.nonzero(nz.any(1)).flatten().tolist()
        elif 'self_attn.o_proj' in t: kind='head';u=sorted(set((torch.nonzero(nz.any(0)).flatten()//256).tolist()))
        else: kind='other';u=[]
        rows.append(dict(session=s,tensor=t,changed=int(nz.sum()),relative_norm=(d.norm()/o.norm()).item(),effective_rank_99=k,top_sv_share=top,unit_kind=kind,n_units=len(u),units=' '.join(map(str,u[:40]))))
with open(root+'results/reimpl/reimpl_T12.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in rows: print(r['session'],r['tensor'].replace('model.language_model.layers.','L'),r['changed'],round(r['relative_norm'],4),r['effective_rank_99'],r['n_units'],round(r['top_sv_share'],3))
