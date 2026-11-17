from pathlib import Path
import json,random,math,hashlib,datetime,tarfile,os
R=Path('/content/drive/MyDrive/DATA266_Lab2/Part2/Dhruv Patel/pokemon')
records=json.loads((R/'manifests/pokemon_records.json').read_text())
parent=list(range(len(records)))
def find(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
def union(i,j):
 a,b=find(i),find(j)
 if a!=b:parent[b]=a
edges=[]
for i,a in enumerate(records):
 for j in range(i):
  dist=(int(a['dhash'],16)^int(records[j]['dhash'],16)).bit_count()
  if dist<=4:
   union(i,j);edges.append({'a':a['source_row'],'b':records[j]['source_row'],'dhash_hamming':dist})
groups={}
for i,rec in enumerate(records):groups.setdefault(find(i),[]).append(rec)
gs=sorted(groups.values(),key=lambda g:min(r['source_row'] for r in g))
random.Random(266).shuffle(gs)
target=math.ceil(len(records)*.1)
# Exact test size by subset sum over whole similarity groups, independent of captions/results.
choices={0:[]}
for i,g in enumerate(gs):
 for count,subset in list(choices.items())[::-1]:
  new=count+len(g)
  if new<=target and new not in choices:choices[new]=subset+[i]
 if target in choices:break
assert target in choices
selected=set(choices[target])
test=[r for i,g in enumerate(gs) if i in selected for r in g]
train=[r for i,g in enumerate(gs) if i not in selected for r in g]
random.Random(266).shuffle(train);random.Random(266).shuffle(test)
assert len(train)+len(test)==len(records)
test_ids={r['source_row'] for r in test}
assert all((e['a'] in test_ids)==(e['b'] in test_ids) for e in edges)
for name,data in [('train',train),('test',test),('similarity_groups',[[r['source_row'] for r in g] for g in gs]),('similarity_edges',edges)]:
 (R/f'manifests/pokemon_{name}_v2.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
prompts=[];seen=set()
for rec in test:
 if rec['caption'] not in seen:
  prompts.append({'id':f'in_{len(prompts)+1:02d}','category':'in_domain','prompt':rec['caption'],'test_source_row':rec['source_row']});seen.add(rec['caption'])
 if len(prompts)==10:break
out=['A documentary photograph of a red tram on a rainy city street at night.','An oil painting of a mountain waterfall in autumn.','An architectural drawing of a minimalist public library.','A macro photograph of dew drops on a spider web.','A studio photograph of a blue ceramic teapot on a wooden table.']
comp=['Two cartoon creatures standing side by side, the left one red and the right one blue, on a plain white background.','A small yellow creature wearing a red scarf and holding a blue ball.','Three different cartoon creatures arranged in a row, a bird, a fish and a cat.','A green winged creature sitting on top of a purple cube beside a yellow sphere.','A blue aquatic creature below the water and an orange bird flying above the water.']
for cat,texts in [('out_of_domain',out),('compositional',comp)]:
 for i,s in enumerate(texts,1):prompts.append({'id':f'{cat}_{i:02d}','category':cat,'prompt':s})
assert len(prompts)==20
payload=json.dumps(prompts,indent=2,ensure_ascii=False)
(R/'configs/evaluation_prompts.json').write_text(payload)
report={'frozen_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_count':833,'exact_pixel_duplicates':0,'corrupted_images':0,'train_count':len(train),'test_count':len(test),'seed':266,'split_algorithm':'Shuffle dHash connected components with seed266; deterministic subset-sum chooses ceil10percent test images without splitting a group. Remaining images train. No semantic tuning or results used.','dhash_threshold':4,'similarity_edges':len(edges),'similarity_groups':len(gs),'caveat':'dHash is a conservative similarity heuristic, not proof of identity. Six inspected preliminary cross-split pairs were recolored same-outline butterfly/deer variants, not exact duplicates. Grouping prevents their split leakage; distinct variants retained. Other near duplicates may remain.','evaluation_prompts_sha256':hashlib.sha256(payload.encode()).hexdigest(),'license':'Dataset card declares CC-BY-NC-SA-4.0; underlying Pokemon character rights remain. Noncommercial research only.','audit_image_description':'Six white-background paired rows: butterflies726 vs727/716 share outlines but yellow/blue vs brown/orange patterns; deer607 vs605/608/606 share pose but green/orange/brown/pink coats; butterflies715 vs711 green vs orange/red. Distinct color variants, same silhouette.','training_started':False}
(R/'manifests/split_freeze_v2.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2));print('PROMPTS',payload)
