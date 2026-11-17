"""Fixed120-image evaluation. No per-prompt tuning, no automatic final-model choice."""
import argparse,csv,gc,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw
R=Path(os.environ.get('P2_ROOT','/content/drive/MyDrive/DATA266_Lab2/Part2/Dhruv Patel/pokemon'))
CLIP_REV='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+'.partial');q.write_text(json.dumps(v,indent=2,ensure_ascii=False));os.replace(q,p)

def guard():
 assert torch.cuda.is_available()
 torch.cuda.set_per_process_memory_fraction(min(1.,15*1024**3/torch.cuda.get_device_properties(0).total_memory))
 random.seed(266);np.random.seed(266);torch.manual_seed(266)

def generate():
 from diffusers import StableDiffusionPipeline,DDIMScheduler
 guard();cfg=json.loads((R/'configs/final_experiment_v1.json').read_text())
 prompts=json.loads((R/'configs/evaluation_prompts.json').read_text())
 model=json.loads((R/'manifests/base_download.json').read_text())['snapshot']
 for rank in cfg['ranks']:
  s=json.loads((R/'runs'/f'pokemon_r{rank}_v1'/'summary.json').read_text())
  assert s['status']=='complete' and s['step']==cfg['steps_per_run']
 pipe=StableDiffusionPipeline.from_pretrained(model,torch_dtype=torch.float16,variant='fp16',local_files_only=True).to('cuda')
 assert pipe.safety_checker is not None,'Required output safety checker is missing'
 pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
 pipe.set_progress_bar_config(disable=True)
 records=[]
 for label in ['base','rank4','rank16']:
  checkpoint_hash=None
  if label!='base':
   rank=int(label[4:]);folder=R/'runs'/f'pokemon_r{rank}_v1'/'adapter'
   checkpoint_hash=sha(folder/'pytorch_lora_weights.safetensors')
   pipe.load_lora_weights(str(folder),adapter_name=label);pipe.set_adapters(label)
  for p in prompts:
   for seed in cfg['inference']['seeds']:
    rel=Path('images')/label/f'{p["id"]}_seed{seed}.png';target=R/rel
    meta=target.with_suffix('.json')
    spec={'model':label,'prompt_id':p['id'],'category':p['category'],'prompt':p['prompt'],'seed':seed,'base_revision':cfg['base_revision'],'adapter_sha256':checkpoint_hash,'sampler':cfg['inference']['sampler'],'steps':cfg['inference']['steps'],'guidance_scale':cfg['inference']['guidance_scale'],'width':512,'height':512,'image_path':str(rel)}
    if target.exists() and meta.exists():
     old=json.loads(meta.read_text())
     if all(old.get(k)==v for k,v in spec.items()) and sha(target)==old.get('sha256'):
      records.append(old);continue
    generator=torch.Generator('cuda').manual_seed(seed)
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode():out=pipe(p['prompt'],num_inference_steps=spec['steps'],guidance_scale=spec['guidance_scale'],generator=generator,height=512,width=512)
    torch.cuda.synchronize()
    assert out.nsfw_content_detected is not None,'Safety check did not return a decision'
    target.parent.mkdir(parents=True,exist_ok=True)
    partial=target.with_suffix('.partial.png');out.images[0].save(partial);os.replace(partial,target)
    rec={**spec,'seconds':time.perf_counter()-start,'nsfw_flag':bool(out.nsfw_content_detected[0]),'sha256':sha(target)}
    dump(meta,rec);records.append(rec)
    dump(R/'manifests/generation_status.json',{'status':'running','completed':len(records),'total':120,'last':spec})
    print('IMAGE',len(records),label,p['id'],seed,round(rec['seconds'],2),flush=True)
  if label!='base':pipe.unload_lora_weights()
 assert len(records)==120 and len({x['image_path'] for x in records})==120
 dump(R/'manifests/generated_images.json',records)
 dump(R/'manifests/generation_status.json',{'status':'complete','count':120,'nsfw_flagged':sum(x['nsfw_flag'] for x in records)})
 # Eight fixed prompts, both seeds, three models. No cherry-picking.
 bykey={(x['model'],x['prompt_id'],x['seed']):x for x in records}
 chosen=[prompts[i] for i in [0,1,2,3,10,11,15,16]]
 canvas=Image.new('RGB',(3*256,16*282),'white');draw=ImageDraw.Draw(canvas)
 for i,p in enumerate(chosen):
  for si,seed in enumerate([0,1]):
   row=i*2+si
   for j,label in enumerate(['base','rank4','rank16']):
    with Image.open(R/bykey[label,p['id'],seed]['image_path']) as im:canvas.paste(im.resize((256,256)),(j*256,row*282+26))
    draw.text((j*256+5,row*282+5),f'{label} {p["id"]} seed{seed}',fill='black')
 (R/'metrics').mkdir(exist_ok=True)
 canvas.save(R/'metrics/eight_prompt_grid.jpg',quality=92)
 print('GENERATION_COMPLETE',flush=True)

def metrics():
 from transformers import CLIPModel,CLIPProcessor
 from torchmetrics.image.kid import KernelInceptionDistance
 import lpips
 guard();records=json.loads((R/'manifests/generated_images.json').read_text());assert len(records)==120
 test=json.loads((R/'manifests/pokemon_test_v2.json').read_text())
 train=json.loads((R/'manifests/pokemon_train_v2.json').read_text())
 def image(path):
  with Image.open(path) as im:return im.convert('RGB').copy()
 def tensor(path):
  im=ImageOps.fit(image(path),(512,512),method=Image.Resampling.BICUBIC)
  return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255
 clip=CLIPModel.from_pretrained('openai/clip-vit-base-patch32',revision=CLIP_REV).to('cuda').eval()
 proc=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32',revision=CLIP_REV)
 def embeddings(paths):
  chunks=[]
  with torch.inference_mode():
   for i in range(0,len(paths),16):
    x=proc(images=[image(p) for p in paths[i:i+16]],return_tensors='pt').to('cuda')
    z=clip.visual_projection(clip.vision_model(pixel_values=x['pixel_values']).pooler_output)
    chunks.append(torch.nn.functional.normalize(z,dim=-1).cpu())
  return torch.cat(chunks)
 img_emb=embeddings([R/x['image_path'] for x in records])
 with torch.inference_mode():
  text=proc(text=[x['prompt'] for x in records],return_tensors='pt',padding=True,truncation=True,max_length=77).to('cuda')
  z=clip.text_projection(clip.text_model(input_ids=text['input_ids'],attention_mask=text['attention_mask']).pooler_output)
  text_emb=torch.nn.functional.normalize(z,dim=-1).cpu()
 scores=100*(img_emb*text_emb).sum(-1).clamp(min=0)
 train_emb=embeddings([Path('/content/data266_part2')/x['image_path'] for x in train])
 # For each adapter, first10 of its20 domain outputs: fixed order, not selected for quality.
 mem=[]
 for label in ['rank4','rank16']:
  ids=[i for i,x in enumerate(records) if x['model']==label and x['category']=='in_domain'][:10]
  sim=img_emb[ids]@train_emb.T
  vals,nearest=sim.max(dim=1)
  for row,(idx,val,ni) in enumerate(zip(ids,vals.tolist(),nearest.tolist())):
   mem.append({'model':label,'generated':records[idx]['image_path'],'prompt':records[idx]['prompt'],'nearest_training_row':train[ni]['source_row'],'nearest_training_path':train[ni]['image_path'],'clip_cosine':val})
 dump(R/'metrics/memorization_check.json',mem)
 for label in ['rank4','rank16']:
  top=sorted([x for x in mem if x['model']==label],key=lambda x:x['clip_cosine'],reverse=True)[:3]
  canvas=Image.new('RGB',(768,3*282),'white');draw=ImageDraw.Draw(canvas)
  for i,rec in enumerate(top):
   a=image(R/rec['generated']);b=image(Path('/content/data266_part2')/rec['nearest_training_path'])
   canvas.paste(ImageOps.contain(a,(380,256)),(0,i*282+26));canvas.paste(ImageOps.contain(b,(380,256)),(384,i*282+26))
   draw.text((5,i*282+5),f'Generated | nearest train row{rec["nearest_training_row"]} cosine{rec["clip_cosine"]:.4f}',fill='black')
  canvas.save(R/f'metrics/memorization_top3_{label}.jpg',quality=92)
 del clip,proc,train_emb,text_emb;gc.collect();torch.cuda.empty_cache()
 lp=lpips.LPIPS(net='alex').to('cuda').eval()
 table=[];details=[]
 for label in ['base','rank4','rank16']:
  group=[(i,x) for i,x in enumerate(records) if x['model']==label]
  diversity=[]
  with torch.inference_mode():
   for pid in dict.fromkeys(x['prompt_id'] for _,x in group):
    pair=sorted([x for _,x in group if x['prompt_id']==pid],key=lambda x:x['seed']);assert len(pair)==2
    a=(tensor(R/pair[0]['image_path'])*2-1).unsqueeze(0).to('cuda')
    b=(tensor(R/pair[1]['image_path'])*2-1).unsqueeze(0).to('cuda')
    diversity.append(float(lp(a,b).item()))
  # Standard Inception KID, subset size20 fits the20 domain generations.
  torch.manual_seed(266)
  kid=KernelInceptionDistance(subset_size=20,subsets=50,normalize=True).to('cuda')
  with torch.inference_mode():
   for i in range(0,len(test),8):
    x=torch.stack([tensor(Path('/content/data266_part2')/q['image_path']) for q in test[i:i+8]]).to('cuda');kid.update(x,real=True)
   domain=[x for _,x in group if x['category']=='in_domain']
   assert len(domain)==20
   for i in range(0,len(domain),8):kid.update(torch.stack([tensor(R/q['image_path']) for q in domain[i:i+8]]).to('cuda'),real=False)
   km,ks=kid.compute()
  row={'model':label,'kid_mean':float(km),'kid_std':float(ks),'clip_score_100':float(scores[[i for i,_ in group]].mean()),'lpips_mean':float(np.mean(diversity)),'generation_seconds_median':float(np.median([x['seconds'] for _,x in group])),'nsfw_flags':sum(x['nsfw_flag'] for _,x in group)}
  table.append(row);print('METRICS',json.dumps(row),flush=True)
  for i,x in group:details.append({**x,'clip_score_100':float(scores[i])})
  del kid;gc.collect();torch.cuda.empty_cache()
 dump(R/'metrics/quantitative_results.json',{'rows':table,'definitions':{'kid':'Inception2048 polynomial MMD,KID torchmetrics1.8.2 / torch-fidelity0.3.0;20 generated domain images vs84 held-out,50subsets of20; noisy, can be negative.','clip':'100*max(0,cosine),openai/clip-vit-base-patch32 pinned revision'+CLIP_REV,'lpips':'AlexNet LPIPS between seeds0/1 per prompt,mean over20prompts. Higher means more perceptual variation, not necessarily better quality.','memorization':'10 predetermined domain outputs per adapter, nearest of749train images by CLIP; top3 pairs shown, not proof of no memorization.','nsfw':'StableDiffusionSafetyChecker; imperfect detector, no guarantee.'},'human_ratings':'pending real3rater blinded comparison, no fabricated judgments','final_adapter':'not selected yet'})
 dump(R/'metrics/per_image_results.json',details)
 with (R/'metrics/quantitative_table.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 print('METRICS_COMPLETE_HUMAN_RATINGS_PENDING',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['generate','metrics']);a=p.parse_args()
 if a.mode=='generate':generate()
 else:metrics()
