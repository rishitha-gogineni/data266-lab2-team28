"""Independent DATA266 Part2: fixed preprocessing, latent-distribution cache, equal-budget LoRA.
Checkpoint only adapters plus optimizer/scheduler/scaler/RNG, never duplicate base weights.
"""
import argparse,contextlib,datetime,gc,hashlib,json,math,os,random,re,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageOps
from diffusers import AutoencoderKL,UNet2DConditionModel,DDPMScheduler,StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from transformers import CLIPTextModel,CLIPTokenizer
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import save_file,load_file

ROOT=Path(os.environ.get('P2_ROOT','/content/drive/MyDrive/DATA266_Lab2/Part2/Dhruv Patel/pokemon'))
LOCAL=Path('/content/data266_part2')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False));os.replace(tmp,p)

def seed(n):
 random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def gpu_guard():
 assert torch.cuda.is_available(),'CUDA GPU required'
 torch.cuda.set_per_process_memory_fraction(min(1.,15*1024**3/torch.cuda.get_device_properties(0).total_memory))
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False

def modelpath():
 d=json.loads((ROOT/'manifests/base_download.json').read_text())
 assert d['status']=='complete'
 return d['snapshot']

def cache():
 gpu_guard();seed(266);started=time.perf_counter()
 manifest=ROOT/'manifests/pokemon_train_v2.json';rows=json.loads(manifest.read_text())
 assert (ROOT/'manifests/split_freeze_v2.json').exists()
 # Restore dataset assets from verified archive if Colab runtime was replaced.
 if not all((LOCAL/r['image_path']).is_file() for r in rows):
  import tarfile
  arch=ROOT/'data/pokemon_clean_source_images.tar'
  expected=json.loads((ROOT/'manifests/pokemon_archive.json').read_text())['sha256']
  assert sha(arch)==expected,'Data archive checksum mismatch'
  with tarfile.open(arch) as t:t.extractall(LOCAL,filter='data')
 vae=AutoencoderKL.from_pretrained(modelpath(),subfolder='vae',variant='fp16',torch_dtype=torch.float16,local_files_only=True).to('cuda').eval()
 tok=CLIPTokenizer.from_pretrained(modelpath(),subfolder='tokenizer',local_files_only=True)
 text=CLIPTextModel.from_pretrained(modelpath(),subfolder='text_encoder',variant='fp16',torch_dtype=torch.float16,local_files_only=True).to('cuda').eval()
 means=[];stds=[];embeds=[]
 with torch.inference_mode():
  for offset in range(0,len(rows),4):
   batch=rows[offset:offset+4];ims=[]
   for r in batch:
    with Image.open(LOCAL/r['image_path']) as im:
     rgb=im.convert('RGB')
     check=hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
     assert check==r['pixel_sha256'],'Image/manifest mismatch'
     rgb=ImageOps.fit(rgb,(512,512),method=Image.Resampling.BICUBIC)
     ims.append(torch.from_numpy(np.asarray(rgb).copy()).permute(2,0,1).float()/127.5-1)
   x=torch.stack(ims).to('cuda',dtype=torch.float16)
   posterior=vae.encode(x).latent_dist
   means.append((posterior.mean*vae.config.scaling_factor).cpu())
   stds.append((posterior.std*vae.config.scaling_factor).cpu())
   ids=tok([r['caption'] for r in batch],padding='max_length',max_length=tok.model_max_length,truncation=True,return_tensors='pt').input_ids.to('cuda')
   embeds.append(text(ids)[0].cpu())
   if offset%100==0:print('CACHE',offset,'/',len(rows),flush=True)
 data={'mean':torch.cat(means),'std':torch.cat(stds),'emb':torch.cat(embeds),'source_rows':[r['source_row'] for r in rows],'manifest_sha256':sha(manifest),'base_revision':'451f4fe16113bff5a5d2269ed5ad43b0592e9a14','preprocess':'RGB bicubic center-fit512, no flip; posterior mean/std cached, fresh posterior sample each microbatch'}
 path=LOCAL/'train_cache_v1.pt';torch.save(data,path)
 (ROOT/'data').mkdir(exist_ok=True);dest=ROOT/'data/train_cache_v1.pt'
 shutil.copyfile(path,str(dest)+'.partial');assert sha(path)==sha(str(dest)+'.partial');os.replace(str(dest)+'.partial',dest)
 info={'status':'complete','path':str(dest),'sha256':sha(dest),'train_count':len(rows),'seconds':time.perf_counter()-started,'manifest_sha256':sha(manifest),'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3}
 dump(ROOT/'manifests/cache_v1.json',info);print(json.dumps(info),flush=True)

def checkpoint(run,unet,opt,sched,scaler,step,config,elapsed):
 out=run/'checkpoints'/f'step_{step:06d}';out.mkdir(parents=True,exist_ok=False)
 save_file({k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(unet).items()},str(out/'adapter.safetensors'))
 state={'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
 torch.save(state,out/'training_state.pt')
 dump(out/'progress.json',{'step':step,'config':config,'elapsed_seconds':elapsed})
 checks={p.name:sha(p) for p in out.iterdir() if p.is_file()}
 dump(out/'COMPLETE.json',checks)
 # COMPLETE is written last. Any directory without it is ignored on resume.
 for name,digest in checks.items():assert sha(out/name)==digest,'Checkpoint write verification failed'
 dump(run/'latest_checkpoint.json',{'path':str(out),'step':step,'verified':True})
 print('CHECKPOINT',step,str(out),flush=True)
 return out

def train(a):
 gpu_guard();seed(266)
 config={'trainer_sha256':sha(__file__),'seed':266,'rank':a.rank,'lora_alpha':a.rank,'learning_rate':1e-4,'max_steps':a.max_steps,'effective_batch':4,'microbatch':4,'resolution':512,'warmup_steps':100,'gradient_checkpointing':True,'mixed_precision':'fp16','weight_decay':.01,'max_grad_norm':1.,'targets':['to_q','to_k','to_v','to_out.0'],'train_manifest_sha256':sha(ROOT/'manifests/pokemon_train_v2.json'),'cache_sha256':json.loads((ROOT/'manifests/cache_v1.json').read_text())['sha256']}
 assert re.fullmatch('[A-Za-z0-9_-]+',a.run)
 run=ROOT/'runs'/a.run;run.mkdir(parents=True,exist_ok=True)
 if not a.resume:
  assert not (run/'config.json').exists(),'Existing run: use explicit resume instead of overwriting'
  dump(run/'config.json',config)
 else:assert json.loads((run/'config.json').read_text())==config,'Resume config mismatch'
 cachefile=LOCAL/'train_cache_v1.pt'
 if not cachefile.exists() or sha(cachefile)!=config['cache_sha256']:
  shutil.copyfile(ROOT/'data/train_cache_v1.pt',cachefile)
 assert sha(cachefile)==config['cache_sha256']
 data=torch.load(cachefile,map_location='cpu',weights_only=True)
 assert data['manifest_sha256']==config['train_manifest_sha256']
 means=data['mean'].to('cuda');stds=data['std'].to('cuda');emb=data['emb'].to('cuda');n=len(means)
 unet=UNet2DConditionModel.from_pretrained(modelpath(),subfolder='unet',variant='fp16',torch_dtype=torch.float16,local_files_only=True)
 unet.requires_grad_(False)
 unet.add_adapter(LoraConfig(r=a.rank,lora_alpha=a.rank,init_lora_weights='gaussian',target_modules=config['targets']))
 for p in unet.parameters():
  if p.requires_grad:p.data=p.data.float()
 unet.to('cuda');unet.enable_gradient_checkpointing();unet.train()
 params=[p for p in unet.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.999),weight_decay=.01,eps=1e-8)
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1.,(s+1)/100.))
 scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
 noise_sched=DDPMScheduler.from_pretrained(modelpath(),subfolder='scheduler',local_files_only=True)
 assert noise_sched.config.prediction_type=='epsilon'
 step=0;elapsed_before=0.
 # Reset noise stream after adapter initialization so both ranks see identical sample/noise schedules.
 seed(266)
 if a.resume:
  cp=Path(a.resume);checks=json.loads((cp/'COMPLETE.json').read_text())
  for name,digest in checks.items():assert sha(cp/name)==digest,'Corrupt checkpoint'
  meta=json.loads((cp/'progress.json').read_text());assert meta['config']==config
  set_peft_model_state_dict(unet,load_file(str(cp/'adapter.safetensors')))
  state=torch.load(cp/'training_state.pt',map_location='cpu',weights_only=False)  # only our checksummed local checkpoint
  opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
  torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
  step=meta['step'];elapsed_before=meta['elapsed_seconds']
  print('RESUMED',step,flush=True)
 def indices(s):
  offset=s*4;ids=[]
  while len(ids)<4:
   epoch,pos=divmod(offset,n)
   order=np.random.default_rng(266+epoch).permutation(n)
   take=min(4-len(ids),n-pos);ids.extend(order[pos:pos+take].tolist());offset+=take
  return torch.tensor(ids,device='cuda')
 torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
 final_target=min(a.max_steps,a.stop_after if a.stop_after is not None else a.max_steps)
 with (run/'train.jsonl').open('a') as log:
  while step<final_target:
   idx=indices(step)
   latents=means[idx]+stds[idx]*torch.randn_like(means[idx])
   noise=torch.randn_like(latents)
   t=torch.randint(0,noise_sched.config.num_train_timesteps,(len(idx),),device='cuda').long()
   noisy=noise_sched.add_noise(latents,noise,t)
   with torch.autocast('cuda',dtype=torch.float16):
    pred=unet(noisy,t,encoder_hidden_states=emb[idx]).sample
    loss=F.mse_loss(pred.float(),noise.float())
   assert torch.isfinite(loss),'Non-finite loss'
   scaler.scale(loss).backward();scaler.unscale_(opt)
   norm=torch.nn.utils.clip_grad_norm_(params,1.)
   assert torch.isfinite(norm),'Non-finite gradients'
   scaler.step(opt);scaler.update();sched.step();opt.zero_grad(set_to_none=True)
   step+=1
   record={'step':step,'loss':float(loss.detach()),'lr':sched.get_last_lr()[0],'elapsed_seconds':elapsed_before+time.perf_counter()-start}
   log.write(json.dumps(record)+'\n');log.flush()
   if step==1 or step%5==0:print(json.dumps(record),flush=True)
   if step%a.checkpoint_every==0 or step==final_target:
    torch.cuda.synchronize()
    checkpoint(run,unet,opt,sched,scaler,step,config,elapsed_before+time.perf_counter()-start)
   if step%10==0 or step==final_target:
    dump(run/'status.json',{'status':'running' if step<final_target else ('complete' if step==a.max_steps else 'paused'),'step':step,'max_steps':a.max_steps,'last_loss':float(loss.detach()),'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3})
 torch.cuda.synchronize();elapsed=elapsed_before+time.perf_counter()-start
 summary={'status':'complete' if step==a.max_steps else 'paused','step':step,'rank':a.rank,'trainable_parameters':sum(p.numel() for p in params),'training_seconds':elapsed,'gpu_hours':elapsed/3600,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'peak_reserved_gib':torch.cuda.max_memory_reserved()/1024**3,'gpu':torch.cuda.get_device_name(0),'config':config,'resume_from':a.resume,'includes_checkpoint_time':True,'16gb_note':'15GiB PyTorch allocator cap on A100, not proof of an actual T4 run.'}
 if step==a.max_steps:
  out=run/'adapter';out.mkdir(exist_ok=True)
  StableDiffusionPipeline.save_lora_weights(str(out),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),safe_serialization=True)
 dump(run/'summary.json',summary);print('SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['cache','train']);p.add_argument('--rank',type=int,choices=[4,16],default=4);p.add_argument('--run',default='pilot_rank4');p.add_argument('--max-steps',type=int,default=20);p.add_argument('--stop-after',type=int);p.add_argument('--checkpoint-every',type=int,default=100);p.add_argument('--resume')
 a=p.parse_args()
 assert Path('/content/drive/MyDrive').is_dir(),'Persistent Drive must be mounted'
 if a.mode=='cache':cache()
 else:train(a)
