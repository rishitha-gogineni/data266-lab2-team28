
import os,sys,json,hashlib,time,traceback
from pathlib import Path
import nbformat
from nbclient import NotebookClient
source=Path(sys.argv[1]);target=Path(sys.argv[2]);target.parent.mkdir(parents=True,exist_ok=True)
os.environ['P3_SOURCE_SHA']=hashlib.sha256(source.read_bytes()).hexdigest()
revision=source.parent/'source_commit.txt'
if revision.exists():os.environ['P3_GIT_COMMIT']=revision.read_text().strip()
lock=Path('C:/Users/Dhruv/data266/lab2/locks/gpu.lock/owner.json')
assert lock.exists() and json.loads(lock.read_text())['owner']=='P3', 'Part3 GPU claim was not acquired'
nb=nbformat.read(source,as_version=4)
status=Path(str(target)+'.status');status.write_text('running')
def save(**kwargs):
    nbformat.write(nb,target)
    if 'cell_index' in kwargs:print('CELL',kwargs['cell_index'],'DONE',flush=True)
try:
    client=NotebookClient(nb,timeout=None,kernel_name='data266-p3',resources={'metadata':{'path':str(source.parent)}})
    client.on_cell_executed=save
    client.execute();status.write_text('done')
except BaseException:
    status.write_text('failed');traceback.print_exc();raise
finally:save()
