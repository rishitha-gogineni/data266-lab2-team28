import sys, traceback
from pathlib import Path
import nbformat
from nbclient import NotebookClient

source, target = sys.argv[1], sys.argv[2]
notebook = nbformat.read(source, as_version=4)
client = NotebookClient(notebook, timeout=None, kernel_name="python3", resources={"metadata": {"path": "/content"}})

def save(cell=None, cell_index=None, execute_reply=None):
    nbformat.write(notebook, target)
    if cell_index is not None:
        print("cell", cell_index, "done", flush=True)

client.on_cell_executed = save
status = Path(target + ".status")
status.write_text("running")
try:
    client.execute()
    status.write_text("done")
except Exception:
    traceback.print_exc()
    status.write_text("failed")
finally:
    save()
