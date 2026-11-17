"""Execute a notebook from top to bottom (Restart & Run All) and save it with its outputs.

  python tools/run_notebook.py notebooks/p1_rag.ipynb --out executed.ipynb [--cwd run_folder]

The notebook is saved after every cell, so a run that stops still leaves the outputs it produced. A status file
<out>.status.json says which cell is running, or how the run ended. The kernel is always the Python that runs
this script, whatever kernels are registered on the machine.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client.manager import AsyncKernelManager
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


class ThisPython(KernelSpecManager):
    """Kernel spec of the interpreter that runs this script."""

    def get_kernel_spec(self, kernel_name):
        from ipykernel.kernelspec import RESOURCES, get_kernel_dict

        return self.kernel_spec_class(resource_dir=RESOURCES, **get_kernel_dict())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cwd", default=".")
    a = ap.parse_args(argv)
    out, cwd = Path(a.out), Path(a.cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    status_path = out.with_suffix(".status.json")
    nb = nbformat.read(a.notebook, as_version=4)
    code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    for i in code_cells:
        nb.cells[i].outputs, nb.cells[i].execution_count = [], None
    started = time.time()

    def status(state, **kw):
        status_path.write_text(json.dumps({"state": state, "python": sys.executable, "code_cells": len(code_cells),
                                           "seconds": round(time.time() - started, 1), **kw}, indent=1), encoding="utf-8")

    km = AsyncKernelManager(kernel_name="python3", kernel_spec_manager=ThisPython())
    client = NotebookClient(nb, km=km, timeout=None, resources={"metadata": {"path": str(cwd)}})
    client.reset_execution_trackers()
    code = 0
    with client.setup_kernel():
        for n, i in enumerate(code_cells, start=1):
            first_line = (nb.cells[i].source.splitlines() or [""])[0][:100]
            status("running", cell=n, first_line=first_line)
            try:
                client.execute_cell(nb.cells[i], i, execution_count=n)
            except CellExecutionError as e:
                nbformat.write(nb, out)
                status("failed", cell=n, first_line=first_line, error=str(e)[-3000:])
                code = 1
                break
            nbformat.write(nb, out)
    if code == 0:
        status("done", cell=len(code_cells))
    print(json.dumps(json.loads(status_path.read_text(encoding="utf-8")))[:600])
    return code


if __name__ == "__main__":
    sys.exit(main())
