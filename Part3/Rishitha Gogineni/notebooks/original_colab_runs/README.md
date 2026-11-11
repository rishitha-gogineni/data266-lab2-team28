# Archived Colab runs

These are the notebooks as they were run on Colab, kept for provenance. They are not the
submission notebooks, and none of them has the required first cell printing the commit,
versions, GPU and seed.

That cannot be corrected now. Re-running them would replace the outputs this folder exists
to preserve, and inserting an unexecuted first cell would leave a notebook carrying a cell
that never ran. They are kept as they are and labelled instead.

The submission notebooks are in the folder above and do have that first cell:

| Notebook | Covers |
| --- | --- |
| `DATA266_Lab2_Part3_Experiment_and_Evaluation.ipynb` | the 41-request run |
| `DATA266_Lab2_Part3_Gradio_Demo.ipynb` | the demo app |
| `DATA266_Lab2_Part3_Saved_Results_Evaluation.ipynb` | the metrics computed from saved results |

## What each archived notebook was

| Notebook | What it did |
| --- | --- |
| `p3_environment.ipynb` | first environment check, written before any run |
| `p3_environment_A100_ready.ipynb` | the same check as executed on Colab |
| `p3_smoke_test_L4.ipynb` | the one-image smoke test: generate, critique, edit, score |
| `p3_run.ipynb` | the run notebook as packaged, never executed |
| `p3_run_executed_colab.ipynb` | the first attempt at the full run |
| `p3_run_CLIP_fixed_T4_L4.ipynb` | the run that produced `results/run_41`, with the CLIP patch |
| `Part3_Gradio_Colab_Demo.ipynb` | an earlier Gradio demo notebook, unexecuted |
| `DATA266_Lab2_Part3_Gradio_Demo_executed.ipynb` | the Gradio demo as executed on a T4 |

The numbers in the report come from the submission notebooks. These show how the run was
actually carried out.
