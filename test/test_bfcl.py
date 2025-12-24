from inspect_ai import Task, task
from inspect_evals import bfcl as inspect_evals_bfcl


@task
def bfcl() -> Task:
    return inspect_evals_bfcl.bfcl()
