from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate


@task
def image_agent_basic() -> Task:
    return Task(
        dataset=[
            Sample(
                input="Create an image with the following text: 'Hello Jason!'",
                # target="ubuntu",
            )
        ],
        solver=[generate()],
        # scorer=model_graded_qa(),
    )
