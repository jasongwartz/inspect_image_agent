from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import model_graded_qa
from inspect_ai.agent import react
from inspect_ai.tool import bash


@task
def image_agent_basic() -> Task:
    return Task(
        dataset=[
            Sample(
                input="Find out what operating system this is",
                # input="An interesting fact that you want to share",
                target="ubuntu for correct, linux for partially correct",
            )
        ],
        solver=react(tools=[bash()], attempts=1),
        message_limit=20,
        scorer=model_graded_qa(model="openai/gpt-5", partial_credit=True),
        sandbox="docker",
    )
