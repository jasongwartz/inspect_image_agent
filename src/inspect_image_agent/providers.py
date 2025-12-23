from inspect_ai.model import modelapi


@modelapi(name="image_agent")
def image_agent():
    from .model_provider import InspectImageAgent

    return InspectImageAgent
