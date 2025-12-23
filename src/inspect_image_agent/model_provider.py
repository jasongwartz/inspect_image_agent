from typing import Any
from inspect_ai.model import (
    ChatMessageUser,
    ContentImage,
    ContentText,
    ModelAPI,
    GenerateConfig,
    ChatMessage,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolInfo, ToolChoice

from openai import AsyncOpenAI


class InspectImageAgent(ModelAPI):
    def __init__(
        self,
        model_name: str,
        parser_model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_vars: list[str] = [],
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, api_key_vars, config)
        self.parser_model_name = parser_model_name

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        client = AsyncOpenAI(api_key="YOUR_API_KEY")

        result = await client.images.generate(
            model="gpt-image-1.5",
            # TODO: Join transcript into prompt better than this
            prompt="\n".join([content.text for content in input]),
            size="1024x1024",
            background="transparent",  # optional
        )

        if result.data is None or result.data[0].b64_json is None:
            raise ValueError("No image data returned from API")

        image_base64 = result.data[0].b64_json

        async with get_model(self.parser_model_name) as parser_model:
            input = [
                ChatMessageUser(
                    content=[
                        ContentImage(image=image_base64),
                        ContentText(text="Extract the text from this image"),
                    ]
                )
            ]

            return await parser_model.generate(input)
