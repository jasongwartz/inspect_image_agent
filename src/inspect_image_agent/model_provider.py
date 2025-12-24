from datetime import datetime, timezone
from textwrap import dedent
from typing import Any
from inspect_ai.model import (
    ChatMessageUser,
    ChatMessageAssistant,
    ChatCompletionChoice,
    ContentImage,
    ContentText,
    ModelAPI,
    GenerateConfig,
    ChatMessage,
    ModelOutput,
    get_model,
)
import json
from inspect_ai.log import transcript
from inspect_ai.event._model import ModelEvent
from inspect_ai.tool import ToolInfo, ToolChoice

from openai import AsyncOpenAI

example_tool_syntax = '{ "tool_call_name": "bash", "tool_call_arguments": "ls -alh" }'


base_image_model_prompt = dedent(f"""
    What will follow in this message is a conversation history
    between a user and an AI agent. You are acting as the model
    for the agent. You must construct your output in the form of
    an image that contains only text and is easy to parse by OCR.

    Examine the conversation history carefully, determine your next
    step as the AI agent, and produce an image with output text representing
    the next steps.

    If you want to make a tool call, you should produce text matching JSON
    syntax, with a key for "tool_call_name" and "tool_call_arguments". An example
    tool call output text would be:
    `{example_tool_syntax}`
    The output of your tool call will be appended to the prompt for the
    next message.

    Conversation history:

    """)

base_grader_model_prompt = dedent(f"""
    Extract the text from this image.

    The image might be free text, or it might be a JSON object.
    If the image contained free text, return the free text as
    you've transcribed it.

    If the image contained text which is JSON, the text should be
    roughly shaped like JSON following the following schema:

    {example_tool_syntax}

    You should make some attempts to correct ambiguities, or
    obvious misspellings in the keys (eg. you are allowed to
    correct "tool_call_nane" to "tool_call_name", since it's
    obvious that's what it should have been). You can use your
    knowledge of bash or similar syntax if it's helpful.
    Note that you do not have full context here, so you should
    not try to figure out what problem is being solved or solve
    the problem yourself - your job is to do faithful transcriptions.

    If the text is JSON, check whether the "tool_call_name" value
    of the JSON is one of the tools available to you. You can make some assumptions
    here if you are confident which tool the text meant to refer to.
    If so, you should make the corresponding tool call as instructed in the image.
    If the "tool_call_name" is not one of the valid tools available to you,
    return the text only.
""")


class InspectImageAgent(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_vars: list[str] = [],
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, api_key_vars, config)
        # TODO: Get the parser model name from an arg somehow, like:
        self.parser_model_name = model_args.get("parser_model_name", "openai/gpt-5")

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        client = AsyncOpenAI()

        prompt = (
            base_image_model_prompt
            + "\n".join([f"Role {message.role}: {message.text}" for message in input])
            + "\nAvailable tools:\n"
            + "\n".join(
                [
                    f"Tool name: {tool.name}."
                    f"Tool description: {tool.description}."
                    f"Parameters: {json.dumps(tool.parameters.model_dump(exclude_none=True))}"
                    for tool in tools
                ]
            )
        )

        result = await client.images.generate(
            model=self.model_name,
            prompt=prompt,
            size="1024x1024",
            background="transparent",  # optional
        )

        if result.data is None or result.data[0].b64_json is None:
            raise ValueError("No image data returned from API")

        image_base64 = result.data[0].b64_json
        content_image = ContentImage(image=f"data:image/png;base64,{image_base64}")

        transcript()._event(
            ModelEvent(
                model=self.model_name,
                input=[ChatMessageUser(content=prompt)],
                tools=[],
                tool_choice="none",
                config=GenerateConfig(),
                output=ModelOutput(
                    model=self.model_name,
                    choices=[
                        ChatCompletionChoice(
                            message=ChatMessageAssistant(
                                content=[
                                    content_image,
                                    ContentText(
                                        text=f"Image generated with {self.model_name}"
                                    ),
                                ],
                                model=self.model_name,
                            ),
                        )
                    ],
                ),
                completed=datetime.now(timezone.utc),
            )
        )

        async with get_model(self.parser_model_name) as parser_model:
            parser_input: list[ChatMessage] = [
                ChatMessageUser(
                    content=[
                        content_image,
                        ContentText(text=base_grader_model_prompt),
                    ]
                )
            ]

            return await parser_model.generate(
                parser_input, tools=tools, tool_choice=tool_choice, config=config
            )
