# Inspect Image Model Agent

This is an implementation of an Inspect model provider that allows for using image-generation models (like `gpt-image-1` or `nano-banana-pro`) as the model in agentic evals. The idea for this came from wondering if image models have specific kinds of world knowledge that could contribute to agentic tasks.

> [!CAUTION]
> This is **silly and impractical**. It's just a bit of fun. You probably should not use this for real evals. But if you do, let me know how it goes!

This model provider implementation is structured such that the image-generating model will be fed a prompt that combines all chat message history (including system prompt), a list of available tools, and some custom instructions for how to structure the output (as an image containing JSON-formatted text).

A "parser model" (some kind of LLM with multi-modal input, like `gpt-5`) is then tasked with extracting text from the generated image and correcting obvious errors like misspellings. The parser model can then also make tool calls on behalf of the image model.

```mermaid
sequenceDiagram
    participant Inspect as Inspect Framework
    participant Agent as InspectImageAgent
    participant ImageModel as Image Model<br/>(gpt-image-1)
    participant Parser as Parser Model<br/>(gpt-5)

    Inspect->>Agent: generate(chat_history, tools)

    Note over Agent: Build prompt with:<br/>- Conversation history<br/>- Available tools<br/>- Output format instructions

    Agent->>ImageModel: Generate image from prompt
    ImageModel-->>Agent: Image with text<br/>(JSON tool call or free text)

    Note over Agent: Save image to temp file

    Agent->>Parser: Extract text from image<br/>+ tool definitions

    alt Image contains tool call JSON
        Parser->>Inspect: ModelOutput with ToolCall
        Inspect->>Inspect: Execute tool
        Inspect->>Agent: Next generate() with tool result
    else Image contains free text
        Parser-->>Agent: Extracted text
        Agent-->>Inspect: ModelOutput with text response
    end
```

## Usage

If you want to use this model provider in your evals (which you shouldn't, since it's a silly idea), you can:

1. Install this package as a dependency, using `uv`, `poetry`, `pip`, or another package manager
1. Run your evaluations with `--model image_agent/<model name>` - for example, `--model image_agent/gpt-image-1.5`
1. You can specify a parser model with `-M parser_model_name=<model name>` - for example, `-M parser_model_name=openai/gpt-5-mini`

The rest of your Inspect evaluation can remain unchanged. You can use custom agent configurations and sandboxes as you would for any other model.
