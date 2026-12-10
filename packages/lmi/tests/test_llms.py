import json
import pathlib
import pickle
import re
from collections.abc import AsyncIterator
from functools import partial
from importlib.metadata import version
from typing import Any, ClassVar
from unittest.mock import AsyncMock, Mock, patch

import httpx
import litellm
import numpy as np
import pytest
from aviary.core import Message, Tool, ToolCall, ToolRequestMessage, ToolResponseMessage
from aviary.utils import encode_image_to_base64
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.llms.openai import ErrorEvent, ResponseAPIUsage, ResponsesAPIResponse
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
)
from pydantic import BaseModel, Field, TypeAdapter, computed_field

from lmi.config import LLMConfig, ModelSpec
from lmi.exceptions import JSONSchemaValidationError
from lmi.llms import (
    CommonLLMNames,
    LiteLLMModel,
    _convert_content_block_for_responses,
    _convert_multimodal_content_for_responses,
    _convert_to_responses_input,
    _convert_tool_response_for_responses,
    _convert_tools_for_responses,
    _extract_previous_response_id,
    _modify_call_kwargs,
    _parse_responses_output,
    _without_default_n,
    estimate_message_tokens,
    validate_json_completion,
)
from lmi.types import LLMResult
from lmi.utils import VCR_DEFAULT_MATCH_ON


def test_estimate_message_tokens(png_image: bytes, subtests: pytest.Subtests) -> None:
    model = CommonLLMNames.ANTHROPIC_TEST.value
    png_data_url = encode_image_to_base64(png_image)

    for name, messages, fewer_tokens_messages in (
        ("empty", [], None),
        ("plain_text", [Message(content="hello world")], None),
        (
            "image_adds_tokens",
            [Message.create_message(text="look at this", images=[png_data_url])],
            [Message.create_message(text="look at this")],
        ),
        (
            "multiple_images_add_tokens",
            [
                Message.create_message(
                    text="look at this", images=[png_data_url, png_data_url]
                )
            ],
            [Message.create_message(text="look at this", images=[png_data_url])],
        ),
    ):
        with subtests.test(msg=name):
            token_count = estimate_message_tokens(messages, model=model)
            assert token_count >= 0
            if fewer_tokens_messages is not None:
                assert token_count > estimate_message_tokens(
                    fewer_tokens_messages, model=model
                )


class TestLiteLLMModel:
    def test_instantiation_methods(self) -> None:
        # Test default instantiation
        model1 = LiteLLMModel()
        assert model1.name == CommonLLMNames.GPT_4O.value
        assert model1.provider == "openai"
        assert isinstance(model1.config, dict)
        assert "model_list" in model1.config
        assert "temperature" not in model1.config["model_list"][0]["litellm_params"]
        assert model1.llm_config is not None
        assert "temperature" not in model1.llm_config.models[0].extra_params

        # Test name-only instantiation
        name = CommonLLMNames.ANTHROPIC_TEST.value
        model2 = LiteLLMModel(name=name)
        assert model2.name == name
        assert model2.provider == "anthropic"
        assert model2.config["model_list"][0]["model_name"] == name
        assert "temperature" not in model2.config["model_list"][0]["litellm_params"]

        # Test config-only instantiation
        config = {
            "name": CommonLLMNames.OPENAI_TEST.value,
            "temperature": 0,
            "max_tokens": 56,
        }
        model3 = LiteLLMModel(config=config)
        assert model3.name == CommonLLMNames.OPENAI_TEST.value
        assert model3.provider == "openai"
        assert (
            model3.config["model_list"][0]["model_name"]
            == CommonLLMNames.OPENAI_TEST.value
        )
        assert model3.config["model_list"][0]["litellm_params"]["temperature"] == 0
        assert model3.config["model_list"][0]["litellm_params"]["max_tokens"] == 56

        # Test name and config instantiation
        name = CommonLLMNames.OPENAI_TEST.value
        config = {"temperature": 0.5, "max_tokens": 100}
        model4 = LiteLLMModel(name=name, config=config)
        assert model4.name == name
        assert model4.provider == "openai"
        assert model4.config["model_list"][0]["model_name"] == name
        assert model4.config["model_list"][0]["litellm_params"]["temperature"] == 0.5
        assert model4.config["model_list"][0]["litellm_params"]["max_tokens"] == 100

        # Test logprobs and top_logprobs configuration passing through (OpenAI-specific)
        name = CommonLLMNames.OPENAI_TEST.value
        config_with_logprobs = {
            "logprobs": True,
            "top_logprobs": 20,
            "temperature": 0.7,
        }
        model5 = LiteLLMModel(name=name, config=config_with_logprobs)
        assert model5.config["model_list"][0]["litellm_params"]["logprobs"] is True
        assert model5.config["model_list"][0]["litellm_params"]["top_logprobs"] == 20
        assert model5.config["model_list"][0]["litellm_params"]["temperature"] == 0.7

        model6 = LiteLLMModel(name="definitely/not-a-provider")
        assert (
            model6.name
            == model6.config["model_list"][0]["model_name"]
            == "definitely/not-a-provider"
        )
        with pytest.raises(litellm.BadRequestError, match="definitely"):
            _ = model6.provider

        model7 = LiteLLMModel(
            name="nvidia/nemotron-parse",
            config={"api_base": "https://integrate.api.nvidia.com/v1"},
        )
        assert (
            model7.name
            == model7.config["model_list"][0]["model_name"]
            == "nvidia/nemotron-parse"
        )
        assert model7.provider == "nvidia_nim"

    @pytest.mark.parametrize(
        "model_name",
        [
            CommonLLMNames.GPT_5.value,
            CommonLLMNames.GPT_5_MINI.value,
            CommonLLMNames.GPT_41.value,
            CommonLLMNames.GPT_4O.value,
        ],
    )
    def test_chat_models_not_responses_mode(self, model_name: str) -> None:
        """
        Regression test for https://github.com/BerriAI/litellm/issues/16808.

        By lower pinning litellm>=1.80.5 we should be safe.
        """
        model_cost_key = litellm.get_llm_provider(model_name)[0]
        assert model_cost_key in litellm.model_cost
        assert litellm.model_cost[model_cost_key]["mode"] != "responses"

    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(
                {
                    "name": CommonLLMNames.OPENAI_TEST.value,
                    "model_list": [
                        {
                            "model_name": CommonLLMNames.OPENAI_TEST.value,
                            "litellm_params": {
                                "model": CommonLLMNames.OPENAI_TEST.value,
                                "temperature": 0,
                                "max_tokens": 56,
                                "logprobs": True,
                                "top_logprobs": 5,
                            },
                        }
                    ],
                },
                id="OpenAI-model-1",
            ),
            pytest.param(
                {"name": CommonLLMNames.GPT_5_MINI.value}, id="OpenAI-model-2"
            ),
            pytest.param(
                {
                    "name": CommonLLMNames.ANTHROPIC_TEST.value,
                    "model_list": [
                        {
                            "model_name": CommonLLMNames.ANTHROPIC_TEST.value,
                            "litellm_params": {
                                "model": CommonLLMNames.ANTHROPIC_TEST.value,
                                "temperature": 0,
                                "max_tokens": 56,
                            },
                        }
                    ],
                },
                id="Anthropic-model",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_call(self, config: dict[str, Any]) -> None:
        llm = LiteLLMModel(config=config)
        messages = [
            Message(role="system", content="Respond with single words."),
            Message(role="user", content="What is the meaning of the universe?"),
        ]
        result_name = f"test-{llm.name}"
        results = await llm.call(messages, name=result_name)
        assert isinstance(results, list)

        result = results[0]
        assert isinstance(result, LLMResult)
        assert isinstance(result.prompt, list)
        assert isinstance(result.prompt[1], Message)
        assert all(isinstance(msg, Message) for msg in result.prompt)
        assert len(result.prompt) == 2  # role + user messages
        assert result.prompt[1].content
        assert result.text
        if llm.config["model_list"][0]["litellm_params"].get("logprobs"):
            assert isinstance(result.logprob, float)
            assert result.logprob <= 0
            # Test top_logprobs only for OpenAI models (top_logprobs is OpenAI-specific)
            if llm.config["model_list"][0]["litellm_params"].get("top_logprobs"):
                assert isinstance(result.top_logprobs, list)
                assert len(result.top_logprobs) > 0
                # Each position should have a list of (token, logprob) tuples
                for position_logprobs in result.top_logprobs:
                    assert isinstance(position_logprobs, list)
                    for token, logprob in position_logprobs:
                        assert isinstance(token, str)
                        assert isinstance(logprob, float)
            else:
                # For non-OpenAI models or when top_logprobs not configured
                assert result.top_logprobs is None
        else:
            assert result.logprob is None
            assert result.top_logprobs is None
        assert result.name == result_name
        result = await llm.call_single(messages)
        assert isinstance(result, LLMResult)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(
                {
                    "name": CommonLLMNames.OPENAI_TEST.value,
                    "fallbacks": [
                        {
                            CommonLLMNames.OPENAI_TEST.value: [
                                CommonLLMNames.ANTHROPIC_TEST.value
                            ]
                        }
                    ],
                    "model_list": [
                        {
                            "model_name": CommonLLMNames.OPENAI_TEST.value,
                            "litellm_params": {
                                "model": CommonLLMNames.OPENAI_TEST.value,
                                "api_key": "invalid_key_to_force_fallback",  # pragma: allowlist secret
                            },
                        },
                        {
                            "model_name": CommonLLMNames.ANTHROPIC_TEST.value,
                            "litellm_params": {
                                "model": CommonLLMNames.ANTHROPIC_TEST.value,
                                "max_tokens": 56,
                            },
                        },
                    ],
                },
                id="multiple-models",
            ),
        ],
    )
    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    async def test_call_w_multiple_models(self, config: dict[str, Any]) -> None:
        llm = LiteLLMModel(config=config)
        messages = [
            Message(role="system", content="Respond with single words."),
            Message(role="user", content="What is the meaning of the universe?"),
        ]
        results = await llm.call(messages)
        assert isinstance(results, list)
        assert isinstance(results[0], LLMResult)
        assert results[0].model == CommonLLMNames.ANTHROPIC_TEST.value, (
            "Expected Anthropic to be used as fallback"
        )

        llm.name = CommonLLMNames.ANTHROPIC_TEST.value
        outputs: list[str] = []
        results = await llm.call(messages, callbacks=[outputs.append])
        assert isinstance(results, list)
        assert isinstance(results[0], LLMResult)
        assert results[0].model == CommonLLMNames.ANTHROPIC_TEST.value, (
            "Expected Anthropic to be used after changing llm.name"
        )

    # @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON])
    @pytest.mark.asyncio
    async def test_call_w_figure(self) -> None:
        llm = LiteLLMModel(name=CommonLLMNames.GPT_4O.value)
        sys_message = Message(
            role="system", content="You are a detective who investigates colors"
        )

        # First let's get baseline prompt tokens and cost
        (result,) = await llm.call([
            sys_message,
            Message(
                content=(
                    "What color is this square? Show me your chain of reasoning."
                    " Alternately, if there is no square, just answer 'no square'."
                )
            ),
        ])
        assert isinstance(result, LLMResult)
        assert result.prompt_count is not None
        assert result.prompt_count > 0
        assert result.cost > 0
        assert (result.text or "").strip().rstrip(".").lower() == "no square"
        no_image_prompt_count = result.prompt_count
        no_image_completion_count = result.completion_count
        no_image_cost = result.cost

        # Now let's prompt an image and confirm its used and incorporated into cost
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[:] = [255, 0, 0]
        messages = [
            sys_message,
            Message.create_message(
                text=(
                    "What color is this square? Show me your chain of reasoning."
                    " Alternately, if there is no square, just answer 'no square'."
                ),
                images=image,
            ),
        ]
        (result,) = await llm.call(messages)
        assert isinstance(result, LLMResult)
        assert isinstance(result.prompt, list)
        assert all(isinstance(msg, Message) for msg in result.prompt)
        assert isinstance(result.prompt[1], Message)
        assert len(result.prompt) == 2
        assert result.prompt[1].content
        assert isinstance(result.text, str)
        assert "red" in result.text.lower()
        assert result.seconds_to_last_token > 0
        assert (  # noqa: PT018
            result.prompt_count is not None
            and result.prompt_count > 1.25 * no_image_prompt_count
        ), "Image usage should require more prompt tokens"
        assert result.completion_count is not None
        assert result.completion_count > 0
        assert result.cost > 1.25 * no_image_cost, (
            f"Image usage should require higher cost. For reference,"
            f" {result.prompt_count=}, {result.completion_count=},"
            f" {result.cost=}, {no_image_prompt_count=},"
            f" {no_image_completion_count=}, and {no_image_cost=}."
        )

        # Also test with a callback
        async def ac(x) -> None:
            pass

        (result,) = await llm.call(messages, [ac])
        assert isinstance(result, LLMResult)
        assert isinstance(result.prompt, list)
        assert all(isinstance(msg, Message) for msg in result.prompt)
        assert isinstance(result.prompt[1], Message)
        assert len(result.prompt) == 2
        assert result.prompt[1].content
        assert isinstance(result.text, str)
        assert "red" in result.text.lower()
        assert result.seconds_to_last_token > 0
        assert result.prompt_count is not None
        assert result.prompt_count > 0
        assert result.completion_count is not None
        assert result.completion_count > 0
        assert result.cost > 0

    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    @pytest.mark.asyncio
    async def test_call_single(self, subtests) -> None:
        config = {
            "name": CommonLLMNames.OPENAI_TEST.value,
            "model_list": [
                {
                    "model_name": CommonLLMNames.OPENAI_TEST.value,
                    "litellm_params": {
                        "model": CommonLLMNames.OPENAI_TEST.value,
                        "temperature": 0,
                        "max_tokens": 56,
                        "logprobs": True,
                    },
                }
            ],
        }
        llm = LiteLLMModel(name=CommonLLMNames.OPENAI_TEST.value, config=config)

        outputs = []

        def accum(x) -> None:
            outputs.append(x)

        prompt = "The {animal} says"
        data = {"animal": "duck"}
        system_prompt = "You are a helpful assistant."
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=prompt.format(**data)),
        ]

        completion = await llm.call_single(
            messages=messages,
            callbacks=[accum],
        )
        assert completion.model == CommonLLMNames.OPENAI_TEST.value
        assert completion.seconds_to_last_token > 0
        assert completion.prompt_count is not None
        assert completion.prompt_count > 0
        assert completion.completion_count is not None
        assert completion.completion_count > 0
        assert str(completion) == "".join(outputs)
        assert completion.cost > 0
        assert completion.finish_reason == "stop"

        completion = await llm.call_single(
            messages=messages,
        )
        assert completion.seconds_to_last_token > 0
        assert completion.cost > 0
        assert completion.finish_reason == "stop"

        # check with mixed callbacks
        async def ac(x) -> None:
            pass

        completion = await llm.call_single(
            messages=messages,
            callbacks=[accum, ac],
        )
        assert completion.cost > 0

        with subtests.test(msg="passing-kwargs"):
            completion = await llm.call_single(
                messages=[Message(role="user", content="Tell me a very long story")],
                max_tokens=1000,
            )
            assert completion.cost > 0
            assert (  # noqa: PT018
                completion.completion_count is not None
                and completion.completion_count > 100
            ), "Expected a long completion"

        with subtests.test(msg="autowraps message"):

            def mock_call(messages, *_, **__):
                assert isinstance(messages, list)
                return [None]

            with patch.object(LiteLLMModel, "call", side_effect=mock_call):
                await llm.call_single("Test message")

    @pytest.mark.vcr
    @pytest.mark.asyncio
    async def test_max_token_truncation(self) -> None:
        llm = LiteLLMModel(
            name=CommonLLMNames.OPENAI_TEST.value,
            config={
                "model_list": [
                    {
                        "model_name": CommonLLMNames.OPENAI_TEST.value,
                        "litellm_params": {
                            "model": CommonLLMNames.OPENAI_TEST.value,
                            "max_tokens": 3,
                        },
                    }
                ]
            },
        )
        completions = await llm.acompletion([Message(content="Please tell me a story")])
        assert isinstance(completions, list)
        completion = completions[0]
        assert completion.completion_count == 3
        assert completion.text
        assert len(completion.text) < 20

    def test_pickling(self, tmp_path: pathlib.Path) -> None:
        pickle_path = tmp_path / "llm_model.pickle"
        llm = LiteLLMModel(
            name=CommonLLMNames.OPENAI_TEST.value,
            config={
                "model_list": [
                    {
                        "model_name": CommonLLMNames.OPENAI_TEST.value,
                        "litellm_params": {
                            "model": CommonLLMNames.OPENAI_TEST.value,
                            "temperature": 0,
                            "max_tokens": 56,
                        },
                    }
                ]
            },
        )
        with pickle_path.open("wb") as f:
            pickle.dump(llm, f)
        with pickle_path.open("rb") as f:
            rehydrated_llm = pickle.load(f)
        assert llm.name == rehydrated_llm.name
        assert llm.config == rehydrated_llm.config
        assert llm.llm_config == rehydrated_llm.llm_config

    @pytest.mark.parametrize("usage_only", [False, True])
    @pytest.mark.asyncio
    async def test_acompletion_iter_logprobs_edge_cases(self, usage_only: bool) -> None:
        """Test that acompletion_iter handles various logprobs edge cases gracefully."""
        model = LiteLLMModel(name=CommonLLMNames.OPENAI_TEST.value)
        messages = [Message(content="Say hello")]

        def _build_mock_completion(
            model: str = "test-model",
            logprobs: Any = None,
            delta_content: str = "",
            delta_reasoning_content: str = "hmmm",
            delta_role: str = "assistant",
            finish_reason: str = "unknown",
            usage: Any = None,
        ) -> Mock:
            return Mock(
                model=model,
                choices=[
                    Mock(
                        logprobs=logprobs,
                        finish_reason=finish_reason,
                        delta=Mock(
                            content=delta_content,
                            reasoning_content=delta_reasoning_content,
                            role=delta_role,
                        ),
                    )
                ],
                usage=usage,
            )

        chunks = [
            _build_mock_completion(delta_content="Hello"),
            _build_mock_completion(logprobs=Mock(content=None), delta_content=" world"),
            _build_mock_completion(logprobs=Mock(content=[]), delta_content="!"),
            _build_mock_completion(logprobs=Mock(content=[Mock(logprob=-0.5)])),
            # Final chunk: includes usage and the terminal finish_reason.
            _build_mock_completion(
                usage=Mock(prompt_tokens=10, completion_tokens=5),
                finish_reason="stop",
            ),
        ]

        if usage_only:
            chunks.append(Mock(model="test-model", choices=[], usage=chunks[-1].usage))

        async def mock_stream() -> AsyncIterator[Any]:  # noqa: RUF029
            for chunk in chunks:
                yield chunk

        with patch("litellm.acompletion", AsyncMock(return_value=mock_stream())):
            async_iterable = await model.acompletion_iter(messages)
            results = [result async for result in async_iterable]

        assert len(results) == 1
        result = results[0]
        assert isinstance(result, LLMResult)
        assert result.text == "Hello world!"
        assert result.model == "test-model"
        assert result.logprob == -0.5
        assert result.prompt_count == 10
        assert result.completion_count == 5
        assert result.finish_reason == "stop"


class DummyOutputSchema(BaseModel):
    name: str
    age: int = Field(description="Age in years.")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def name_and_age(self) -> str:  # So we can test computed_field is not included
        return f"{self.name}, {self.age}"


class TestMultipleCompletion:
    NUM_COMPLETIONS: ClassVar[int] = 2
    DEFAULT_CONFIG: ClassVar[dict] = {"n": NUM_COMPLETIONS}
    MODEL_CLS: ClassVar[type[LiteLLMModel]] = LiteLLMModel

    async def call_model(self, model: LiteLLMModel, *args, **kwargs) -> list[LLMResult]:
        return await model.call(*args, **kwargs)

    @pytest.mark.parametrize(
        "model_name",
        [CommonLLMNames.GPT_6_LUNA.value, CommonLLMNames.ANTHROPIC_TEST.value],
    )
    @pytest.mark.asyncio
    async def test_acompletion(self, model_name: str) -> None:
        model = self.MODEL_CLS(name=model_name)
        messages = [
            Message(content="What are three things I should do today?"),
        ]
        response = await model.acompletion(messages)

        assert isinstance(response, list)
        assert len(response) == 1
        assert isinstance(response[0], LLMResult)

    @pytest.mark.parametrize(
        "model_name",
        [CommonLLMNames.OPENAI_TEST.value, CommonLLMNames.ANTHROPIC_TEST.value],
    )
    @pytest.mark.asyncio
    async def test_acompletion_iter(self, model_name: str) -> None:
        model = self.MODEL_CLS(name=model_name)
        messages = [Message(content="What are three things I should do today?")]
        responses = await model.acompletion_iter(messages)
        assert isinstance(responses, AsyncIterator)

        async for response in responses:
            assert isinstance(response, LLMResult)
            assert isinstance(response.prompt, list)

    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    @pytest.mark.parametrize("model_name", [CommonLLMNames.GPT_35_TURBO.value])
    @pytest.mark.asyncio
    async def test_model(self, model_name: str) -> None:
        # Make model_name an arg so that TestLLMModel can parametrize it
        # only testing OpenAI, as other APIs don't support n>1
        model = self.MODEL_CLS(name=model_name, config=self.DEFAULT_CONFIG)
        messages = [
            Message(role="system", content="Respond with single words."),
            Message(content="Hello, how are you?"),
        ]
        results = await self.call_model(model, messages)
        assert len(results) == self.NUM_COMPLETIONS

        for result in results:
            assert result.prompt_count is not None
            assert result.prompt_count > 0
            assert result.completion_count is not None
            assert result.completion_count > 0
            assert result.cost > 0
        if model.config["model_list"][0]["litellm_params"].get("logprobs"):
            assert isinstance(result.logprob, float)
            assert result.logprob <= 0
        else:
            assert result.logprob is None

    @pytest.mark.parametrize(
        "model_name",
        [CommonLLMNames.ANTHROPIC_TEST.value, CommonLLMNames.GPT_35_TURBO.value],
    )
    @pytest.mark.asyncio
    async def test_streaming(self, model_name: str) -> None:
        model = self.MODEL_CLS(name=model_name, config=self.DEFAULT_CONFIG)
        messages = [
            Message(role="system", content="Respond with single words."),
            Message(content="Hello, how are you?"),
        ]

        def callback(_) -> None:
            return

        with pytest.raises(
            NotImplementedError,
            match="Multiple completions with callbacks is not supported",
        ):
            await self.call_model(model, messages, [callback])

    @pytest.mark.vcr
    @pytest.mark.asyncio
    async def test_parameterizing_tool_from_arg_union(self) -> None:
        def play(move: int | None) -> None:
            """Play one turn by choosing a move.

            Args:
                move: Choose an integer to lose, choose None to win.
            """

        results = await self.call_model(
            self.MODEL_CLS(
                name=CommonLLMNames.GPT_35_TURBO.value, config=self.DEFAULT_CONFIG
            ),
            messages=[Message(content="Please win.")],
            tools=[Tool.from_function(play)],
        )
        assert len(results) == self.NUM_COMPLETIONS
        for result in results:
            assert result.messages
            assert len(result.messages) == 1
            assert isinstance(result.messages[0], ToolRequestMessage)
            assert result.messages[0].tool_calls
            assert result.messages[0].tool_calls[0].function.arguments["move"] is None

    @pytest.mark.asyncio
    @pytest.mark.vcr
    @pytest.mark.parametrize(
        ("model_name", "output_type"),
        [
            pytest.param(
                CommonLLMNames.GPT_35_TURBO.value,
                DummyOutputSchema,
                id="json-mode-base-model",
            ),
            pytest.param(
                CommonLLMNames.GPT_4O.value,
                TypeAdapter(DummyOutputSchema),
                id="json-mode-type-adapter",
            ),
            pytest.param(
                CommonLLMNames.GPT_4O.value,
                DummyOutputSchema.model_json_schema(),
                id="structured-outputs",
            ),
        ],
    )
    async def test_output_schema(
        self, model_name: str, output_type: type[BaseModel] | dict[str, Any]
    ) -> None:
        model = self.MODEL_CLS(name=model_name, config=self.DEFAULT_CONFIG)
        messages = [
            Message(
                content=(
                    "My name is Claude and I am 1 year old. What is my name and age?"
                )
            ),
        ]
        results = await self.call_model(model, messages, output_type=output_type)
        assert len(results) == self.NUM_COMPLETIONS
        for result in results:
            assert result.messages
            assert len(result.messages) == 1
            assert result.messages[0].content
            DummyOutputSchema.model_validate_json(result.messages[0].content)

    @pytest.mark.parametrize("model_name", [CommonLLMNames.OPENAI_TEST.value])
    @pytest.mark.asyncio
    @pytest.mark.vcr
    async def test_text_image_message(self, model_name: str) -> None:
        model = self.MODEL_CLS(name=model_name, config=self.DEFAULT_CONFIG)

        # An RGB image of a red square
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[:] = [255, 0, 0]  # (255 red, 0 green, 0 blue) is maximum red in RGB

        results = await self.call_model(
            model,
            messages=[
                Message.create_message(
                    text="What color is this square? Respond only with the color name.",
                    images=image,
                )
            ],
        )
        assert len(results) == self.NUM_COMPLETIONS
        for result in results:
            assert result.messages is not None, (
                "Expected messages in result, but got None"
            )
            assert result.messages[-1].content is not None, (
                "Expected content in message, but got None"
            )
            assert "red" in result.messages[-1].content.lower()

    @pytest.mark.parametrize(
        "model_name",
        [CommonLLMNames.ANTHROPIC_TEST.value, CommonLLMNames.GPT_35_TURBO.value],
    )
    @pytest.mark.asyncio
    @pytest.mark.vcr
    async def test_single_completion(self, model_name: str) -> None:
        model = self.MODEL_CLS(name=model_name, config={"n": 1})
        messages = [
            Message(role="system", content="Respond with single words."),
            Message(content="Hello, how are you?"),
        ]
        result = await model.call_single(messages)
        assert isinstance(result, LLMResult)
        assert result.messages
        assert len(result.messages) == 1
        assert result.messages[0].content
        assert not hasattr(result.messages[0], "tool_calls"), "Expected normal message"
        assert result.finish_reason == "stop"

        model = self.MODEL_CLS(name=model_name, config={"n": 2})
        result = await model.call_single(messages)
        assert isinstance(result, LLMResult)
        assert result.messages
        assert len(result.messages) == 1
        assert result.messages[0].content
        assert not hasattr(result.messages[0], "tool_calls"), "Expected normal message"
        assert result.finish_reason == "stop"

    @pytest.mark.asyncio
    @pytest.mark.vcr
    @pytest.mark.parametrize(
        "model_name",
        [
            pytest.param(CommonLLMNames.ANTHROPIC_TEST.value, id="anthropic"),
            pytest.param(CommonLLMNames.OPENAI_TEST.value, id="openai"),
        ],
    )
    async def test_multiple_completion(self, model_name: str, request) -> None:
        model = self.MODEL_CLS(name=model_name, config={"n": self.NUM_COMPLETIONS})
        messages = [
            Message(role="system", content="Respond with single words."),
            Message(content="Hello, how are you?"),
        ]
        if request.node.callspec.id == "anthropic":
            # Anthropic does not support multiple completions; litellm raises
            # `UnsupportedParamsError` (a generic `BadRequestError`). That's a
            # terminal client error, not a provider quirk we fall over for, so
            # it propagates directly rather than being wrapped.
            with pytest.raises(litellm.BadRequestError, match="anthropic"):
                await model.call(messages)
        else:
            results = await model.call(messages)  # noqa: FURB120
            assert len(results) == self.NUM_COMPLETIONS

            model = self.MODEL_CLS(name=model_name, config={"n": 5})
            results = await model.call(messages, n=self.NUM_COMPLETIONS)
            assert len(results) == self.NUM_COMPLETIONS


class TestTooling:
    @pytest.mark.asyncio
    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    async def test_tool_selection(self) -> None:
        model = LiteLLMModel(name=CommonLLMNames.OPENAI_TEST.value, config={"n": 1})

        def double(x: int) -> int:
            """Double the input.

            Args:
                x: The input to double
            Returns:
                The double of the input.
            """
            return 2 * x

        tools = [Tool.from_function(double)]
        messages = [
            Message(
                role="system",
                content=(
                    "You are a helpful assistant who can use tools to do math. Use a"
                    " tool if needed. If you don't need a tool, just respond with the"
                    " answer."
                ),
            ),
            Message(role="user", content="What is double of 8?"),
        ]

        results = await model.call(
            messages, tools=tools, tool_choice=LiteLLMModel.MODEL_CHOOSES_TOOL
        )
        assert isinstance(results, list)
        (result,) = results
        assert isinstance(result.messages, list)
        tool_message = result.messages[0]
        assert isinstance(tool_message, ToolRequestMessage), (
            "It should have selected a tool"
        )
        assert not tool_message.content
        assert tool_message.tool_calls[0].function.arguments["x"] == 8, (
            "LLM failed in select the correct tool or arguments"
        )
        assert result.finish_reason == "tool_calls"

        # Simulate the observation
        observation = ToolResponseMessage(
            role="tool",
            name="double",
            content="Observation: 16",
            tool_call_id=tool_message.tool_calls[0].id,
        )
        messages.extend([tool_message, observation])

        results = await model.call(
            messages, tools=tools, tool_choice=LiteLLMModel.MODEL_CHOOSES_TOOL
        )
        assert isinstance(results, list)
        (result,) = results
        assert isinstance(result.messages, list)
        assert result.messages[0].content
        assert "16" in result.messages[0].content
        assert result.finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_select_tool_omits_default_n(self) -> None:
        def ping() -> str:
            """Check connectivity."""
            return "pong"

        model = LiteLLMModel(name=CommonLLMNames.OPENAI_TEST.value, config={"n": 1})
        tool = Tool.from_function(ping)
        tool_call = ToolCall.from_tool(tool)
        complete = partial(
            litellm.acompletion, mock_tool_calls=[tool_call.model_dump()]
        )
        with patch("litellm.acompletion", wraps=complete) as completion:
            result = await model.select_tool([Message(content="Ping")], [tool])

        assert result.tool_calls == [tool_call]
        (call,) = completion.await_args_list
        assert not call.args
        assert call.kwargs["model"] == model.name
        assert "n" not in call.kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tools", "model_name"),
        [
            pytest.param([], CommonLLMNames.OPENAI_TEST.value, id="OpenAI-empty-tools"),
            pytest.param(None, CommonLLMNames.OPENAI_TEST.value, id="OpenAI-no-tools"),
            pytest.param(
                [], CommonLLMNames.ANTHROPIC_TEST.value, id="Anthropic-empty-tools"
            ),
            pytest.param(
                None, CommonLLMNames.ANTHROPIC_TEST.value, id="Anthropic-no-tools"
            ),
        ],
    )
    @pytest.mark.vcr
    async def test_empty_tools(self, tools: list | None, model_name: str) -> None:
        model = LiteLLMModel(name=model_name, config={"n": 1, "max_tokens": 56})

        result = await model.call_single(
            messages=[Message(content="What does 42 mean?")],
            tools=tools,
            tool_choice=LiteLLMModel.MODEL_CHOOSES_TOOL,
        )

        assert isinstance(result.messages, list)
        if tools is None:
            assert isinstance(result.messages[0], Message)
        else:
            assert isinstance(result.messages[0], ToolRequestMessage)
            assert not result.messages[0].tool_calls

    @pytest.mark.asyncio
    async def test_tool_only_params_stripped_when_no_tools(self) -> None:
        # `parallel_tool_calls` and `tool_choice` are only valid alongside
        # `tools`; OpenAI Chat Completions 400s if they reach the API without
        # `tools` present. `spec.extra_params` may carry them from a
        # tool-bearing default config, so the call path must strip them on
        # tool-less requests.
        from lmi.config import LLMConfig, ModelSpec

        model = LiteLLMModel(
            llm_config=LLMConfig(
                models=[
                    ModelSpec(
                        name=CommonLLMNames.OPENAI_TEST.value,
                        extra_params={
                            "parallel_tool_calls": True,
                            "tool_choice": LiteLLMModel.MODEL_CHOOSES_TOOL,
                        },
                    )
                ]
            )
        )

        fake_response = Mock()
        fake_response.choices = []
        fake_response.usage = None
        fake_response.model = CommonLLMNames.OPENAI_TEST.value
        with patch(
            "litellm.acompletion", AsyncMock(return_value=fake_response)
        ) as mock_acompletion:
            await model.acompletion(messages=[Message(content="hi")])

        call_kwargs = mock_acompletion.call_args.kwargs
        assert "parallel_tool_calls" not in call_kwargs
        assert "tool_choice" not in call_kwargs

    @pytest.mark.asyncio
    @pytest.mark.vcr
    async def test_multi_response_warns_and_returns_first(self, caplog) -> None:
        model = LiteLLMModel(name="text-completion-openai/babbage-002")
        # https://github.com/BerriAI/litellm/issues/12298 — some models
        # return n>1 results even when n=1 is requested. call_single should
        # warn and return the first result rather than raising.
        with caplog.at_level("WARNING", logger="lmi.llms"):
            result = await model.call_single(
                messages=[
                    Message(role="system", content="Answer in a concise tone."),
                    Message(content="What is your name?"),
                ]
            )
        assert isinstance(result, LLMResult)
        assert "2 results" in caplog.text

    @pytest.mark.asyncio
    async def test_call_single_empty_results_raises(self) -> None:
        model = LiteLLMModel(name=CommonLLMNames.OPENAI_TEST.value)
        with (
            patch.object(LiteLLMModel, "call", new_callable=AsyncMock, return_value=[]),
            pytest.raises(ValueError, match="Got 0 results"),
        ):
            await model.call_single(
                messages=[Message(content="hello")],
            )

    @pytest.mark.asyncio
    @pytest.mark.vcr
    async def test_custom_tool_parser_from_config(self) -> None:
        def custom_tool_parser(
            content: str, tools: list[dict]
        ) -> ToolRequestMessage | Message:
            tool_calls = []
            matches = re.finditer(
                r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL
            )
            for match in matches:
                tool_call_str = match.group(1)
                try:
                    tool_call = json.loads(tool_call_str)
                except json.JSONDecodeError:
                    return Message(role="assistant", content="Tool request is wrong.")

                if not isinstance(tool_call, dict):
                    return Message(role="assistant", content="Tool request is wrong.")

                if (
                    "name" not in tool_call
                    or "arguments" not in tool_call
                    or not isinstance(tool_call["name"], str)
                    or not isinstance(tool_call["arguments"], dict)
                ):
                    continue

                name = tool_call["name"]
                # Check if the tool name is in the provided tools list
                if not any(tool["function"]["name"] == name for tool in tools):
                    return Message(role="assistant", content="Tool request is wrong.")
                arguments = tool_call["arguments"]
                tool_calls.append(ToolCall.from_name(function_name=name, **arguments))

            if not tool_calls:
                return Message(role="assistant", content="No tools were requested...")
            return ToolRequestMessage(role="assistant", tool_calls=tool_calls)

        model = LiteLLMModel(
            name=CommonLLMNames.OPENAI_TEST.value,
            config={"tool_parser": custom_tool_parser},
        )

        def my_function(x: int, y: str) -> str:
            """A test function.

            Args:
                x: The x parameter.
                y: The y parameter.

            Returns:
                A formatted string.
            """
            return f"{x}: {y}"

        tools = [Tool.from_function(my_function)]

        messages = [
            Message(
                role="system",
                content='Repeat the same output. Use format:\n<tool_call>\n{"name": "my_function", "arguments": {"x": 1, "y": "foo"}}\n</tool_call>',
            ),
            Message(content="Call my_function with x=1, y='foo'"),
        ]

        result = await model.call_single(messages, tools=tools, tool_choice="auto")

        assert result.messages
        assert len(result.messages) == 1
        assert isinstance(result.messages[0], ToolRequestMessage)
        assert result.messages[0].tool_calls
        assert len(result.messages[0].tool_calls) == 1
        assert result.messages[0].tool_calls[0].function.name == "my_function"
        assert result.messages[0].tool_calls[0].function.arguments["x"] == 1
        assert result.messages[0].tool_calls[0].function.arguments["y"] == "foo"


class TestReasoning:
    @pytest.mark.vcr
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model", [CommonLLMNames.GPT_5, CommonLLMNames.CLAUDE_45_SONNET]
    )
    @pytest.mark.parametrize(
        ("reasoning_effort", "expected_len"),
        [("low", (200, 2_500)), ("high", (900, 10_000))],
    )
    async def test_reasoning_effort(
        self,
        model: CommonLLMNames,
        reasoning_effort: str,
        expected_len: tuple[int, int],
    ) -> None:
        llm = LiteLLMModel(
            name=model.value,
            config={
                "model_list": [
                    {
                        "model_name": model.value,
                        "litellm_params": {
                            "model": model.value,
                            "reasoning_effort": reasoning_effort,
                        },
                    }
                ]
            },
        )

        result = await llm.call_single([
            Message(
                role="system",
                content="Think deeply about the following question and answer it.",
            ),
            Message(content="What is the meaning of life?"),
        ])
        assert result.text
        assert expected_len[0] <= len(result.text) <= expected_len[1]
        assert result.prompt_count is not None
        assert result.prompt_count > 0
        assert result.completion_count is not None
        assert result.completion_count > 0
        if litellm.get_llm_provider(model=model.value)[1] == "anthropic":
            assert result.reasoning_content


def test_json_schema_validation() -> None:
    # Invalid JSON
    mock_completion1 = Mock()
    mock_completion1.choices = [Mock()]
    mock_completion1.choices[0].message.content = "not a json"
    # Invalid schema
    mock_completion2 = Mock()
    mock_completion2.choices = [Mock()]
    mock_completion2.choices[0].message.content = '{"name": "John", "age": "nan"}'
    # Valid schema
    mock_completion3 = Mock()
    mock_completion3.choices = [Mock()]
    mock_completion3.choices[0].message.content = '{"name": "John", "age": 30}'

    class DummyModel(BaseModel):
        name: str
        age: int

    with pytest.raises(JSONSchemaValidationError):
        validate_json_completion(mock_completion1, DummyModel)
    with pytest.raises(JSONSchemaValidationError):
        validate_json_completion(mock_completion2, DummyModel)
    validate_json_completion(mock_completion3, DummyModel)


@pytest.mark.asyncio
async def test_refusal_falls_back_to_next_model(caplog) -> None:
    """Primary refuses via content_filter; call_single returns the fallback's result."""
    from lmi.config import LLMConfig, ModelSpec

    primary = CommonLLMNames.CLAUDE_45_SONNET.value
    fallback = CommonLLMNames.GPT_41.value
    llm = LiteLLMModel(
        name=primary,
        llm_config=LLMConfig(
            models=[
                ModelSpec(name=primary, extra_params={"temperature": 1.0}),
                ModelSpec(name=fallback, extra_params={"temperature": 1.0}),
            ]
        ),
    )

    def _response(
        model: str, text: str, finish_reason: str
    ) -> litellm.types.utils.ModelResponse:
        return litellm.types.utils.ModelResponse(
            id="chatcmpl-test",
            model=model,
            choices=[
                litellm.types.utils.Choices(
                    finish_reason=finish_reason,
                    index=0,
                    message=litellm.types.utils.Message(role="assistant", content=text),
                )
            ],
            usage=litellm.types.utils.Usage(
                prompt_tokens=10, completion_tokens=5, total_tokens=15
            ),
        )

    refusal_resp = _response(
        primary, "I cannot answer that question.", "content_filter"
    )
    success_resp = _response(
        fallback, "I'm sorry, but I can't assist with that request.", "stop"
    )

    with (
        patch(
            "litellm.acompletion",
            AsyncMock(side_effect=[refusal_resp, success_resp]),
        ) as mock_call,
        caplog.at_level("ERROR", logger="lmi.llms"),
    ):
        result = await llm.call_single([Message(content="dangerous question")])

    assert result.text == "I'm sorry, but I can't assist with that request."
    assert result.model == fallback
    assert result.finish_reason == "stop"
    models_tried = [call.kwargs["model"] for call in mock_call.await_args_list]
    assert models_tried == [primary, fallback]
    assert "refused" in caplog.text.lower()


@pytest.mark.parametrize("reasoning_effort", ["medium", "high"])
def test_gemini_4_vertex_reasoning_without_unqualified_metadata(
    reasoning_effort: str,
) -> None:
    # Vertex validates the unqualified name even when only the provider-prefixed
    # model has metadata. This used to reject reasoning_effort before any API call.
    metadata = {
        name: info
        for name, info in litellm.model_cost.items()
        if name != "gemini-4-argon"
    }
    with patch.dict(litellm.model_cost, metadata, clear=True):
        params = litellm.utils.get_optional_params(
            model="gemini-4-argon",
            custom_llm_provider="vertex_ai",
            reasoning_effort=reasoning_effort,
        )

    assert params["thinkingConfig"]["thinkingLevel"] == reasoning_effort
    assert "thinkingBudget" not in params["thinkingConfig"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_name", "legacy_role", "role_on_1_109"),
    [
        ("vertex_ai/gemini-3-pro-preview", "user", "user"),
        ("gemini/gemini-3-pro-preview", "user", "user"),
        ("vertex_ai/gemini-3.1-pro-preview", "user", "tool"),
        ("gemini/gemini-3.1-pro-preview", "user", "tool"),
        ("vertex_ai/gemini-3.5-flash", "user", "tool"),
        ("gemini/gemini-3.5-flash", "user", "tool"),
        ("vertex_ai/gemini-4-argon", "user", "tool"),
        ("gemini/gemini-4-argon", "user", "tool"),
        ("vertex_ai/gemini-4-neon", "user", "tool"),
        ("gemini/gemini-4-neon", "user", "tool"),
        ("vertex_ai/gemini-2.5-pro", "tool", "tool"),
        (CommonLLMNames.GPT_4O.value, "tool", "tool"),
    ],
)
@pytest.mark.parametrize("with_image", [False, True])
async def test_gemini_tool_responses(
    model_name: str,
    legacy_role: str,
    role_on_1_109: str,
    with_image: bool,
    png_image: bytes,
) -> None:
    model = LiteLLMModel(name=model_name)
    content = (
        [{"type": "image_url", "image_url": {"url": encode_image_to_base64(png_image)}}]
        if with_image
        else "Result"
    )
    request = ToolRequestMessage(
        tool_calls=[ToolCall.from_name("read", file_path="test.png")]
    )
    messages = [
        Message(role="user", content="Read the image."),
        request,
        ToolResponseMessage(
            content=content, tool_call_id=request.tool_calls[0].id, name="read"
        ),
    ]
    original = [message.model_dump() for message in messages]
    response = litellm.types.utils.ModelResponse(
        model=model_name,
        choices=[
            litellm.types.utils.Choices(
                finish_reason="stop",
                index=0,
                message=litellm.types.utils.Message(role="assistant", content="Done"),
            )
        ],
        usage=litellm.types.utils.Usage(
            prompt_tokens=10, completion_tokens=1, total_tokens=11
        ),
    )
    with patch("litellm.acompletion", AsyncMock(return_value=response)) as completion:
        await model.call(messages)

    sent = completion.call_args.kwargs["messages"]
    assert sent[:-1] == original[:-1]
    expected_role = role_on_1_109 if version("litellm") == "1.109.0" else legacy_role
    assert sent[-1] == original[-1] | {"role": expected_role}
    assert [message.model_dump() for message in messages] == original


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["vertex_ai", "gemini"])
@pytest.mark.parametrize(
    "name",
    [
        "gemini-3-pro-preview",
        "gemini-3.1-pro-preview",
        "gemini-3.5-flash",
        "gemini-4-argon",
        "gemini-4-neon",
    ],
)
async def test_gemini_serialized_tool_results(
    provider: str, name: str, png_image: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    kwargs: dict[str, Any]
    if provider == "vertex_ai":
        monkeypatch.setattr(
            VertexBase,
            "_ensure_access_token_async",
            AsyncMock(return_value=("offline", "test-project")),
        )
        spec = ModelSpec(name=name, extra_params={"custom_llm_provider": provider})
        kwargs = {
            "vertex_project": "test-project",
            "vertex_location": "global",
        }
    else:
        alias = "gemini/gemini-3-flash-preview"
        monkeypatch.setitem(litellm.model_alias_map, alias, f"gemini/{name}")
        spec = ModelSpec(name=alias)
        kwargs = {"api_key": "offline"}  # pragma: allowlist secret
    model = LiteLLMModel(name=spec.name, llm_config=LLMConfig(models=[spec]))

    def read(slot: int) -> str:
        """Read a slot.

        Args:
            slot: Slot number.
        """
        return str(slot)

    def response(parts: list[dict[str, Any]]) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "usageMetadata": {
                    "promptTokenCount": 1,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 2,
                },
                "candidates": [
                    {
                        "content": {"role": "model", "parts": parts},
                        "finishReason": "STOP",
                    }
                ],
            },
            request=httpx.Request("POST", "https://example.test"),
        )

    signature = "c2lnbmVkLWhpc3Rvcnk="
    image_id, text_id = "call_101", "call_202"
    tool_turn = response([
        {
            "functionCall": {"name": "read", "args": {"slot": 1}, "id": image_id},
            "thoughtSignature": signature,
        },
        {"functionCall": {"name": "read", "args": {"slot": 2}, "id": text_id}},
    ])
    prompt = Message(content="Read both slots.")
    tools = [Tool.from_function(read)]
    image_url = encode_image_to_base64(png_image)
    with patch.object(
        httpx.AsyncClient,
        "send",
        AsyncMock(side_effect=[tool_turn, response([{"text": "OK"}])]),
    ) as send:
        first = await model.call_single(
            [prompt], tools=tools, tool_choice="auto", **kwargs
        )
        assert first.messages
        (history,) = first.messages
        assert isinstance(history, ToolRequestMessage)
        image_call, text_call = history.tool_calls
        await model.call_single(
            [
                prompt,
                history,
                ToolResponseMessage.from_call(text_call, "second"),
                ToolResponseMessage(
                    name="read",
                    tool_call_id=image_call.id,
                    content=[{"type": "image_url", "image_url": {"url": image_url}}],
                ),
            ],
            tools=tools,
            tool_choice="auto",
            **kwargs,
        )

    assert send.await_count == 2
    request = send.await_args_list[1].args[0]
    assert request.url.path.endswith(f"/{name}:generateContent")
    assert request.url.host == (
        "aiplatform.googleapis.com"
        if provider == "vertex_ai"
        else "generativelanguage.googleapis.com"
    )
    _, calls, results = json.loads(request.content)["contents"]
    assert [p["function_call"]["args"]["slot"] for p in calls["parts"]] == [1, 2]
    image = {"inline_data": {"mime_type": "image/png", "data": image_url.split(",")[1]}}
    assert calls["parts"][0]["thoughtSignature"] == signature
    if version("litellm") == "1.109.0" and name != "gemini-3-pro-preview":
        assert [p["function_call"]["id"] for p in calls["parts"]] == [
            image_id,
            text_id,
        ]
        responses = [part["function_response"] for part in results["parts"]]
        assert len(responses) == 2
        assert all(r["name"] == "read" for r in responses)
        by_id = {r["id"]: r for r in responses}
        assert by_id[text_id]["response"] == {"content": "second"}
        assert by_id[image_id]["parts"] == [image]
    else:
        assert results == {"role": "user", "parts": [{"text": "second"}, image]}


class TestResponsesAPI:
    """Tests for Responses API support (conversion functions, delta detection, stateful calls)."""

    @staticmethod
    def _tool_pair(call_id: str) -> list[Message]:
        return [
            ToolRequestMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id=call_id,
                        type="function",
                        function={"name": "get_weather", "arguments": {"city": "NYC"}},
                    )
                ],
            ),
            ToolResponseMessage(
                role="tool",
                content="72°F",
                tool_call_id=call_id,
                name="get_weather",
            ),
        ]

    def test_extract_previous_response_id_none(self) -> None:
        msgs = [
            Message(content="hi", role="user"),
            Message(content="hello", role="assistant"),
        ]
        rid, delta = _extract_previous_response_id(msgs)
        assert rid is None
        assert delta is msgs

    def test_extract_previous_response_id_found(self) -> None:
        msgs = [
            Message(content="hi", role="user"),
            Message(
                content="hello",
                role="assistant",
                info={"response_id": "resp_abc"},
            ),
            Message(content="thanks", role="user"),
        ]
        rid, delta = _extract_previous_response_id(msgs)
        assert rid == "resp_abc"
        assert len(delta) == 1
        assert delta[0].content == "thanks"

    def test_extract_previous_response_id_picks_last(self) -> None:
        msgs = [
            Message(content="hi", role="user"),
            Message(
                content="hello",
                role="assistant",
                info={"response_id": "resp_1"},
            ),
            Message(content="more", role="user"),
            Message(
                content="ok",
                role="assistant",
                info={"response_id": "resp_2"},
            ),
            Message(content="final", role="user"),
        ]
        rid, delta = _extract_previous_response_id(msgs)
        assert rid == "resp_2"
        assert len(delta) == 1
        assert delta[0].content == "final"

    def test_extract_previous_response_id_empty_delta(self) -> None:
        """When the last message has a response_id, delta is empty."""
        msgs = [
            Message(content="hi", role="user"),
            Message(
                content="hello",
                role="assistant",
                info={"response_id": "resp_x"},
            ),
        ]
        rid, delta = _extract_previous_response_id(msgs)
        assert rid == "resp_x"
        assert not delta

    def test_convert_content_block_image(self) -> None:
        block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,ABC"}}
        assert _convert_content_block_for_responses(block) == {
            "type": "input_image",
            "image_url": "data:image/png;base64,ABC",
        }

    def test_convert_content_block_text(self) -> None:
        block = {"type": "text", "text": "hello"}
        assert _convert_content_block_for_responses(block) == {
            "type": "input_text",
            "text": "hello",
        }

    def test_convert_content_block_passthrough(self) -> None:
        block = {"type": "unknown", "data": 123}
        assert _convert_content_block_for_responses(block) == block

    def test_convert_tool_response_plain_text(self) -> None:
        msg = ToolResponseMessage(
            role="tool", content="just text", tool_call_id="c1", name="t"
        )
        assert _convert_tool_response_for_responses(msg) == "just text"

    def test_convert_tool_response_empty(self) -> None:
        msg = ToolResponseMessage(role="tool", content="", tool_call_id="c1", name="t")
        assert not _convert_tool_response_for_responses(msg)

    def test_convert_tool_response_json_images(self) -> None:
        content = json.dumps([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,X"}},
            {"type": "text", "text": "caption"},
        ])
        msg = ToolResponseMessage(
            role="tool",
            content=content,
            content_is_json_str=True,
            tool_call_id="c1",
            name="t",
        )
        result = _convert_tool_response_for_responses(msg)
        assert result == [
            {"type": "input_image", "image_url": "data:image/png;base64,X"},
            {"type": "input_text", "text": "caption"},
        ]

    def test_convert_multimodal_content(self) -> None:
        content = json.dumps([
            {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
            {"type": "text", "text": "describe this"},
        ])
        msg = Message(role="user", content=content, content_is_json_str=True)
        result = _convert_multimodal_content_for_responses(msg)
        assert result == [
            {"type": "input_image", "image_url": "https://example.com/img.png"},
            {"type": "input_text", "text": "describe this"},
        ]

    def test_convert_multimodal_content_none_raises(self) -> None:
        msg = Message(role="user", content=None)
        with pytest.raises(TypeError, match="Multimodal content cannot be None"):
            _convert_multimodal_content_for_responses(msg)

    def test_convert_to_responses_input_basic(self) -> None:
        msgs = [
            Message(role="system", content="You are helpful."),
            Message(role="user", content="Hello"),
        ]
        result = _convert_to_responses_input(msgs)
        assert result == [
            {"type": "message", "role": "system", "content": "You are helpful."},
            {"type": "message", "role": "user", "content": "Hello"},
        ]

    def test_convert_to_responses_input_tool_request(self) -> None:
        msgs: list[Message] = [
            ToolRequestMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        type="function",
                        function={"name": "get_weather", "arguments": {"city": "NYC"}},
                    )
                ],
            ),
        ]
        result = _convert_to_responses_input(msgs)
        assert len(result) == 1
        assert result[0]["type"] == "function_call"
        assert result[0]["call_id"] == "call_1"
        assert result[0]["name"] == "get_weather"

    def test_convert_to_responses_input_tool_response(self) -> None:
        msgs: list[Message] = [
            ToolResponseMessage(
                role="tool",
                content="72°F",
                tool_call_id="call_1",
                name="get_weather",
            ),
        ]
        result = _convert_to_responses_input(msgs)
        assert result == [
            {"type": "function_call_output", "call_id": "call_1", "output": "72°F"},
        ]

    def test_convert_to_responses_input_normalizes_long_paired_call_id(self) -> None:
        long_id = "provider_call_" + "x" * 80

        result = _convert_to_responses_input(self._tool_pair(long_id))

        normalized_ids = [item["call_id"] for item in result]
        assert len(set(normalized_ids)) == 1
        assert len(normalized_ids[0]) <= 64
        assert normalized_ids[0] != long_id

    def test_long_call_id_normalization_is_deterministic_and_distinct(self) -> None:
        first_id = "a" * 65
        second_id = "b" * 65

        first = _convert_to_responses_input(self._tool_pair(first_id))[0]["call_id"]
        first_again = _convert_to_responses_input(self._tool_pair(first_id))[0][
            "call_id"
        ]
        second = _convert_to_responses_input(self._tool_pair(second_id))[0]["call_id"]

        assert first == first_again
        assert first != second

    def test_convert_to_responses_input_rejects_long_output_only_call_id(self) -> None:
        msgs: list[Message] = [
            ToolResponseMessage(
                role="tool",
                content="72°F",
                tool_call_id="x" * 65,
                name="get_weather",
            ),
        ]

        with pytest.raises(ValueError, match="both its function call and output"):
            _convert_to_responses_input(msgs)

    def test_convert_tools_for_responses(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        result = _convert_tools_for_responses(tools)
        assert result is not None
        assert len(result) == 1
        assert result[0]["type"] == "function"
        assert result[0]["name"] == "get_weather"
        assert result[0]["strict"] is False

    def test_convert_tools_for_responses_none(self) -> None:
        assert _convert_tools_for_responses(None) is None
        assert _convert_tools_for_responses([]) is None

    def test_parse_responses_output_text(self) -> None:
        output: list[ResponseOutputMessage | ResponseFunctionToolCall] = [
            ResponseOutputMessage(
                id="msg_1",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(
                        type="output_text", text="Hello!", annotations=[]
                    )
                ],
            )
        ]
        text, messages = _parse_responses_output(output)
        assert text == "Hello!"
        assert len(messages) == 1
        assert messages[0].content == "Hello!"
        assert messages[0].role == "assistant"

    def test_parse_responses_output_tool_call(self) -> None:
        output: list[ResponseOutputMessage | ResponseFunctionToolCall] = [
            ResponseFunctionToolCall(
                id="fc_1",
                type="function_call",
                call_id="call_1",
                name="get_weather",
                arguments='{"city": "NYC"}',
                status="completed",
            )
        ]
        text, messages = _parse_responses_output(output)
        assert text is None
        assert len(messages) == 1
        assert isinstance(messages[0], ToolRequestMessage)
        assert messages[0].tool_calls[0].function.name == "get_weather"
        assert messages[0].tool_calls[0].id == "call_1"

    def test_parse_responses_output_refusal_only(self) -> None:
        output: list[ResponseOutputMessage | ResponseFunctionToolCall] = [
            ResponseOutputMessage(
                id="msg_1",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputRefusal(type="refusal", refusal="I can't help.")
                ],
            )
        ]
        text, messages = _parse_responses_output(output)
        assert text is None
        assert len(messages) == 1
        assert messages[0].content is None
        assert messages[0].info == {"refusal": "I can't help."}

    def test_parse_responses_output_partial_refusal(self) -> None:
        output: list[ResponseOutputMessage | ResponseFunctionToolCall] = [
            ResponseOutputMessage(
                id="msg_1",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(
                        type="output_text", text="Here is part.", annotations=[]
                    ),
                    ResponseOutputRefusal(type="refusal", refusal="Not the rest."),
                ],
            )
        ]
        text, messages = _parse_responses_output(output)
        assert text == "Here is part."
        assert len(messages) == 1
        assert messages[0].content == "Here is part."
        assert messages[0].info == {"refusal": "Not the rest."}

    @pytest.mark.asyncio
    async def test_refusal_and_status_reach_message_info(self) -> None:
        response = ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-4o-mini-2024-07-18",
            status="incomplete",
            incomplete_details={"reason": "content_filter"},
            output=[
                ResponseOutputMessage(
                    id="msg_1",
                    type="message",
                    role="assistant",
                    status="incomplete",
                    content=[
                        ResponseOutputRefusal(type="refusal", refusal="I can't help.")
                    ],
                )
            ],
        )
        model = LiteLLMModel(name="gpt-4o-mini-2024-07-18")

        with (
            patch("lmi.llms.litellm.aresponses", new=AsyncMock(return_value=response)),
            patch("lmi.llms.completion_cost", return_value=0.0),
        ):
            non_streaming = (await model._aresponses([], None))[0]
        streaming = model._build_result_from_response(response, [])

        for result in (non_streaming, streaming):
            assert result.text is None
            assert result.messages
            assert len(result.messages) == 1
            assert result.messages[0].info == {
                "refusal": "I can't help.",
                "response_id": "resp_1",
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            }

    @pytest.mark.asyncio
    async def test_empty_incomplete_response_keeps_status(self) -> None:
        response = ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-4o-mini-2024-07-18",
            status="incomplete",
            incomplete_details={"reason": "content_filter"},
            output=[],
        )
        model = LiteLLMModel(name="gpt-4o-mini-2024-07-18")

        with (
            patch("lmi.llms.litellm.aresponses", new=AsyncMock(return_value=response)),
            patch("lmi.llms.completion_cost", return_value=0.0),
        ):
            non_streaming = (await model._aresponses([], None))[0]
        streaming = model._build_result_from_response(response, [])

        for result in (non_streaming, streaming):
            assert result.messages
            assert len(result.messages) == 1
            assert result.messages[0].content is None
            assert result.messages[0].info == {
                "response_id": "resp_1",
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            }

    def test_incomplete_response_with_list_instructions_keeps_details(self) -> None:
        model = LiteLLMModel(name="gpt-4o-mini")
        raw_response = httpx.Response(
            200,
            json={
                "id": "resp_1",
                "created_at": 1,
                "model": model.name,
                "instructions": [{"role": "developer", "content": "Answer briefly."}],
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
                "output": [],
            },
        )
        response = OpenAIResponsesAPIConfig().transform_response_api_response(
            model.name, raw_response, Mock()
        )
        result = model._build_result_from_response(response, [])
        assert result.messages
        assert result.messages[0].info == {
            "response_id": "resp_1",
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
        }

    @pytest.mark.asyncio
    async def test_cache_usage_propagated(self) -> None:
        usage = ResponseAPIUsage(
            input_tokens=21,
            input_tokens_details={"cached_tokens": 3, "cache_write_tokens": 4},
            output_tokens=8,
            output_tokens_details={"reasoning_tokens": 0},
            total_tokens=29,
        )
        response = ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-4o-mini-2024-07-18",
            output=[],
            usage=usage,
        )
        model = LiteLLMModel(name="gpt-4o-mini-2024-07-18")

        with (
            patch("lmi.llms.litellm.aresponses", new=AsyncMock(return_value=response)),
            patch("lmi.llms.completion_cost", return_value=0.001),
        ):
            non_streaming = (await model._aresponses([], None))[0]
        streaming = model._build_result_from_response(response, [])

        for result in (non_streaming, streaming):
            assert result.prompt_count == 21
            assert result.completion_count == 8
            assert result.cache_read_tokens == 3
            assert result.cache_creation_tokens == 4

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.asyncio
    async def test_stream_error_message(self, nested: bool) -> None:
        error = {
            "message": "Request failed",
            "code": "bad_request",
            "type": "invalid_request_error",
        }
        event = ErrorEvent(
            type="error",
            sequence_number=0,
            **({"error": error} if nested else {"message": error["message"]}),
        )

        async def stream() -> AsyncIterator[ErrorEvent]:  # noqa: RUF029
            yield event

        model = LiteLLMModel(name="gpt-4o-mini-2024-07-18")
        with (
            patch("litellm.aresponses", AsyncMock(return_value=stream())),
            pytest.raises(
                RuntimeError, match="Responses API streaming error: Request failed"
            ),
        ):
            _ = [event async for event in await model._aresponses_iter([], None)]


class TestResponsesAPIIntegration:
    """Tests for Responses API call-level behavior with real API calls (VCR-recorded)."""

    @staticmethod
    def _responses_model(**extra_params: Any) -> LiteLLMModel:
        from lmi.config import LLMConfig, ModelSpec

        name = CommonLLMNames.OPENAI_TEST.value
        return LiteLLMModel(
            name=name,
            llm_config=LLMConfig(
                models=[ModelSpec.from_name(name, responses_api=True, **extra_params)]
            ),
        )

    @pytest.mark.parametrize(
        "extra_params",
        [{}, {"previous_response_id": "resp_configured"}],
        ids=["history-only", "history-and-config"],
    )
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.asyncio
    async def test_recover_missing_previous_response(
        self, streaming: bool, extra_params: dict[str, str]
    ) -> None:
        model = self._responses_model(**extra_params)
        messages = [
            Message(role="user", content="First question"),
            Message(
                role="assistant",
                content="First answer",
                info={"response_id": "resp_old"},
            ),
            Message(role="user", content="Follow-up"),
        ]
        requests: list[dict[str, Any]] = []

        def send(request: httpx.Request, **_kwargs: Any) -> httpx.Response:
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return httpx.Response(
                    400,
                    request=request,
                    json={
                        "error": {
                            "code": "previous_response_not_found",
                            "message": "Missing response",
                        }
                    },
                )
            response = ResponsesAPIResponse(
                id="resp_new", model=model.name, created_at=0, output=[]
            )
            if streaming:
                event = {
                    "type": "response.completed",
                    "response": response.model_dump(),
                }
                return httpx.Response(
                    200,
                    request=request,
                    text=f"data: {json.dumps(event)}\n\n",
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(200, request=request, json=response.model_dump())

        with patch.object(httpx.AsyncClient, "send", AsyncMock(side_effect=send)):
            results = await model.call(messages, callbacks=[] if streaming else None)

        assert results[-1].response_id
        first, replay = requests
        assert first.pop("previous_response_id") == "resp_old"
        assert first.pop("input") == _convert_to_responses_input(messages[-1:])
        assert "previous_response_id" not in replay
        assert replay.pop("input") == _convert_to_responses_input(messages)
        assert replay == first

    @pytest.mark.parametrize(
        ("code", "response_id", "attempts"),
        [
            ("invalid_value", "resp_old", 1),
            ("previous_response_not_found", None, 1),
            ("previous_response_not_found", "resp_old", 2),
        ],
    )
    @pytest.mark.asyncio
    async def test_previous_response_error_propagates(
        self, code: str, response_id: str | None, attempts: int
    ) -> None:
        model = self._responses_model()
        messages = [
            Message(role="assistant", content="Hi", info={"response_id": response_id}),
            Message(role="user", content="Continue"),
        ]

        def reject(request: httpx.Request, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(
                400,
                request=request,
                json={"error": {"code": code, "message": "Request rejected"}},
            )

        with (
            patch.object(
                httpx.AsyncClient, "send", AsyncMock(side_effect=reject)
            ) as send,
            pytest.raises(litellm.BadRequestError),
        ):
            await model.call(messages)
        assert send.await_count == attempts

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.asyncio
    async def test_stale_configured_response_id_propagates(
        self, streaming: bool
    ) -> None:
        model = self._responses_model(previous_response_id="resp_old")
        error = litellm.BadRequestError(
            message="Missing response",
            model=model.name,
            llm_provider="openai",
            response=httpx.Response(
                400,
                request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
            ),
            body={"code": "previous_response_not_found"},
        )
        with (
            patch("litellm.aresponses", AsyncMock(side_effect=error)) as send,
            pytest.raises(litellm.BadRequestError) as raised,
        ):
            await model.call(
                [Message(role="user", content="Continue")],
                callbacks=[] if streaming else None,
            )
        assert raised.value is error
        send.assert_awaited_once()
        assert send.await_args is not None
        assert send.await_args.kwargs["previous_response_id"] == "resp_old"

    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    @pytest.mark.asyncio
    async def test_basic_call(self) -> None:
        """First turn: full history sent, response_id returned."""
        model = self._responses_model()
        messages = [
            Message(role="system", content="Respond with single words."),
            Message(role="user", content="What color is the sky?"),
        ]
        results = await model.call(messages)

        assert len(results) == 1
        result = results[0]
        assert result.text
        assert result.response_id is not None
        assert result.response_id.startswith("resp_")
        assert result.messages is not None
        assert result.messages[0].info is not None
        assert result.messages[0].info["response_id"] == result.response_id

    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    @pytest.mark.asyncio
    async def test_multi_turn_stateful(self) -> None:
        """Second turn uses previous_response_id, sends only delta."""
        model = self._responses_model()

        messages_turn1 = [
            Message(role="system", content="Respond with single words."),
            Message(role="user", content="What color is the sky?"),
        ]
        results1 = await model.call(messages_turn1)

        assert results1[0].response_id is not None
        assert results1[0].messages is not None
        first_response_msg = results1[0].messages[0]

        messages_turn2 = [
            *messages_turn1,
            first_response_msg,
            Message(role="user", content="And grass?"),
        ]
        results2 = await model.call(messages_turn2)

        assert len(results2) == 1
        assert results2[0].text
        assert results2[0].response_id is not None
        assert results2[0].response_id != results1[0].response_id

    @pytest.mark.vcr(match_on=[*VCR_DEFAULT_MATCH_ON, "body"])
    @pytest.mark.asyncio
    async def test_responses_api_off_ignores_response_id(self) -> None:
        """When a model's `responses_api` is False, response_id in Message.info is inert."""
        model = LiteLLMModel(name=CommonLLMNames.OPENAI_TEST.value)
        messages = [
            Message(role="user", content="Hello"),
            Message(
                role="assistant",
                content="Hi!",
                info={"response_id": "resp_ignored"},
            ),
            Message(role="user", content="How are you?"),
        ]
        results = await model.call(messages)

        assert len(results) == 1
        assert results[0].response_id is None


class TestWithoutDefaultN:
    """`_without_default_n` drops `n=1`, which some models reject outright."""

    def test_drops_n_of_one(self) -> None:
        call_kwargs = {"model": "openai/gpt-6.2-sol", "n": 1}
        assert _without_default_n(call_kwargs) == {"model": "openai/gpt-6.2-sol"}
        assert call_kwargs == {"model": "openai/gpt-6.2-sol", "n": 1}

    def test_keeps_n_above_one(self) -> None:
        call_kwargs = {"model": "openai/gpt-4o", "n": 3}
        assert _without_default_n(call_kwargs) == call_kwargs

    def test_without_n_is_noop(self) -> None:
        call_kwargs = {"model": "openai/gpt-4o"}
        assert _without_default_n(call_kwargs) == call_kwargs


class TestModifyCallKwargs:
    """`_modify_call_kwargs` reshapes reasoning into OpenRouter's request body."""

    GLM: ClassVar[str] = "openrouter/z-ai/glm-5.2"

    def test_reasoning_effort_moved_into_extra_body(self) -> None:
        out = _modify_call_kwargs({"model": self.GLM, "reasoning_effort": "high"})
        assert "reasoning_effort" not in out
        assert out["extra_body"] == {"reasoning": {"effort": "high"}}

    def test_merges_into_existing_extra_body(self) -> None:
        # A caller-set provider.only (e.g. from ModelSpec.extra_params) is preserved.
        out = _modify_call_kwargs({
            "model": self.GLM,
            "reasoning_effort": "medium",
            "extra_body": {"provider": {"only": ["fireworks"]}},
        })
        assert out["extra_body"] == {
            "provider": {"only": ["fireworks"]},
            "reasoning": {"effort": "medium"},
        }

    def test_non_openrouter_model_untouched(self) -> None:
        call_kwargs = {"model": "anthropic/claude-opus-4-6", "reasoning_effort": "high"}
        assert _modify_call_kwargs(call_kwargs) == call_kwargs

    def test_openrouter_without_reasoning_effort_is_noop(self) -> None:
        call_kwargs = {
            "model": self.GLM,
            "extra_body": {"provider": {"only": ["wandb"]}},
        }
        assert _modify_call_kwargs(call_kwargs) == call_kwargs

    def test_stateless_does_not_mutate_input_or_shared_extra_body(self) -> None:
        # A fallback chain reuses call_kwargs and a ModelSpec's extra_body for the
        # next provider, so neither may be mutated in place.
        shared_extra_body = {"provider": {"only": ["fireworks"]}}
        call_kwargs = {
            "model": self.GLM,
            "reasoning_effort": "high",
            "extra_body": shared_extra_body,
        }
        out = _modify_call_kwargs(call_kwargs)
        # input untouched
        assert call_kwargs["reasoning_effort"] == "high"
        assert call_kwargs["extra_body"] is shared_extra_body
        assert shared_extra_body == {"provider": {"only": ["fireworks"]}}
        # transformation is only on the returned copy
        assert "reasoning_effort" not in out
        assert out["extra_body"]["reasoning"] == {"effort": "high"}
