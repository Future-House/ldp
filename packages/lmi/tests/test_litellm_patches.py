"""Tests for LiteLLM patches applied in lmi.litellm_patches.

These tests verify that the monkeypatches are correctly applied without
requiring actual API calls.
"""

from unittest.mock import Mock

import litellm
import pytest
from litellm.llms.vertex_ai.gemini import transformation


class TestModelDumpPatch:
    """Tests for the OpenAI BaseModel.model_dump pydantic v2 fix."""

    def test_model_dump_handles_none_by_alias(self):
        """Verify model_dump handles by_alias=None without failing."""
        from openai._models import BaseModel as OpenAIBaseModel

        # Create a simple model instance for testing
        # The patch should make this not raise when by_alias=None
        class TestModel(OpenAIBaseModel):
            test_field: str = "test"

        model = TestModel()
        assert "test_field" in model.model_dump(by_alias=None)


class TestVertexCachingPatch:
    """Tests for the Vertex AI context caching fix."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cache_id", [None, "projects/123/locations/us/cachedContents/abc"]
    )
    async def test_async_vertex_request(self, cache_id):
        assert litellm.modify_params is False
        body = await transformation.async_transform_request_body(
            gemini_api_key=None,
            messages=[
                {"role": "system", "content": "Be helpful"},
                {"role": "user", "content": "Hello"},
            ],
            api_base=None,
            model="gemini-2.5-flash",
            client=None,
            timeout=10,
            extra_headers=None,
            optional_params={
                "cached_content": cache_id,
                "tools": [{"function_declarations": [{"name": "test_tool"}]}],
                "tool_choice": {"function_calling_config": {"mode": "AUTO"}},
            },
            logging_obj=Mock(),
            custom_llm_provider="vertex_ai",
            litellm_params={},
            vertex_project="123",
            vertex_location="us",
            vertex_auth_header=None,
        )
        assert body["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
        fields = {"tools", "toolConfig", "system_instruction"}
        if cache_id is None:
            assert "cachedContent" not in body
            assert fields <= body.keys()
        else:
            assert body["cachedContent"] == cache_id
            assert fields.isdisjoint(body)
