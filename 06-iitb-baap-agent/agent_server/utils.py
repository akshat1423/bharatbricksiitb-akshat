import logging
import os
from typing import Any, AsyncGenerator, AsyncIterator, Optional

from databricks.sdk import WorkspaceClient
from databricks_langchain.chat_models import json
from langchain.messages import AIMessageChunk, ToolMessage
from mlflow.genai.agent_server import get_request_headers
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentStreamEvent,
    create_text_delta,
    output_to_responses_items_stream,
)


def get_session_id(request: ResponsesAgentRequest) -> str | None:
    if request.context and request.context.conversation_id:
        return request.context.conversation_id
    if request.custom_inputs and isinstance(request.custom_inputs, dict):
        return request.custom_inputs.get("session_id")
    return None


def get_user_workspace_client() -> WorkspaceClient:
    token = get_request_headers().get("x-forwarded-access-token")
    return WorkspaceClient(token=token, auth_type="pat")


def get_databricks_host_from_env() -> str:
    """
    Get Databricks host from environment configuration.
    Raises ValueError with clear error message if configuration is invalid.
    """
    try:
        w = WorkspaceClient()
        host = w.config.host
        if not host:
            raise ValueError(
                "Databricks host not found in configuration. "
                "Please ensure DATABRICKS_HOST environment variable is set or "
                "~/.databrickscfg is properly configured."
            )
        # Ensure host starts with https://
        if not host.startswith("https://"):
            # Try to prepend https:// if missing
            host = f"https://{host}"
        return host.rstrip("/")
    except Exception as e:
        error_msg = (
            f"Failed to get Databricks host from environment: {e}. "
            "Please verify your Databricks configuration. "
            "Set DATABRICKS_HOST environment variable or configure ~/.databrickscfg. "
            "For more details, see: https://docs.databricks.com/en/dev-tools/auth.html"
        )
        logging.exception(error_msg)
        raise ValueError(error_msg) from e


def validate_agent_config(catalog: str, schema: str, genie_space_id: str) -> None:
    """
    Validate required configuration for the agent.
    Raises ValueError with clear error messages for any invalid/missing configuration.
    """
    errors = []
    
    if not catalog or not isinstance(catalog, str) or catalog.strip() == "":
        errors.append(
            "DATABRICKS_CATALOG environment variable is missing or empty. "
            "Please set it to a valid catalog name (e.g., 'dbdemos_vishesh')."
        )
    
    if not schema or not isinstance(schema, str) or schema.strip() == "":
        errors.append(
            "DATABRICKS_SCHEMA environment variable is missing or empty. "
            "Please set it to a valid schema name (e.g., 'bharat_bricks')."
        )
    
    if not genie_space_id or not isinstance(genie_space_id, str) or genie_space_id.strip() == "":
        errors.append(
            "GENIE_SPACE_ID environment variable is missing or empty. "
            "Please set it to a valid Genie space ID (e.g., '01f1294bf4441d919d11ea6b4796f9da')."
        )
    
    if errors:
        error_msg = "Agent configuration validation failed:\n" + "\n".join(f"- {error}" for error in errors)
        logging.error(error_msg)
        raise ValueError(error_msg)


async def process_agent_astream_events(
    async_stream: AsyncIterator[Any],
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """
    Generic helper to process agent stream events and yield ResponsesAgentStreamEvent objects.

    Args:
        async_stream: The async iterator from agent.astream()
    """
    async for event in async_stream:
        if event[0] == "updates":
            for node_data in event[1].values():
                if len(node_data.get("messages", [])) > 0:
                    for msg in node_data["messages"]:
                        if isinstance(msg, ToolMessage) and not isinstance(msg.content, str):
                            msg.content = json.dumps(msg.content)
                    for item in output_to_responses_items_stream(node_data["messages"]):
                        yield item
        elif event[0] == "messages":
            try:
                chunk = event[1][0]
                if isinstance(chunk, AIMessageChunk) and (content := chunk.content):
                    yield ResponsesAgentStreamEvent(
                        **create_text_delta(delta=content, item_id=chunk.id)
                    )
            except Exception as e:
                logging.exception(f"Error processing agent stream event: {e}")
