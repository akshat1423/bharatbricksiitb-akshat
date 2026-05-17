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
    Raises ValueError with clear message if host cannot be determined.
    """
    try:
        w = WorkspaceClient()
        host = w.config.host
        if not host:
            raise ValueError("Databricks host is not configured in the environment.")
        return host
    except Exception as e:
        error_msg = (
            "Failed to get Databricks host from environment. "
            "Please ensure Databricks configuration is properly set up. "
            "Common causes: missing DATABRICKS_HOST environment variable, "
            "or ~/.databrickscfg file not configured. "
            f"Original error: {e}"
        )
        logging.exception(error_msg)
        raise ValueError(error_msg) from e


def validate_required_config() -> None:
    """
    Validate all required configuration for the agent.
    Raises ValueError with clear messages for any missing or invalid config.
    """
    # Validate CATALOG
    catalog = os.environ.get("DATABRICKS_CATALOG")
    if not catalog:
        raise ValueError(
            "DATABRICKS_CATALOG environment variable is not set. "
            "Please set it to your Unity Catalog catalog name (e.g., 'dbdemos_vishesh')."
        )
    
    # Validate SCHEMA
    schema = os.environ.get("DATABRICKS_SCHEMA")
    if not schema:
        raise ValueError(
            "DATABRICKS_SCHEMA environment variable is not set. "
            "Please set it to your Unity Catalog schema name (e.g., 'bharat_bricks')."
        )
    
    # Validate GENIE_SPACE_ID
    genie_space_id = os.environ.get("GENIE_SPACE_ID")
    if not genie_space_id:
        raise ValueError(
            "GENIE_SPACE_ID environment variable is not set. "
            "Please set it to your Genie space ID (e.g., '01f1294bf4441d919d11ea6b4796f9da')."
        )
    
    # Validate Databricks host
    try:
        host = get_databricks_host_from_env()
        if not host.startswith("https://"):
            raise ValueError(
                f"Databricks host must start with 'https://'. Current value: {host}"
            )
    except Exception as e:
        # Re-raise with more context
        raise ValueError(
            "Databricks host configuration is invalid. "
            "Please check your Databricks configuration. "
            f"Details: {e}"
        ) from e
    
    logging.info(
        f"Configuration validated successfully: "
        f"CATALOG={catalog}, SCHEMA={schema}, GENIE_SPACE_ID={genie_space_id}"
    )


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
