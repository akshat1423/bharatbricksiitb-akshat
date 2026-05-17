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
                "Please ensure you have configured Databricks CLI or set DATABRICKS_HOST environment variable. "
                "See https://docs.databricks.com/en/dev-tools/cli/auth.html for setup instructions."
            )
        # Validate host format
        if not (host.startswith("https://") or host.startswith("http://")):
            raise ValueError(
                f"Databricks host must start with 'https://' or 'http://'. Current value: '{host}'. "
                "Please check your configuration."
            )
        return host
    except Exception as e:
        # Log the full error for debugging
        logging.exception("Failed to get Databricks host from environment")
        # Provide user-friendly error message
        raise ValueError(
            "Failed to initialize Databricks configuration. "
            "Please ensure you have valid Databricks credentials configured. "
            "You can set them via environment variables (DATABRICKS_HOST, DATABRICKS_TOKEN) "
            "or using Databricks CLI configuration. "
            f"Original error: {str(e)}"
        ) from e


def validate_required_config() -> None:
    """
    Validate all required configuration for the agent.
    Raises ValueError with clear error messages for any missing or invalid configuration.
    """
    # Validate environment variables
    required_env_vars = {
        "DATABRICKS_CATALOG": os.environ.get("DATABRICKS_CATALOG"),
        "DATABRICKS_SCHEMA": os.environ.get("DATABRICKS_SCHEMA"),
        "GENIE_SPACE_ID": os.environ.get("GENIE_SPACE_ID"),
    }
    
    missing_vars = [var for var, value in required_env_vars.items() if not value]
    if missing_vars:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing_vars)}. "
            "Please set these variables in your environment or in databricks.yml/app.yaml. "
            "Refer to the project README for configuration instructions."
        )
    
    # Validate that values are not empty strings
    empty_vars = [var for var, value in required_env_vars.items() if value and value.strip() == ""]
    if empty_vars:
        raise ValueError(
            f"Environment variables cannot be empty: {', '.join(empty_vars)}. "
            "Please provide valid values."
        )
    
    # Validate GENIE_SPACE_ID format (should be a 32-character hex string)
    genie_space_id = required_env_vars["GENIE_SPACE_ID"]
    if genie_space_id and len(genie_space_id.strip()) != 32:
        logging.warning(
            f"GENIE_SPACE_ID '{genie_space_id}' doesn't look like a standard 32-character hex string. "
            "This may cause issues with Genie MCP server connections."
        )
    
    # Validate Databricks host
    try:
        host = get_databricks_host_from_env()
        logging.info(f"Validated Databricks host: {host}")
    except ValueError as e:
        raise ValueError(f"Databricks host validation failed: {str(e)}") from e
    
    logging.info("All required configuration validated successfully")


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
