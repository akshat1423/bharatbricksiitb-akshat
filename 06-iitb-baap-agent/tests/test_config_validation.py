import os
import pytest
from unittest.mock import patch, MagicMock
from databricks.sdk import WorkspaceClient

from agent_server.utils import (
    get_databricks_host_from_env,
    validate_required_config,
)


class TestConfigValidation:
    """Test configuration validation functions."""
    
    def test_get_databricks_host_from_env_success(self):
        """Test successful retrieval of Databricks host."""
        mock_host = "https://test.cloud.databricks.com"
        mock_config = MagicMock()
        mock_config.host = mock_host
        mock_workspace_client = MagicMock()
        mock_workspace_client.config = mock_config
        
        with patch('agent_server.utils.WorkspaceClient', return_value=mock_workspace_client):
            host = get_databricks_host_from_env()
            assert host == mock_host
    
    def test_get_databricks_host_from_env_missing_host(self):
        """Test when WorkspaceClient config has no host."""
        mock_config = MagicMock()
        mock_config.host = None
        mock_workspace_client = MagicMock()
        mock_workspace_client.config = mock_config
        
        with patch('agent_server.utils.WorkspaceClient', return_value=mock_workspace_client):
            with pytest.raises(ValueError, match="Databricks host not found"):
                get_databricks_host_from_env()
    
    def test_get_databricks_host_from_env_invalid_format(self):
        """Test when host doesn't start with http:// or https://."""
        mock_config = MagicMock()
        mock_config.host = "invalid-host"
        mock_workspace_client = MagicMock()
        mock_workspace_client.config = mock_config
        
        with patch('agent_server.utils.WorkspaceClient', return_value=mock_workspace_client):
            with pytest.raises(ValueError, match="must start with"):
                get_databricks_host_from_env()
    
    def test_get_databricks_host_from_env_exception(self):
        """Test when WorkspaceClient initialization fails."""
        with patch('agent_server.utils.WorkspaceClient', side_effect=Exception("Auth failed")):
            with pytest.raises(ValueError, match="Failed to initialize"):
                get_databricks_host_from_env()
    
    def test_validate_required_config_success(self, monkeypatch):
        """Test successful validation with all required environment variables."""
        # Set up environment variables
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.setenv("GENIE_SPACE_ID", "0123456789abcdef0123456789abcdef")
        
        # Mock get_databricks_host_from_env to return a valid host
        with patch('agent_server.utils.get_databricks_host_from_env') as mock_get_host:
            mock_get_host.return_value = "https://test.cloud.databricks.com"
            # Should not raise any exception
            validate_required_config()
    
    def test_validate_required_config_missing_vars(self, monkeypatch):
        """Test validation when environment variables are missing."""
        # Clear environment variables
        monkeypatch.delenv("DATABRICKS_CATALOG", raising=False)
        monkeypatch.delenv("DATABRICKS_SCHEMA", raising=False)
        monkeypatch.delenv("GENIE_SPACE_ID", raising=False)
        
        with pytest.raises(ValueError, match="Missing required environment variables"):
            validate_required_config()
    
    def test_validate_required_config_empty_vars(self, monkeypatch):
        """Test validation when environment variables are empty strings."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "  ")
        monkeypatch.setenv("GENIE_SPACE_ID", "0123456789abcdef0123456789abcdef")
        
        with patch('agent_server.utils.get_databricks_host_from_env') as mock_get_host:
            mock_get_host.return_value = "https://test.cloud.databricks.com"
            with pytest.raises(ValueError, match="cannot be empty"):
                validate_required_config()
    
    def test_validate_required_config_host_validation_fails(self, monkeypatch):
        """Test validation when host validation fails."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.setenv("GENIE_SPACE_ID", "0123456789abcdef0123456789abcdef")
        
        with patch('agent_server.utils.get_databricks_host_from_env') as mock_get_host:
            mock_get_host.side_effect = ValueError("Host validation failed")
            with pytest.raises(ValueError, match="Host validation failed"):
                validate_required_config()
    
    def test_validate_required_config_warning_for_genie_space_id(self, monkeypatch, caplog):
        """Test warning for non-standard GENIE_SPACE_ID."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.setenv("GENIE_SPACE_ID", "short-id")
        
        with patch('agent_server.utils.get_databricks_host_from_env') as mock_get_host:
            mock_get_host.return_value = "https://test.cloud.databricks.com"
            validate_required_config()
            
            # Check for warning in logs
            assert "doesn't look like a standard 32-character hex string" in caplog.text
