import os
import pytest
from unittest.mock import patch, MagicMock
from agent_server.utils import (
    get_databricks_host_from_env,
    validate_agent_config,
)


class TestConfigValidation:
    """Test configuration validation functions."""
    
    def test_validate_agent_config_valid(self):
        """Test validation with valid configuration."""
        # Should not raise any exception
        validate_agent_config("test_catalog", "test_schema", "test_genie_id")
    
    def test_validate_agent_config_missing_catalog(self):
        """Test validation with missing catalog."""
        with pytest.raises(ValueError) as exc_info:
            validate_agent_config("", "test_schema", "test_genie_id")
        assert "DATABRICKS_CATALOG" in str(exc_info.value)
        
        with pytest.raises(ValueError) as exc_info:
            validate_agent_config(None, "test_schema", "test_genie_id")
        assert "DATABRICKS_CATALOG" in str(exc_info.value)
    
    def test_validate_agent_config_missing_schema(self):
        """Test validation with missing schema."""
        with pytest.raises(ValueError) as exc_info:
            validate_agent_config("test_catalog", "", "test_genie_id")
        assert "DATABRICKS_SCHEMA" in str(exc_info.value)
        
        with pytest.raises(ValueError) as exc_info:
            validate_agent_config("test_catalog", None, "test_genie_id")
        assert "DATABRICKS_SCHEMA" in str(exc_info.value)
    
    def test_validate_agent_config_missing_genie_space_id(self):
        """Test validation with missing Genie space ID."""
        with pytest.raises(ValueError) as exc_info:
            validate_agent_config("test_catalog", "test_schema", "")
        assert "GENIE_SPACE_ID" in str(exc_info.value)
        
        with pytest.raises(ValueError) as exc_info:
            validate_agent_config("test_catalog", "test_schema", None)
        assert "GENIE_SPACE_ID" in str(exc_info.value)
    
    def test_validate_agent_config_multiple_errors(self):
        """Test validation with multiple missing configuration."""
        with pytest.raises(ValueError) as exc_info:
            validate_agent_config("", "", "")
        error_msg = str(exc_info.value)
        assert "DATABRICKS_CATALOG" in error_msg
        assert "DATABRICKS_SCHEMA" in error_msg
        assert "GENIE_SPACE_ID" in error_msg
    
    @patch('agent_server.utils.WorkspaceClient')
    def test_get_databricks_host_from_env_success(self, mock_workspace_client):
        """Test successful retrieval of Databricks host."""
        mock_config = MagicMock()
        mock_config.host = "https://test.cloud.databricks.com"
        mock_instance = MagicMock()
        mock_instance.config = mock_config
        mock_workspace_client.return_value = mock_instance
        
        host = get_databricks_host_from_env()
        assert host == "https://test.cloud.databricks.com"
    
    @patch('agent_server.utils.WorkspaceClient')
    def test_get_databricks_host_from_env_missing_host(self, mock_workspace_client):
        """Test when WorkspaceClient config has empty host."""
        mock_config = MagicMock()
        mock_config.host = ""
        mock_instance = MagicMock()
        mock_instance.config = mock_config
        mock_workspace_client.return_value = mock_instance
        
        with pytest.raises(ValueError) as exc_info:
            get_databricks_host_from_env()
        assert "Databricks host not found" in str(exc_info.value)
    
    @patch('agent_server.utils.WorkspaceClient')
    def test_get_databricks_host_from_env_exception(self, mock_workspace_client):
        """Test when WorkspaceClient raises an exception."""
        mock_workspace_client.side_effect = Exception("Configuration error")
        
        with pytest.raises(ValueError) as exc_info:
            get_databricks_host_from_env()
        assert "Failed to get Databricks host" in str(exc_info.value)
    
    @patch('agent_server.utils.WorkspaceClient')
    def test_get_databricks_host_from_env_adds_https(self, mock_workspace_client):
        """Test that https:// is added if missing."""
        mock_config = MagicMock()
        mock_config.host = "test.cloud.databricks.com"
        mock_instance = MagicMock()
        mock_instance.config = mock_config
        mock_workspace_client.return_value = mock_instance
        
        host = get_databricks_host_from_env()
        assert host == "https://test.cloud.databricks.com"
    
    @patch('agent_server.utils.WorkspaceClient')
    def test_get_databricks_host_from_env_strips_trailing_slash(self, mock_workspace_client):
        """Test that trailing slash is removed."""
        mock_config = MagicMock()
        mock_config.host = "https://test.cloud.databricks.com/"
        mock_instance = MagicMock()
        mock_instance.config = mock_config
        mock_workspace_client.return_value = mock_instance
        
        host = get_databricks_host_from_env()
        assert host == "https://test.cloud.databricks.com"
