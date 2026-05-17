import os
import pytest
from unittest.mock import patch, MagicMock
from agent_server.utils import validate_required_config, get_databricks_host_from_env


class TestConfigValidation:
    """Test configuration validation for the agent."""
    
    def test_validate_required_config_success(self, monkeypatch):
        """Test successful validation with all required config present."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.setenv("GENIE_SPACE_ID", "test_genie_id")
        
        # Mock WorkspaceClient to return a valid host
        mock_config = MagicMock()
        mock_config.host = "https://test.databricks.com"
        mock_workspace_client = MagicMock()
        mock_workspace_client.config = mock_config
        
        with patch('agent_server.utils.WorkspaceClient', return_value=mock_workspace_client):
            # Should not raise any exception
            validate_required_config()
    
    def test_validate_required_config_missing_catalog(self, monkeypatch):
        """Test validation fails when DATABRICKS_CATALOG is missing."""
        monkeypatch.delenv("DATABRICKS_CATALOG", raising=False)
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.setenv("GENIE_SPACE_ID", "test_genie_id")
        
        with pytest.raises(ValueError) as exc_info:
            validate_required_config()
        assert "DATABRICKS_CATALOG" in str(exc_info.value)
    
    def test_validate_required_config_missing_schema(self, monkeypatch):
        """Test validation fails when DATABRICKS_SCHEMA is missing."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.delenv("DATABRICKS_SCHEMA", raising=False)
        monkeypatch.setenv("GENIE_SPACE_ID", "test_genie_id")
        
        with pytest.raises(ValueError) as exc_info:
            validate_required_config()
        assert "DATABRICKS_SCHEMA" in str(exc_info.value)
    
    def test_validate_required_config_missing_genie_space_id(self, monkeypatch):
        """Test validation fails when GENIE_SPACE_ID is missing."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.delenv("GENIE_SPACE_ID", raising=False)
        
        with pytest.raises(ValueError) as exc_info:
            validate_required_config()
        assert "GENIE_SPACE_ID" in str(exc_info.value)
    
    def test_validate_required_config_invalid_host(self, monkeypatch):
        """Test validation fails when Databricks host is invalid."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.setenv("GENIE_SPACE_ID", "test_genie_id")
        
        # Mock WorkspaceClient to raise an exception
        with patch('agent_server.utils.WorkspaceClient', side_effect=Exception("Config error")):
            with pytest.raises(ValueError) as exc_info:
                validate_required_config()
            assert "Databricks host configuration is invalid" in str(exc_info.value)
    
    def test_validate_required_config_host_not_https(self, monkeypatch):
        """Test validation fails when host doesn't start with https://."""
        monkeypatch.setenv("DATABRICKS_CATALOG", "test_catalog")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "test_schema")
        monkeypatch.setenv("GENIE_SPACE_ID", "test_genie_id")
        
        # Mock WorkspaceClient to return a non-https host
        mock_config = MagicMock()
        mock_config.host = "http://test.databricks.com"
        mock_workspace_client = MagicMock()
        mock_workspace_client.config = mock_config
        
        with patch('agent_server.utils.WorkspaceClient', return_value=mock_workspace_client):
            with pytest.raises(ValueError) as exc_info:
                validate_required_config()
            assert "must start with 'https://'" in str(exc_info.value)
    
    def test_get_databricks_host_from_env_success(self):
        """Test successful retrieval of Databricks host."""
        mock_config = MagicMock()
        mock_config.host = "https://test.databricks.com"
        mock_workspace_client = MagicMock()
        mock_workspace_client.config = mock_config
        
        with patch('agent_server.utils.WorkspaceClient', return_value=mock_workspace_client):
            host = get_databricks_host_from_env()
            assert host == "https://test.databricks.com"
    
    def test_get_databricks_host_from_env_failure(self):
        """Test failure when WorkspaceClient cannot be initialized."""
        with patch('agent_server.utils.WorkspaceClient', side_effect=Exception("Auth error")):
            with pytest.raises(ValueError) as exc_info:
                get_databricks_host_from_env()
            assert "Failed to get Databricks host" in str(exc_info.value)
    
    def test_get_databricks_host_from_env_empty_host(self):
        """Test failure when host is empty."""
        mock_config = MagicMock()
        mock_config.host = None
        mock_workspace_client = MagicMock()
        mock_workspace_client.config = mock_config
        
        with patch('agent_server.utils.WorkspaceClient', return_value=mock_workspace_client):
            with pytest.raises(ValueError) as exc_info:
                get_databricks_host_from_env()
            assert "Databricks host is not configured" in str(exc_info.value)
