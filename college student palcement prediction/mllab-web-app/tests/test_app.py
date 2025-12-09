import pytest
from app.main import app

@pytest.fixture
def client():
    with app.test_client() as client:
        yield client

def test_index_page(client):
    response = client.get('/')
    assert response.status_code == 200
    assert b'Welcome to the ML Lab Web App' in response.data

def test_analysis_page(client):
    response = client.get('/analysis')
    assert response.status_code == 200
    assert b'Data Analysis Results' in response.data

def test_non_existent_page(client):
    response = client.get('/non-existent')
    assert response.status_code == 404