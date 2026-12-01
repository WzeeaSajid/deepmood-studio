"""Basic API regression checks for the portfolio web front end.

Run: python -m pytest -q
"""
from io import BytesIO
import pytest
import torch
import app as server
from deepmood.model import MoodTransferNet

from fastapi.testclient import TestClient
from PIL import Image

from app import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def temporary_model(tmp_path, monkeypatch):
    ck = tmp_path / "test_model.pt"
    model = MoodTransferNet(width=8)
    torch.save({"architecture": "MoodTransferNet-v1", "state_dict": model.state_dict(),
                "width": 8, "epoch": 1, "trained_from_scratch": True}, ck)
    monkeypatch.setattr(server, "checkpoint_path", lambda: ck)
    yield


def sample_png(color=(70, 120, 170)) -> bytes:
    im = Image.new('RGB', (50, 40), color)
    buf = BytesIO()
    im.save(buf, 'PNG')
    return buf.getvalue()


def test_studio_home_and_status():
    home = client.get('/')
    assert home.status_code == 200
    assert 'Same moment.' in home.text
    assert 'Mood collection' in home.text
    status = client.get('/api/status')
    assert status.status_code == 200
    assert 'checkpoint' in status.json()


def test_studio_rejects_missing_original():
    response = client.post('/api/transfer', data={'preset':'amber'})
    assert response.status_code == 422


def test_studio_transfer_accepts_preset_without_cloud():
    response = client.post('/api/transfer', data={'preset':'amber','intensity':'0.0','size':'256'},
                           files={'content':('input.png',sample_png(),'image/png')})
    assert response.status_code == 200
    data = response.json()
    assert data['width'] == 50 and data['height'] == 40
    assert data['result'].startswith('data:image/png;base64,')
    assert data['metrics']['content_pixel_mae'] == 0.0


def test_studio_rejects_invalid_preset():
    response = client.post('/api/transfer', data={'preset':'not-a-real-preset'},
                           files={'content':('input.png',sample_png(),'image/png')})
    assert response.status_code == 422


def test_browse_presets_navigates_to_real_choices():
    home = client.get('/').text
    assert 'id="browse-moods" href="#moods"' in home
    assert 'id="moods" tabindex="-1" role="region" aria-labelledby="moods-title"' in home
    assert home.count('data-preset=') == 6
    assert 'Six visual references' in home
    js = client.get('/assets/app.js').text
    assert "$('browse-moods').addEventListener('click'" in js
    assert "setPreset(selectedPreset)" not in js
    css = client.get('/assets/style.css').text
    assert '.mood-bar:target' in css

def test_refined_editor_and_accessibility():
    home = client.get('/').text
    assert 'Same moment.' in home
    assert 'refinement.css' in home
    assert 'aria-controls="sidebar" aria-expanded="false"' in home
    assert 'id="browse-moods" href="#moods"' in home
    assert 'Mood reference' in home
    assert 'Choose a reference or a preset' in home
    assert client.get('/assets/refinement.css').status_code == 200
    app_js = client.get('/assets/app.js').text
    assert 'syncNavigation()' in app_js
    assert "event.key === 'Escape'" in app_js
    assert 'prefers-reduced-motion: reduce' in app_js


def test_original_collage_remains_with_preset_fixes():
    home = client.get("/").text
    assert "Same moment." in home and "Different feeling." in home
    assert "hero--original" in home
    for name in ("hero_side.jpg", "hero_main.jpg", "hero_small.jpg"):
        assert name in home
    assert "hero-sample" not in home
    assert "original-hero.css" in home
    assert client.get("/assets/original-hero.css").status_code == 200
    assert 'id="browse-moods" href="#moods"' in home
