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
                "width": 8, "train_images": 17, "epoch": 1, "trained_from_scratch": True}, ck)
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
    assert data['training_images'] == 17
    assert data['width'] == 50 and data['height'] == 40
    assert data['result'].startswith('data:image/png;base64,')
    assert data['metrics']['content_pixel_mae'] == 0.0


def test_studio_rejects_invalid_preset():
    response = client.post('/api/transfer', data={'preset':'not-a-real-preset'},
                           files={'content':('input.png',sample_png(),'image/png')})
    assert response.status_code == 422


def test_browse_presets_navigates_to_real_choices():
    home = client.get('/').text
    assert 'id="reference-drop" aria-controls="reference-input"' in home
    assert 'id="moods" tabindex="-1" role="region" aria-labelledby="moods-title"' in home
    assert home.count('data-preset=') == 6
    assert 'Choose your atmosphere' in home
    js = client.get('/assets/app.js').text
    assert "$('custom-preset').addEventListener('click', selectCustomReference)" in js
    assert "setPreset(selectedPreset)" not in js
    css = client.get('/assets/style.css').text
    assert '.mood-bar:target' in css

def test_refined_editor_and_accessibility():
    home = client.get('/').text
    assert 'Same moment.' in home
    assert 'refinement.css' in home
    assert 'aria-controls="sidebar" aria-expanded="false"' in home
    assert 'id="reference-drop" aria-controls="reference-input"' in home
    assert 'Upload custom reference' in home
    assert 'Choose your atmosphere' in home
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
    assert 'id="reference-drop" aria-controls="reference-input"' in home


def test_hero_call_to_action_is_not_clipped_and_interface_is_simplified():
    home = client.get('/').text
    assert 'Same moment.' in home and 'Different feeling.' in home
    for photo in ('hero_main.jpg','hero_side.jpg','hero_small.jpg'):
        assert photo in home
    assert 'cleanup.css' in home
    assert 'Start creating' in home
    assert 'A LITTLE INSPIRATION' not in home
    assert 'THE CREATIVE PLAYGROUND' not in home
    assert '2 INPUTS → 1 NEW IMAGE' not in home
    assert 'How it works' in home
    assert 'steps-grid' not in home
    stylesheet = client.get('/assets/cleanup.css')
    assert stylesheet.status_code == 200
    assert 'min-height:300px' in stylesheet.text


def test_interface_has_no_misleading_location_or_hosting_claims():
    page = client.get('/').text
    for phrase in ('Your images stay on your computer', 'Processed on your device',
                   'Working locally on your own computer', 'Local inference',
                   'Photos are processed by the connected DeepMood server', 'LOCAL FIRST'):
        assert phrase not in page
    assert 'Create a new mood' in page
    assert 'Upload custom reference' in page
    assert client.get('/assets/cleanup.css').status_code == 200


def test_three_step_process_and_model_card_consistency():
    home = client.get('/').text
    assert 'class="how-visual-steps"' in home
    assert home.count('class="how-visual-step"') == 4
    for label in ('Upload', 'Choose a reference', 'Set the intensity', 'Compare and download'):
        assert f'<h3>{label}</h3>' in home
    assert '<span class="stat-top">MODEL DETAILS</span>' in home
    assert 'TRAINING PHOTOGRAPHS' in home
    assert 'PHOTOS IN THE FULL EXPERIMENT' not in home
    assert 'id="reference-drop" aria-controls="reference-input"' in home
    assert client.get('/assets/craft-polish.css?v=1').status_code == 200
    status = client.get('/api/status').json()
    assert status['training_images'] == 17
    assert status['label'] == 'Trained on 17 photos'


def test_scrollspy_and_craft_details():
    home = client.get('/').text
    assert 'aria-current="location" data-nav' in home
    assert 'app.js?v=button-20261206' in home
    js = client.get('/assets/app.js?v=button-20261206').text
    assert 'new IntersectionObserver(updateActiveSection' in js
    for anchor in ("'#studio'", "'#moods'", "'#how-it-works'", "'#model-info'"):
        assert anchor in js
    assert "link.removeAttribute('aria-current')" in js
    assert "info.training_images ?? '—'" in js


def test_how_guide_does_not_reuse_existing_photos():
    page = client.get('/').text
    assert 'how-it-works.css?v=3' in page
    assert client.get('/assets/how-it-works.css?v=3').status_code == 200
    guide = page.split('class="how-section how-section--visual"')[1].split('class="about-section"')[0]
    assert guide.count('class="how-visual-step"') == 4
    assert 'images.unsplash.com' in guide
    for old_name in ('hero_main.jpg', 'hero_side.jpg', 'hero_small.jpg',
                     'amber.jpg', 'bloom.jpg', 'mist.jpg', 'twilight.jpg', 'film.jpg', 'wild.jpg'):
        assert old_name not in guide
    assert 'Illustrative color preview' in guide
    assert 'Illustration · not a CNN output' not in guide


def test_comparison_uses_same_city_street_photo_as_upload():
    page = client.get('/').text
    guide = page.split('class="how-section how-section--visual"')[1].split('class="about-section"')[0]
    source = guide.split('class="how-visual-frame how-visual-upload"')[1].split('</li>')[0]
    comparison = guide.split('class="how-visual-frame how-visual-compare"')[1].split('</li>')[0]
    assert 'City street.jpg' in source
    src_pattern = r'<img src="([^"]+)"'
    import re
    source_url = re.search(src_pattern, source).group(1)
    compare_urls = re.findall(src_pattern, comparison)
    assert len(compare_urls) == 2
    assert all(url == source_url for url in compare_urls)
    assert 'Illustration · not a CNN output' not in comparison


def test_comparison_sunset_tone_preserves_image_detail():
    css = client.get('/assets/how-it-works.css?v=3').text
    assert 'contrast(1.12) brightness(.94)' in css
    assert 'saturate(1.35)' in css
    assert '.how-compare-treated::after' in css
    assert 'mix-blend-mode: soft-light' in css
    assert 'brightness(1.15)' not in css


def test_settings_row_has_aligned_responsive_panels():
    page = client.get('/').text
    assert 'workspace-layout.css?v=1' in page
    assert '<div class="settings-group settings-panel">' in page
    assert '<div class="resolution-control settings-panel">' in page
    assert 'class="settings-divider"' not in page
    assert all(s in page for s in ('id="intensity"', 'id="size"', 'id="generate-button"'))
    stylesheet = client.get('/assets/settings-polish.css?v=1')
    assert stylesheet.status_code == 200
    css = stylesheet.text
    assert 'grid-template-columns: minmax(0, 1.6fr) minmax(210px, .72fr) minmax(225px, .78fr)' in css
    assert 'align-items: stretch' in css
    assert '.settings-bar > .generate-button' in css
    assert '@media (max-width: 1100px)' in css
    assert '@media (max-width: 690px)' in css


def test_illustrative_comparison_has_no_visible_disclaimer():
    page = client.get('/').text
    guide = page.split('class="how-section how-section--visual"')[1].split('class="about-section"')[0]
    assert 'Illustration · not a CNN output' not in guide
    assert 'Illustrative color preview' in guide
    assert 'how-compare-treated' in guide
    assert 'City street.jpg' in guide


def test_compact_workspace_layout_and_custom_reference_accessibility():
    home = client.get('/').text
    assert 'class="studio-editor-grid"' in home
    assert 'id="content-card"' in home
    assert 'class="mood-bar studio-mood-panel"' in home
    assert 'id="reference-card"' not in home
    assert 'id="reference-drop" aria-controls="reference-input"' in home
    assert 'id="reference-input" name="reference"' in home
    assert 'id="custom-preset" aria-pressed="false" hidden' in home
    assert 'id="reference-preview" alt="Your uploaded reference photograph"' in home
    assert home.count('data-preset=') == 6
    assert home.index('id="content-card"') < home.index('id="moods"')
    assert home.index('id="moods"') < home.index('id="intensity"')
    assert 'workspace-layout.css?v=1' in home
    css = client.get('/assets/workspace-layout.css?v=1')
    assert css.status_code == 200
    assert '.studio-editor-grid' in css.text
    assert 'grid-template-columns: repeat(3, minmax(0, 1fr))' in css.text
    assert '@media (max-width: 690px)' in css.text


def test_custom_reference_switching_preserves_uploaded_file():
    js = client.get('/assets/app.js?v=button-20261206').text
    assert 'let customReferenceFile = null' in js
    assert 'customReferenceFile = file' in js
    assert 'referenceFile = customReferenceFile' in js
    assert 'referenceFile = null' in js
    assert 'updateCustomSelection(true)' in js
    assert 'updateCustomSelection(false)' in js
    assert "if (type === 'reference') input.value = ''" in js
    assert "drop.tagName !== 'BUTTON'" in js
    assert "data.append('reference', referenceFile, referenceFile.name)" in js
    assert 'wireDrop(\'content\'); wireDrop(\'reference\')' in js


def test_transfer_accepts_custom_reference_photo():
    response = client.post(
        '/api/transfer',
        data={'preset':'amber','intensity':'0.0','size':'256'},
        files={
            'content':('input.png',sample_png((70,120,170)),'image/png'),
            'reference':('custom.png',sample_png((190,90,70)),'image/png'),
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert 'metrics' in data and 'palette_distance_before' in data['metrics']
    assert data['metrics']['palette_distance_before'] > 0


def test_unreadable_checkpoint_is_unavailable():
    server.checkpoint_path().write_bytes(b"broken checkpoint")
    assert client.get('/api/status').json()['ready'] is False
    response = client.post('/api/transfer', files={'content': ('photo.png', sample_png(), 'image/png')})
    assert response.status_code == 503
