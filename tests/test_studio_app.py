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
    assert 'Choose your atmosphere' in home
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
    assert 'Browse 6 moods' in home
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
    assert 'Make it yours' in page
    assert 'Browse 6 moods' in page
    assert client.get('/assets/cleanup.css').status_code == 200


def test_status_check_runs_before_editor_initialisation():
    home = client.get('/').text
    assert '/assets/app.js?v=craft-20261202' in home
    assert 'id="about-dataset-count">—</strong>' in home
    script = client.get('/assets/app.js?v=craft-20261202')
    assert script.status_code == 200
    source = script.text
    assert "fetch('/api/status', {cache:'no-store'})" in source
    assert source.index('    fetchStatus();\n    start();') > source.index("document.addEventListener('DOMContentLoaded'")
    assert "Cannot reach the model service." in source


def test_three_step_process_and_model_card_consistency():
    home = client.get('/').text
    assert 'class="how-visual-steps"' in home
    assert home.count('class="how-visual-step"') == 4
    for label in ('Upload', 'Choose a reference', 'Set the intensity', 'Compare and download'):
        assert f'<h3>{label}</h3>' in home
    assert '<span class="stat-top">MODEL DETAILS</span>' in home
    assert 'TRAINING PHOTOGRAPHS' in home
    assert 'PHOTOS IN THE FULL EXPERIMENT' not in home
    assert 'href="#ic-upload"/></svg> Upload your own' in home
    assert client.get('/assets/craft-polish.css?v=1').status_code == 200
    status = client.get('/api/status').json()
    assert status['training_images'] == 400
    assert status['label'] == 'Trained on 400 photos'


def test_scrollspy_and_craft_details():
    home = client.get('/').text
    assert 'aria-current="location" data-nav' in home
    assert 'app.js?v=craft-20261202' in home
    js = client.get('/assets/app.js?v=craft-20261202').text
    assert 'new IntersectionObserver(updateActiveSection' in js
    for anchor in ("'#studio'", "'#moods'", "'#how-it-works'", "'#model-info'"):
        assert anchor in js
    assert "link.removeAttribute('aria-current')" in js
    assert "CNN trained on 400 photos" in js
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
    assert 'Illustration · not a CNN output' in guide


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
    assert 'Illustration · not a CNN output' in comparison


def test_comparison_sunset_tone_preserves_image_detail():
    css = client.get('/assets/how-it-works.css?v=3').text
    assert 'contrast(1.12) brightness(.94)' in css
    assert 'saturate(1.35)' in css
    assert '.how-compare-treated::after' in css
    assert 'mix-blend-mode: soft-light' in css
    assert 'brightness(1.15)' not in css


def test_hero_copy_balanced_with_collage():
    home = client.get('/').text
    styles = client.get('/assets/cleanup.css?v=4').text
    assert 'hero hero--original' in home
    assert all(name in home for name in ('hero-img-main', 'hero-img-back', 'hero-img-front'))
    assert 'justify-content:center' in styles
    assert 'grid-template-columns:minmax(0,54%) minmax(0,46%)' in styles
    assert 'min-height:300px' in styles
    assert 'min-height:295px' in styles


def test_hero_vertical_padding_is_symmetric_at_each_breakpoint():
    page = client.get('/').text
    assert 'cleanup.css?v=4' in page
    styles = client.get('/assets/cleanup.css?v=4').text
    for balanced in (
        'padding:24px 26px 24px 34px',  # default desktop
        'padding:26px 32px 26px 36px',  # large desktop
        'padding:24px 16px 24px 28px',  # narrower desktop
        'padding:26px 30px 26px 26px',       # tablet
        'padding:24px 26px 24px 22px',       # mobile
        'padding:22px 22px 22px',       # small mobile
    ):
        assert balanced in styles
    assert 'padding:51px 26px 15px 48px' not in styles
    assert 'padding:54px 32px 18px 54px' not in styles
    assert '.hero.hero--original .hero-art{height:150px}' in styles


def test_hero_left_inset_reduced_without_changing_vertical_rhythm():
    styles = client.get('/assets/cleanup.css?v=4').text
    page = client.get('/').text
    assert 'cleanup.css?v=4' in page
    assert 'padding:24px 26px 24px 34px' in styles
    assert 'padding:26px 32px 26px 36px' in styles
    assert 'padding:24px 16px 24px 28px' in styles
    assert 'padding:26px 30px 26px 26px' in styles
    assert 'padding:24px 26px 24px 22px' in styles
    assert 'min-height:300px' in styles
    assert 'hero-img-main' in page and 'hero-img-front' in page
