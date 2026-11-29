"""Interact with the studio in Chromium. CI installs Playwright and Chromium."""
import socket
import threading

import pytest
import torch
import uvicorn
from PIL import Image

import app as studio
from deepmood.model import MoodTransferNet

playwright = pytest.importorskip("playwright.sync_api")


def test_mobile_creation_and_png_download(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    model = MoodTransferNet(width=8)
    torch.save({"architecture": "MoodTransferNet-v1", "width": 8,
                "train_images": 17, "state_dict": model.state_dict()}, checkpoint)
    monkeypatch.setattr(studio, "checkpoint_path", lambda: checkpoint)
    source = tmp_path / "source.png"
    Image.new("RGB", (80, 64), "steelblue").save(source)

    with socket.socket() as listener, playwright.sync_playwright() as driver:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(studio.app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            browser = driver.chromium.launch()
            page = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
            page.route("https://**/*", lambda route: route.abort())
            page.goto(f"http://127.0.0.1:{listener.getsockname()[1]}")
            playwright.expect(page.locator("#sidebar-model-status small")).to_have_text("Trained on 17 photos")
            page.get_by_role("link", name="Start creating").click(timeout=5000)
            assert page.url.endswith("#create-workspace")
            download_button = page.get_by_role("button", name="Download my image", include_hidden=True)
            assert download_button.is_disabled()
            page.locator("#content-input").set_input_files(source)
            page.get_by_role("button", name="Create my mood").click()
            with page.expect_download() as event:
                download_button.click()
            assert event.value.suggested_filename.endswith(".png")
            with Image.open(event.value.path()) as image:
                assert image.format == "PNG" and image.size == (80, 64)
            assert page.locator("#result-model").inner_text() == "CNN trained on 17 photos"
            browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=10)
