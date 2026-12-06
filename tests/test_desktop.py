"""Native widget/callback tests with API boundaries stubbed, not model claims."""
import io
import sys
import time
from types import SimpleNamespace

import pytest
from PIL import Image

if sys.platform != "win32":
    pytest.skip("Windows desktop tests", allow_module_level=True)

from desktop import app


@pytest.fixture
def studio():
    window = app.Studio()
    window.withdraw()
    yield window
    window.destroy()


def pump(window, predicate):
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        window.update()
        time.sleep(.02)
    assert predicate()


def test_initial_state_disables_generation_and_save(studio):
    assert studio.generate.cget("state") == "disabled"
    assert studio.save.cget("state") == "disabled"


def test_complete_native_submit_poll_preview_save(studio, monkeypatch, tmp_path):
    png = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(png, format="PNG")
    calls = []

    def call(path, data=None, **kwargs):
        calls.append((path, data))
        if path.endswith("/status"):
            return {"status": "completed", "stage": "completed", "progress": 100}
        if path.endswith("/result"):
            return png.getvalue()
        return {}

    studio.api = SimpleNamespace(upload=lambda data: {"job_id": "test-job"}, call=call)
    studio.ready = studio.connected = True
    studio.source = Image.new("RGB", (64, 64), "white")
    studio.seed.insert(0, "42")
    studio.submit()
    assert studio.generate.cget("state") == "disabled"
    pump(studio, lambda: not studio.busy)
    assert studio.result.getpixel((20, 20)) == (255, 0, 0)
    assert studio.save.cget("state") == "normal"
    assert calls[0][1]["seed"] == 42
    assert calls[0][1]["quality"] == "detail"
    assert calls[0][1]["sampler"] == "dpmpp_2m"
    assert calls[0][1]["placement"]["x"] == .3
    destination = tmp_path / "saved.png"
    monkeypatch.setattr(app.filedialog, "asksaveasfilename", lambda **kwargs: str(destination))
    studio.save_image()
    assert destination.read_bytes() == png.getvalue()
    studio.toggle()
    assert studio.show_original


def test_cancel_only_current_job(studio, monkeypatch):
    calls = []
    studio.api = SimpleNamespace(call=lambda path, **kwargs: calls.append((path, kwargs)))
    studio.busy, studio.job = True, "test-job"
    monkeypatch.setattr(app.messagebox, "askyesno", lambda *args: True)
    studio.cancel()
    pump(studio, lambda: not studio.busy)
    assert calls == [("/jobs/test-job", {"method": "DELETE"})]
    assert studio.job is None


def test_start_never_downloads_and_checks_isolation(studio, monkeypatch, tmp_path):
    (tmp_path / ".env").touch()
    (tmp_path / "docker-compose.offline.yml").touch()
    studio.project = tmp_path
    commands = []

    def command(args, *extra, **kwargs):
        commands.append(args)
        if args[1] == "inspect":
            return '[{"NetworkSettings":{"Networks":{"deepscene_offline":{}}}}]'
        if args[1] == "network":
            return '[{"Internal":true}]'
        return "ok"

    monkeypatch.setattr(app, "docker_path", lambda: "docker")
    monkeypatch.setattr(app, "run_command", command)
    studio.api = SimpleNamespace(call=lambda *args: {"status": "healthy"})
    studio.start_backend()
    pump(studio, lambda: not studio.starting)
    assert studio.ready
    startup = next(c for c in commands if c[1] == "compose")
    assert "--no-build" in startup
    assert startup[startup.index("--pull")+1] == "never"
    assert "docker-compose.offline.yml" in startup


def test_http_transport_targets_only_loopback():
    api = app.API()
    requests = []

    class Response:
        headers = {"Content-Type": "application/json"}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{}'

    api.opener = SimpleNamespace(open=lambda req, **kwargs: (requests.append(req) or Response()))
    api.call("/health")
    assert requests[0].full_url == "http://127.0.0.1:8000/health"


def test_expired_session_stops_polling_and_allows_signin(studio):
    def expired(*args):
        raise app.APIError("Expired token", 401)
    studio.api = SimpleNamespace(call=expired)
    studio.ready = studio.connected = studio.busy = True
    studio.job = "existing-job"
    studio.poll()
    pump(studio, lambda: not studio.busy)
    assert not studio.connected and studio.resume_pending
    assert studio.job == "existing-job"
    assert studio.signin.cget("state") == "normal"
