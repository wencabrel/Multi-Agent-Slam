"""core.visualization.realtime_viewer: the web app is served at /, the scene folder at /data/, and nothing outside the scene folder is reachable."""

import http.client
import json
import threading
import urllib.request

import pytest

from core.visualization.realtime_viewer import WEB_DIR, make_server


@pytest.fixture()
def server(tmp_path):
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "manifest.json").write_text(json.dumps({"scene": "test"}))
    (scene / "blob.f32").write_bytes(b"\x00\x01\x02\x03")
    (tmp_path / "secret.txt").write_text("outside")
    srv = make_server(scene, port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    headers = dict(r.getheaders())
    c.close()
    return r.status, body, headers


def test_web_assets_exist():
    for f in ("index.html", "viewer.js", "style.css", "three.min.js"):
        assert (WEB_DIR / f).exists(), f


def test_index_and_script_are_served(server):
    st, body, _ = get(server, "/")
    assert st == 200 and b"ConsensusMap" in body
    st, body, _ = get(server, "/viewer.js")
    assert st == 200 and b"__viewer" in body


def test_scene_folder_is_mounted_at_data(server):
    st, body, _ = get(server, "/data/manifest.json")
    assert st == 200 and json.loads(body) == {"scene": "test"}
    st, body, _ = get(server, "/data/blob.f32")
    assert st == 200 and body == b"\x00\x01\x02\x03"


def test_no_caching_so_a_rebuilt_scene_is_never_stale(server):
    _, _, h = get(server, "/data/manifest.json")
    assert h.get("Cache-Control") == "no-store"


@pytest.mark.parametrize(
    "path",
    [
        "/data/../secret.txt",
        "/data/%2e%2e/secret.txt",
        "/data/..%2fsecret.txt",
        "/data//../../secret.txt",
    ],
)
def test_paths_cannot_escape_the_scene_folder(server, path):
    st, body, _ = get(server, path)
    assert st == 404 and b"outside" not in body


def test_missing_file_is_404(server):
    assert get(server, "/data/nothing.f32")[0] == 404


def test_missing_manifest_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_server(tmp_path, port=0)


def test_folder_of_scenes_lists_them(tmp_path):
    for n in ("b_scene", "a_scene"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "manifest.json").write_text("{}")
    srv = make_server(tmp_path, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/data/scenes.json"
        assert json.loads(urllib.request.urlopen(url).read()) == ["a_scene", "b_scene"]
    finally:
        srv.shutdown()
