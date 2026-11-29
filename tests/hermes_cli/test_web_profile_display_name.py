"""``PUT /api/profiles/{name}/display-name`` sets the presentation-only name in
``profile.yaml`` without renaming the profile directory (an embedding app keys profiles by
an opaque id; the Phoenix plugin titles chat traces with this name)."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli import profiles as profiles_mod
    from hermes_cli import web_server

    demo = profiles_mod.get_profile_dir("demo")
    demo.mkdir(parents=True, exist_ok=True)
    (demo / "profile.yaml").write_text("description: Sales helper\n", encoding="utf-8")
    with TestClient(web_server.app, raise_server_exceptions=False) as c:
        c.headers["Authorization"] = f"Bearer {web_server._SESSION_TOKEN}"
        yield c, demo


def test_sets_the_display_name_and_keeps_the_other_fields(client):
    c, demo = client
    res = c.put("/api/profiles/demo/display-name", json={"display_name": "  Trợ lý bán hàng  "})
    assert res.status_code == 200
    assert res.json() == {"ok": True, "display_name": "Trợ lý bán hàng"}
    from hermes_cli.profiles import read_profile_meta
    meta = read_profile_meta(demo)
    assert meta["display_name"] == "Trợ lý bán hàng"
    assert meta["description"] == "Sales helper"
    assert demo.is_dir()  # the directory (the profile id) is unchanged


def test_an_empty_name_clears_it(client):
    c, demo = client
    c.put("/api/profiles/demo/display-name", json={"display_name": "Old"})
    assert c.put("/api/profiles/demo/display-name", json={"display_name": ""}).status_code == 200
    from hermes_cli.profiles import read_profile_meta
    assert read_profile_meta(demo)["display_name"] == ""


def test_an_unknown_profile_is_not_found(client):
    c, _ = client
    assert c.put("/api/profiles/ghost/display-name", json={"display_name": "x"}).status_code == 404
