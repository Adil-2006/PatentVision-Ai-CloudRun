"""Cloud Run & Supabase platform behaviour: /api prefix, CORS, Postgres URLs, Supabase storage."""
import pytest

from app.core.config import get_settings
from app.core.database import normalize_url


def test_routes_answer_with_and_without_api_prefix(client, auth):
    assert client.get("/").json()["status"] == "ok"
    assert client.get("/api/").json()["status"] == "ok"
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/health").json() == {"status": "ok"}
    pid = client.post("/api/projects", json={"name": "Prefixed"}, headers=auth).json()["id"]
    assert client.get(f"/projects/{pid}", headers=auth).json()["name"] == "Prefixed"
    assert client.get("/api/docs").status_code == 200
    assert client.get("/apiary").status_code == 404  # only a real /api segment is a prefix


def test_cors_origins_accepts_csv_and_regex(monkeypatch):
    import re
    from app.core.config import Settings

    monkeypatch.delenv("PV_CORS_ORIGIN_REGEX", raising=False)
    monkeypatch.delenv("CORS_ORIGIN_REGEX", raising=False)
    default_regex = Settings().cors_origin_regex
    assert default_regex is not None
    assert re.match(default_regex, "https://patentvision-web.onrender.com")
    assert re.match(default_regex, "https://patentvision-web.vercel.app")

    monkeypatch.setenv("PV_CORS_ORIGINS", "https://app.vercel.app/, http://localhost:3000")
    monkeypatch.setenv("PV_CORS_ORIGIN_REGEX", r"^https://.*\.vercel\.app$")
    s = Settings()
    assert s.cors_origins == ["https://app.vercel.app", "http://localhost:3000"]
    assert s.cors_origin_regex == r"^https://.*\.vercel\.app$"

    monkeypatch.setenv("PV_CORS_ORIGINS", '["https://custom.example.com/"]')
    assert Settings().cors_origins == ["https://custom.example.com"]


def test_meta_exposes_upload_limits(client):
    meta = client.get("/api/meta").json()
    assert meta["max_upload_bytes"] == get_settings().max_upload_bytes <= 4.5 * 1024 * 1024
    assert "image/png" in meta["accepted_types"]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("postgres://u:p@h/db?sslmode=require", "postgresql+psycopg://u:p@h/db?sslmode=require"),
        ("postgresql://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("sqlite:///./x.db", "sqlite:///./x.db"),
    ],
)
def test_normalize_database_url(raw, expected):
    assert normalize_url(raw) == expected


def test_database_url_falls_back_to_integration_variable(monkeypatch):
    from app.core.config import Settings

    monkeypatch.delenv("PV_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgres://supabase/db")
    assert Settings().database_url == "postgres://supabase/db"


def test_supabase_config_aliases_and_cors_regex_quotes(monkeypatch):
    from app.core.config import Settings

    monkeypatch.delenv("PV_SUPABASE_URL", raising=False)
    monkeypatch.delenv("PV_SUPABASE_SERVICE_KEY", raising=False)
    monkeypatch.setenv("PV_STORAGE_BACKEND", "auto")
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_test")
    monkeypatch.setenv("PV_CORS_ORIGIN_REGEX", r'"^https://.*\.vercel\.app$"')
    s = Settings()
    assert s.supabase_url == "https://example.supabase.co"
    assert s.supabase_service_key == "sb_secret_test"
    assert s.use_supabase is True
    assert s.cors_origin_regex == r"^https://.*\.vercel\.app$"


class FakeSupabaseBucket:
    def __init__(self):
        self.files: dict[str, tuple[bytes, str]] = {}

    def upload(self, path, data, opts=None):
        self.files[path] = (bytes(data), (opts or {}).get("content-type", "application/octet-stream"))

    def update(self, path, data, opts=None):
        self.upload(path, data, opts)

    def download(self, path):
        if path not in self.files:
            raise RuntimeError("404 not_found")
        return self.files[path][0]

    def exists(self, path):
        return path in self.files

    def remove(self, paths):
        for p in paths:
            self.files.pop(p, None)

    def list(self, folder="", opts=None):
        prefix = folder.rstrip("/") + "/" if folder else ""
        seen_folders = set()
        items = []
        for path in sorted(self.files):
            if not path.startswith(prefix):
                continue
            rest = path[len(prefix) :]
            if "/" in rest:
                sub = rest.split("/", 1)[0]
                if sub not in seen_folders:
                    seen_folders.add(sub)
                    items.append({"name": sub, "id": None, "metadata": None})
            else:
                items.append({"name": rest, "id": path, "metadata": {"size": len(self.files[path][0])}})
        return items


def test_full_flow_on_supabase_storage(client, auth, project, organizer_photo, monkeypatch):
    from app.core.storage import storage
    from tests.conftest import upload

    fake_bucket = FakeSupabaseBucket()
    monkeypatch.setattr(storage._supabase, "_bucket", lambda: fake_bucket)
    monkeypatch.setattr(get_settings(), "storage_backend", "supabase")

    assert client.get("/api/meta").json()["storage"] == "supabase"
    iid = upload(client, auth, project["id"], organizer_photo[2]).json()["id"]
    uploads = [p for p in fake_bucket.files if p.startswith(f"uploads/{project['id']}/")]
    assert len(uploads) == 1 and fake_bucket.files[uploads[0]] == (organizer_photo[2], "image/png")

    r = client.post(f"/api/ai/process/{iid}", headers=auth)
    assert r.status_code == 200 and r.json()["status"] == "Completed"
    generated = sorted(p.rsplit("/", 1)[1] for p in fake_bucket.files if p.startswith(f"generated/{project['id']}/{iid}/"))
    assert generated == ["background_removed.png", "drawing.png", "drawing.svg", "mask.png", "outline.png"]

    res = client.get(f"/api/images/{iid}", headers=auth).json()["result"]
    d = client.get("/api" + res["urls"]["drawing"], headers=auth)
    assert d.status_code == 200 and d.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert d.headers["cache-control"] == "private, no-store"

    assert client.delete(f"/api/projects/{project['id']}", headers=auth).status_code == 204
    assert fake_bucket.files == {}


def test_missing_supabase_file_is_reported_not_crashed(client, auth, project, organizer_photo, monkeypatch):
    from app.core.storage import storage
    from tests.conftest import upload

    fake_bucket = FakeSupabaseBucket()
    monkeypatch.setattr(storage._supabase, "_bucket", lambda: fake_bucket)
    monkeypatch.setattr(get_settings(), "storage_backend", "supabase")

    image = upload(client, auth, project["id"], organizer_photo[2]).json()
    fake_bucket.files.clear()
    r = client.get(image["original_url"], headers=auth)
    assert r.status_code == 404 and r.json()["error"]["code"] == "file_missing"
    client.post(f"/ai/process/{image['id']}", headers=auth)
    res = client.get(f"/images/{image['id']}", headers=auth).json()["result"]
    assert res["status"] == "Failed" and res["failed_stage"] == "load"
