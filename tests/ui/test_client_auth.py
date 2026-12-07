"""The deployed app signs its calls to the private API with a Google ID token (ARP_API_AUTH / ARP_API_TOKEN)."""
import pytest

from nsh_pipeline.ui import client as ui_client
from nsh_pipeline.ui.client import ApiClient, IdToken, token_from_env


class Recorder:
    def __init__(self):
        self.headers = []

    def request(self, method, url, json=None, headers=None):
        self.headers.append(headers)

        class Response:
            status_code = 200

            @staticmethod
            def json():
                return {"engine": "nl2sql"}
        return Response()


def test_every_call_carries_the_token_and_keeps_the_other_headers():
    session = Recorder()
    api = ApiClient("https://api", session=session, identity="accounts.google.com:a@example.com",
                    token=lambda: "t1")
    api.set_user("broker@example.com")
    api.health()
    sent = session.headers[0]
    assert sent["Authorization"] == "Bearer t1" and sent["X-Dev-User"] == "broker@example.com"
    assert "Authorization" not in api.headers     # the token is added per call, never stored
    ApiClient("https://api", session=session).health()
    assert "Authorization" not in session.headers[1]


def test_id_token_is_cached_then_refreshed():
    now, calls = [0.0], []

    def fetch(audience):
        calls.append(audience)
        return f"token-{len(calls)}"
    token = IdToken("arp-api", fetch=fetch, clock=lambda: now[0], max_age=100)
    assert token() == "token-1" and token() == "token-1"
    now[0] = 101
    assert token() == "token-2" and calls == ["arp-api", "arp-api"]


def test_token_from_env():
    assert token_from_env({}) is None and token_from_env({"ARP_API_AUTH": "none"}) is None
    assert token_from_env({"ARP_API_TOKEN": "fixed", "ARP_API_AUTH": "google"})() == "fixed"
    google = token_from_env({"ARP_API_AUTH": "google"})
    assert isinstance(google, IdToken) and google.audience == "arp-api"
    assert token_from_env({"ARP_API_AUTH": "google", "ARP_API_AUDIENCE": "other"}).audience == "other"
    with pytest.raises(ValueError):
        token_from_env({"ARP_API_AUTH": "basic"})


def test_without_ambient_credentials_the_gcloud_login_is_used(monkeypatch):
    import google.auth.exceptions
    import google.oauth2.id_token

    def no_credentials(request, audience):
        raise google.auth.exceptions.DefaultCredentialsError("none")
    monkeypatch.setattr(google.oauth2.id_token, "fetch_id_token", no_credentials)
    monkeypatch.setattr(ui_client, "gcloud_id_token", lambda audience=None: "from-gcloud")
    assert ui_client.google_id_token("arp-api") == "from-gcloud"
