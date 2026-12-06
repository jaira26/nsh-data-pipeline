"""Who is asking: the user's identity, role and client scope.

On Cloud Run behind Identity-Aware Proxy (Hiral), IAP signs the user in and adds the header
`X-Goog-Authenticated-User-Email: accounts.google.com:<email>`. The API trusts that header only when
`api.trust_iap_header` is true, i.e. when the service is reachable through IAP alone. Locally the
header is ignored and every request runs as `api.dev_user`, or as another user from `api.users` named in
the `X-Dev-User` header (the app's role switch, for demos and the usability test). X-Dev-User is ignored
whenever `trust_iap_header` is true, so it can never override a signed-in identity.

The role comes from the server-side user list (params.yaml -> api.users), never from the request:
    internal  NSH staff: every client
    broker    a broker: only the clients in client_ids
    client    an employer: only its own client_ids
Tenant filtering itself is enforced after the LLM by the SQL validator (Raj); the API passes the scope on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ROLES = ("internal", "broker", "client")
IAP_EMAIL_HEADER = "x-goog-authenticated-user-email"
IAP_PREFIX = "accounts.google.com:"
DEV_USER_HEADER = "x-dev-user"


class AuthError(Exception):
    """The caller is not signed in or not a known user (HTTP 401 / 403)."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class User:
    user_id: str                       # the signed-in email
    role: str
    client_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def scope(self) -> tuple[str, ...]:
        """Clients this user may see; empty for internal users (all clients)."""
        return () if self.role == "internal" else self.client_ids


def load_users(raw: dict | None) -> dict[str, User]:
    """params.yaml -> api.users ({email: {role, client_ids}}) as {lowercased email: User}."""
    users = {}
    for email, entry in (raw or {}).items():
        role = (entry or {}).get("role")
        if role not in ROLES:
            raise ValueError(f"User {email!r} has role {role!r}; expected one of {ROLES}")
        client_ids = tuple(str(c) for c in (entry or {}).get("client_ids") or ())
        if role != "internal" and not client_ids:
            raise ValueError(f"User {email!r} is a {role} user without client_ids: every {role} needs a scope")
        users[email.lower()] = User(user_id=email.lower(), role=role, client_ids=client_ids)
    return users


def email_from_iap(header_value: str | None) -> str | None:
    """`accounts.google.com:alice@example.com` -> `alice@example.com`."""
    if not header_value:
        return None
    value = header_value.strip()
    return (value[len(IAP_PREFIX):] if value.startswith(IAP_PREFIX) else value).lower() or None


def resolve_user(headers, users: dict[str, User], *, trust_iap_header: bool, dev_user: str | None) -> User:
    """The User for this request: from the IAP header on Cloud Run; locally X-Dev-User, else the dev user."""
    if trust_iap_header:
        email = email_from_iap(headers.get(IAP_EMAIL_HEADER))
    else:
        email = (headers.get(DEV_USER_HEADER) or dev_user or "").strip().lower()
    if not email:
        raise AuthError(401, "Not signed in")
    user = users.get(email)
    if user is None:
        raise AuthError(403, "This account has no role in the reporting platform")
    return user
