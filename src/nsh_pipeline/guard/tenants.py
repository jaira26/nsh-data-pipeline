"""Who is asking, for the validator: role + client scope, and the mock tenant partitions.

The validator accepts any object with ``role`` and ``client_ids`` (Het's ``api.auth.User`` and Kalpan's
``UserContext`` both qualify), so the guard never imports the API or the engine.

Roles (scoping 9.2, task assigner 4.3):
    internal  NSH staff: every client, no tenant filter
    broker    only the clients in client_ids (a book of several employers)
    client    one employer: only its own client_ids

Mock tenant partitions live in params.yaml -> guard.tenants: synthetic users over synthetic clients, used by the
tenant tests, the adversarial eval and the leak counters. They are not real accounts (example.com).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

ROLES = ("internal", "broker", "client")


class HasScope(Protocol):
    role: str
    client_ids: tuple[str, ...]


@dataclass(frozen=True)
class UserContext:
    """The minimal user the guard needs. Mirrors api.auth.User so either can be passed."""
    user_id: str
    role: str
    client_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def scope(self) -> tuple[str, ...]:
        """Clients this user may see; empty for internal users (all clients)."""
        return () if self.role == "internal" else self.client_ids


def scope_of(user) -> tuple[str, ...]:
    """Client ids a broker/client user may see, from any user-like object (sorted, de-duplicated)."""
    return tuple(sorted({str(c) for c in (getattr(user, "client_ids", None) or ())}))


def needs_tenant_filter(user, settings: dict) -> bool:
    """True for roles the guard must filter (params.yaml -> guard.tenant_roles)."""
    return getattr(user, "role", None) in settings["tenant_roles"]


def load_tenants(settings: dict) -> dict[str, UserContext]:
    """params.yaml -> guard.tenants ({user_id: {role, client_ids}}) as {user_id: UserContext}."""
    users = {}
    for user_id, entry in (settings.get("tenants") or {}).items():
        entry = entry or {}
        role = entry.get("role")
        if role not in ROLES:
            raise ValueError(f"guard.tenants: {user_id!r} has role {role!r}; expected one of {ROLES}")
        client_ids = tuple(str(c) for c in entry.get("client_ids") or ())
        if role != "internal" and not client_ids:
            raise ValueError(f"guard.tenants: {role} user {user_id!r} needs client_ids")
        users[user_id] = UserContext(user_id=user_id, role=role, client_ids=client_ids)
    return users
