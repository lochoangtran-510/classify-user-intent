"""Server-side object policy. Roles never imply unrelated operational permissions."""


def scope(actor, permission):
    # Legacy actors exist only in the isolated local demo, where both agents share a queue.
    if "scopes" not in actor:
        return actor.get("role") == "AGENT" or (actor.get("role") == "OPERATOR" and permission == "operations:read")
    return permission in actor["scopes"]


def activity_allowed(actor, row):
    return (actor.get("role") == "CUSTOMER" and row["owner_id"] == actor["id"]) or (
        actor.get("role") == "AGENT" and scope(actor, "activities:read")
        and ("*" in actor.get("owners", ["*"]) or row["owner_id"] in actor.get("owners", [])))


def ticket_allowed(actor, row):
    return (actor.get("role") == "CUSTOMER" and row["owner_id"] == actor["id"]) or (
        actor.get("role") == "AGENT" and scope(actor, "tickets:read")
        and ("*" in actor.get("departments", ["*"]) or row["department"] in actor.get("departments", [])))


def list_policy(actor, *, tickets=False):
    if actor.get("role") == "CUSTOMER":
        return "owner_id = ?", [actor["id"]]
    permission, field, values = (("tickets:read", "department", actor.get("departments", ["*"]))
                                if tickets else ("activities:read", "owner_id", actor.get("owners", ["*"])))
    if actor.get("role") != "AGENT" or not scope(actor, permission):
        return "0 = 1", []
    if "*" in values:
        return "1 = 1", []
    return f"{field} IN ({','.join('?' for _ in values) or 'NULL'})", list(values)
