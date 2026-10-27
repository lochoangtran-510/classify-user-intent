"""Keyset pages; legacy unparameterized endpoints retain their list response."""
import base64
import json

from intent_mlops.support.store import SupportError, fingerprint


def page(c, table, where, params, view, *, limit=50, cursor=None, query="", binding=None):
    if query:
        where += " AND (id LIKE ? ESCAPE '\\' OR request_id IN (SELECT id FROM support_requests WHERE text LIKE ? ESCAPE '\\'))"
        pattern = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        params = [*params, pattern, pattern]
    identity = fingerprint([table, where, params, binding])
    position = None
    if cursor:
        try:
            data = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
            if data["binding"] != identity:
                raise ValueError("cursor scope")
            cutoff, position = data["cutoff"], data["position"]
            if any(not isinstance(pair, list) or len(pair) != 2 or
                   any(not isinstance(v, str) or len(v) > 100 for v in pair)
                   for pair in (cutoff, position)):
                raise ValueError("cursor shape")
        except (ValueError, KeyError, TypeError) as exc:
            raise SupportError(422, "Vị trí trang không hợp lệ", "INVALID_CURSOR") from exc
    else:
        top = c.execute(f"SELECT created_at, id FROM {table} WHERE {where} ORDER BY created_at DESC, id DESC LIMIT 1", params).fetchone()
        cutoff = list(top) if top else ["", ""]
    where += " AND (created_at, id) <= (?, ?)"
    params = [*params, *cutoff]
    total = c.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]
    if position:
        where += " AND (created_at, id) < (?, ?)"
        params = [*params, *position]
    rows = c.execute(f"SELECT id, created_at FROM {table} WHERE {where} ORDER BY created_at DESC, id DESC LIMIT ?", [*params, limit + 1]).fetchall()
    next_cursor = None
    if len(rows) > limit:
        last = rows[limit - 1]
        next_cursor = base64.urlsafe_b64encode(json.dumps({"binding": identity, "cutoff": cutoff,
            "position": [last["created_at"], last["id"]]}).encode()).decode().rstrip("=")
    return {"items": [view(row["id"]) for row in rows[:limit]], "total": total, "next_cursor": next_cursor}
