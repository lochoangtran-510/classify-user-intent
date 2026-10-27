"""HTTP boundary for the internal assistant workspace; no direct database access."""
import hashlib
import json

import httpx


class WorkspaceError(RuntimeError):
    pass


class AssistantClient:
    def __init__(self, base_url, token=None, *, session_cookie=None, public_origin=None):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.session_cookie = session_cookie
        self.public_origin = public_origin
        self.csrf = None

    def request(self, method, path, payload=None):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        cookies = None
        if self.session_cookie:
            if not self.public_origin or not self.public_origin.startswith("https://"):
                raise WorkspaceError("Địa chỉ đăng nhập của khu vực nhân viên chưa được cấu hình.")
            cookies = {"__Host-luma_session": self.session_cookie}
            headers["Origin"] = self.public_origin
            if self.csrf:
                headers["X-CSRF-Token"] = self.csrf
        if method == "POST" and path.endswith(("/feedback", "/classification")):
            # The same proposal retains its operation key across reruns and lost responses.
            headers["Idempotency-Key"] = hashlib.sha256(json.dumps([path, payload], sort_keys=True).encode()).hexdigest()
        try:
            response = httpx.request(method, self.base_url + path, headers=headers, cookies=cookies,
                                     json=payload, timeout=20, follow_redirects=False)
        except httpx.RequestError as exc:
            raise WorkspaceError("Chưa kết nối được backend. Vui lòng kiểm tra dịch vụ và thử lại.") from exc
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            if not isinstance(detail, str):
                detail = f"Chưa hoàn tất thao tác (HTTP {response.status_code}). Hãy kiểm tra dữ liệu hoặc làm mới."
            raise WorkspaceError(detail)
        return response.json()
