from __future__ import annotations

import queue
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


def normalize_ip(ip: str | None) -> str:
    s = (ip or "").strip()
    if s.startswith("::ffff:"):
        s = s[7:]
    return s


def get_server_local_ips() -> set[str]:
    ips: set[str] = {"127.0.0.1", "::1", "localhost", "testclient"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None):
            addr = info[4][0]
            if addr:
                ips.add(normalize_ip(str(addr)))
    except Exception:
        pass
    for probe in ("8.8.8.8", "192.168.1.1"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 80))
                ips.add(normalize_ip(s.getsockname()[0]))
        except Exception:
            pass
    return ips


def is_local_client(client_ip: str | None) -> bool:
    norm = normalize_ip(client_ip)
    if not norm:
        return True
    return norm in get_server_local_ips()


@dataclass
class AgentInfo:
    agent_id: str
    hostname: str
    client_ip: str
    os_name: str
    connected_at: float
    last_seen: float
    agent_version: str = ""
    cmd_queue: queue.Queue[dict[str, Any]] = field(default_factory=queue.Queue)


@dataclass
class PendingCommand:
    cmd_id: str
    event: threading.Event = field(default_factory=threading.Event)
    ok: bool = False
    result: Any = None
    error: str = ""


class ResolveAgentHub:
    """Thread-safe hub for outbound-connected LAN DaVinci Resolve workstation agents."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._agents: dict[str, AgentInfo] = {}
        self._pending: dict[str, PendingCommand] = {}

    def _prune_locked(self, stale_after: float = 45.0) -> None:
        now = time.time()
        stale_ids = [aid for aid, ag in self._agents.items() if now - ag.last_seen > stale_after]
        for aid in stale_ids:
            self._agents.pop(aid, None)

    def touch_agent(
        self,
        agent_id: str,
        hostname: str,
        client_ip: str | None,
        os_name: str,
        agent_version: str = "",
    ) -> AgentInfo:
        norm_ip = normalize_ip(client_ip)
        now = time.time()
        with self._lock:
            ag = self._agents.get(agent_id)
            if ag is None:
                ag = AgentInfo(
                    agent_id=agent_id,
                    hostname=hostname or agent_id,
                    client_ip=norm_ip,
                    os_name=os_name or "unknown",
                    connected_at=now,
                    last_seen=now,
                    agent_version=agent_version or "",
                )
                self._agents[agent_id] = ag
            else:
                ag.hostname = hostname or ag.hostname
                ag.client_ip = norm_ip or ag.client_ip
                ag.os_name = os_name or ag.os_name
                ag.last_seen = now
                if agent_version:
                    ag.agent_version = agent_version
            return ag

    def register_or_poll(
        self,
        agent_id: str,
        hostname: str,
        client_ip: str | None,
        os_name: str,
        agent_version: str = "",
        timeout: float = 20.0,
    ) -> dict[str, Any] | None:
        ag = self.touch_agent(agent_id, hostname, client_ip, os_name, agent_version)
        try:
            cmd = ag.cmd_queue.get(timeout=max(0.05, min(float(timeout), 25.0)))
            ag.last_seen = time.time()
            return cmd
        except queue.Empty:
            ag.last_seen = time.time()
            return None

    def submit_result(self, cmd_id: str, ok: bool, result: Any = None, error: str = "") -> bool:
        with self._lock:
            pending = self._pending.get(cmd_id)
            if pending is None:
                return False
            pending.ok = bool(ok)
            pending.result = result
            pending.error = str(error or "")
            pending.event.set()
            return True

    def list_agents(self, stale_after: float = 45.0) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_locked(stale_after=stale_after)
            items = [
                {
                    "agent_id": ag.agent_id,
                    "hostname": ag.hostname,
                    "client_ip": ag.client_ip,
                    "os_name": ag.os_name,
                    "agent_version": ag.agent_version,
                    "last_seen": ag.last_seen,
                }
                for ag in self._agents.values()
            ]
        items.sort(key=lambda x: x["last_seen"], reverse=True)
        return items

    def find_agent_for_ip(self, client_ip: str | None, stale_after: float = 45.0) -> AgentInfo | None:
        norm = normalize_ip(client_ip)
        if not norm:
            return None
        with self._lock:
            self._prune_locked(stale_after=stale_after)
            matches = [ag for ag in self._agents.values() if ag.client_ip == norm]
            if not matches:
                return None
            matches.sort(key=lambda a: a.last_seen, reverse=True)
            return matches[0]

    def get_agent(self, agent_id: str, stale_after: float = 45.0) -> AgentInfo | None:
        with self._lock:
            self._prune_locked(stale_after=stale_after)
            return self._agents.get(agent_id)

    def resolve_target(
        self,
        client_ip: str | None,
        requested_agent_id: str | None = None,
    ) -> tuple[str, AgentInfo | None]:
        req = (requested_agent_id or "").strip()
        if req == "server":
            return ("local", None)
        if req and req != "auto":
            ag = self.get_agent(req)
            if ag is None:
                raise RuntimeError(f"指定的达芬奇代理 ({req}) 已离线，请检查该电脑上的桥接脚本是否仍在运行。")
            return ("agent", ag)
        if is_local_client(client_ip):
            return ("local", None)
        ag = self.find_agent_for_ip(client_ip)
        if ag is not None:
            return ("agent", ag)
        return ("missing_agent", None)

    def dispatch(self, agent_id: str, payload: dict[str, Any], timeout: float = 30.0) -> Any:
        cmd_id = uuid.uuid4().hex[:12]
        pending = PendingCommand(cmd_id=cmd_id)
        with self._lock:
            ag = self._agents.get(agent_id)
            if ag is None:
                raise RuntimeError(f"达芬奇代理 ({agent_id}) 未连接")
            self._pending[cmd_id] = pending
            ag.cmd_queue.put({"cmd_id": cmd_id, **payload})

        try:
            finished = pending.event.wait(timeout=timeout)
            if not finished:
                raise RuntimeError(f"等待当前电脑达芬奇响应超时（>{int(timeout)}s），请确认达芬奇未弹窗阻塞。")
            if not pending.ok:
                raise RuntimeError(pending.error or "当前电脑达芬奇执行失败")
            return pending.result
        finally:
            with self._lock:
                self._pending.pop(cmd_id, None)
