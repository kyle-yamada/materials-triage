"""The only way research code reaches the network.

GET only, https only, every redirect hop checked against the site allowlist.
Requests to one host are spaced out, a host's request to wait is honoured, and document
downloads obey the host's robots.txt. Every response is cached by hash; replay mode serves
the cache and nothing else.
"""
import hashlib
import json
import threading
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

SECRET_PARAMS = {"api_key", "email", "mailto"}
MAX_BYTES = 25_000_000
TRANSIENT_TRIES = 2                      # extra attempts after a timeout or dropped connection
USER_AGENT = "materials-triage/0.1"      # identifies the tool, never a person
ROBOTS_AGENT = "materials-triage"
MAX_WAIT = 90.0                          # a host asking for longer is left alone for the run

# Shared by every client in the process, so two runs cannot together exceed a host's pace.
_next_allowed: dict[str, float] = {}          # our own spacing: always waited out
_paused_until: dict[str, float] = {}          # a pause the host asked for
_pace_lock = threading.Lock()


class NetworkError(RuntimeError):
    pass


class DomainBlocked(NetworkError):
    pass


class ReplayMiss(NetworkError):
    pass


class RobotsDisallowed(NetworkError):
    pass


def retry_after(value: str, now: float | None = None) -> float | None:
    """Seconds from a Retry-After header: either a number or an HTTP date."""
    value = (value or "").strip()
    if value.isdigit():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - (now or time.time()))
    except (TypeError, ValueError):
        return None


class Response:
    def __init__(self, status: int, body: bytes, content_type: str, url: str):
        self.status, self.body, self.content_type, self.url = status, body, content_type, url

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)


def redact(url: str) -> str:
    p = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k not in SECRET_PARAMS]
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(query), ""))


class NetClient:
    def __init__(self, allowed_domains: list[str], cache_dir: Path, log_path: Path,
                 replay: bool = False, transport: httpx.BaseTransport | None = None,
                 delays: dict[str, float] | None = None, sleep=time.sleep, clock=time.monotonic):
        self.allowed = [d.lower() for d in allowed_domains]
        self.cache_dir, self.log_path, self.replay = Path(cache_dir), Path(log_path), replay
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._http = httpx.Client(timeout=60, follow_redirects=False, transport=transport,
                                  headers={"User-Agent": USER_AGENT})
        self.delays, self.sleep, self.clock = delays or {}, sleep, clock
        self._robots: dict[str, RobotFileParser] = {}
        self.should_stop = None        # set by a run: checked before each request
        self.abbreviations: dict[str, str] = {}   # set by a run: spelled out in search queries

    def check(self, url: str) -> None:
        p = urlsplit(url)
        host = (p.hostname or "").lower()
        ok = p.scheme == "https" and p.username is None and any(
            host == d or host.endswith("." + d) for d in self.allowed)
        if not ok:
            self._log(url, "blocked")
            raise DomainBlocked(f"not on the allowlist: {p.scheme}://{host}")

    def _log(self, url: str, outcome: str) -> None:
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": time.time(), "url": redact(url), "outcome": outcome}) + "\n")

    # ---- politeness -------------------------------------------------------------
    def delay_for(self, host: str) -> float:
        named = [v for d, v in self.delays.items()
                 if d != "default" and (host == d or host.endswith("." + d))]
        base = max(named) if named else self.delays.get("default", 0.0)
        rules = self._robots.get(host)
        crawl = rules.crawl_delay(ROBOTS_AGENT) if rules else None
        return max(base, float(crawl or 0))

    def _wait_turn(self, host: str, url: str) -> None:
        with _pace_lock:
            now = self.clock()
            pause = _paused_until.get(host, now) - now
            if pause > MAX_WAIT:
                self._log(url, "skipped host-asked-to-wait")
                raise NetworkError(f"{host} asked for a pause of {pause:.0f}s; not requested")
            start = max(now, _next_allowed.get(host, now), now + pause)
            _next_allowed[host] = start + self.delay_for(host)
        if start > now:
            self.sleep(start - now)

    def _back_off(self, host: str, seconds: float) -> None:
        with _pace_lock:
            _paused_until[host] = max(_paused_until.get(host, 0.0), self.clock() + seconds)

    def _check_robots(self, url: str) -> None:
        p = urlsplit(url)
        host = p.netloc
        if host not in self._robots:
            rules = RobotFileParser()
            try:
                r = self.get(f"https://{host}/robots.txt")
                status, text = r.status, r.text
            except NetworkError:
                status, text = 599, ""
            if status == 200:
                rules.parse(text.splitlines())
            elif status in (401, 403) or status >= 500:      # cannot know the rules: stay out
                rules.parse(["User-agent: *", "Disallow: /"])
            else:                                            # no robots.txt
                rules.parse([])
            rules.modified()
            self._robots[host] = rules
            crawl = rules.crawl_delay(ROBOTS_AGENT)
            if crawl:
                self._back_off(p.hostname or host, float(crawl))
        if not self._robots[host].can_fetch(ROBOTS_AGENT, url):
            self._log(url, "robots-disallowed")
            raise RobotsDisallowed(f"robots.txt does not allow this download from {host}")

    # ---- requests -----------------------------------------------------------
    def get(self, url: str, params: dict | None = None, headers: dict | None = None,
            robots: bool = False) -> Response:
        """robots=True for document downloads (not documented APIs): obey robots.txt."""
        if params:
            query = urlencode([(k, v) for k, v in sorted(params.items()) if v is not None])
            url = f"{url}{'&' if '?' in url else '?'}{query}"
        self.check(url)
        key = hashlib.sha256(redact(url).encode()).hexdigest()
        meta_path, body_path = self.cache_dir / f"{key}.json", self.cache_dir / f"{key}.body"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self._log(url, "cache")
            return Response(meta["status"], body_path.read_bytes(), meta["content_type"], meta["url"])
        if self.replay:
            raise ReplayMiss(f"not in cache: {redact(url)}")
        if self.should_stop and self.should_stop():
            from ..llm.base import RunStopped
            raise RunStopped()
        res = self._fetch(url, headers or {}, robots)
        # Transient failures are not cached, so a later live run can retry them.
        if res.status < 500 and res.status != 429:
            body_path.write_bytes(res.body)
            meta_path.write_text(json.dumps(
                {"status": res.status, "content_type": res.content_type, "url": redact(res.url)}))
        return res

    def _fetch(self, url: str, headers: dict, robots: bool) -> Response:
        origin = urlsplit(url).netloc
        retried = False
        dropped = 0                               # timeouts and dropped connections
        for _ in range(8 + TRANSIENT_TRIES):
            self.check(url)
            if robots:
                self._check_robots(url)           # checked again on every redirect hop
            host = urlsplit(url).hostname or ""
            self._wait_turn(host, url)
            # Credentials never follow a redirect to another host.
            sent = headers if urlsplit(url).netloc == origin else {}
            try:
                with self._http.stream("GET", url, headers=sent) as r:
                    if r.is_redirect:
                        self._log(url, f"redirect {r.status_code}")
                        url = urljoin(url, r.headers["location"])
                        continue
                    chunks, size = [], 0
                    for chunk in r.iter_bytes():
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise NetworkError("response too large")
                        chunks.append(chunk)
                    self._log(url, str(r.status_code))
                    if r.status_code in (429, 503):
                        wait = retry_after(r.headers.get("retry-after", ""))
                        self._back_off(host, wait if wait is not None else 30.0)
                        if not retried and (wait if wait is not None else 30.0) <= MAX_WAIT:
                            retried = True
                            continue
                    return Response(r.status_code, b"".join(chunks),
                                    r.headers.get("content-type", ""), url)
            except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ConnectError) as e:
                self._log(url, f"error {type(e).__name__}")
                dropped += 1
                if dropped > TRANSIENT_TRIES:
                    raise NetworkError(f"{type(e).__name__} for {redact(url)} "
                                       f"(after {TRANSIENT_TRIES} retries)") from e
                self._back_off(host, 10.0 * dropped)  # momentary on busy APIs: wait, then retry
            except httpx.HTTPError as e:
                self._log(url, f"error {type(e).__name__}")
                raise NetworkError(f"{type(e).__name__} for {redact(url)}") from e
        raise NetworkError("too many redirects")
