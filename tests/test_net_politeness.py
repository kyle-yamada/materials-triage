import httpx
import pytest

from triage.net import client as net_client
from triage.net.client import NetClient, NetworkError, RobotsDisallowed, retry_after


class Clock:
    def __init__(self):
        self.t, self.waits = 1000.0, []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.waits.append(round(seconds, 3))
        self.t += seconds


@pytest.fixture(autouse=True)
def fresh_pace():
    net_client._next_allowed.clear()
    net_client._paused_until.clear()


def make(tmp_path, handler, delays=None, clock=None):
    clock = clock or Clock()
    return NetClient(["arxiv.org", "repo.example"], tmp_path / "raw", tmp_path / "n.jsonl",
                     transport=httpx.MockTransport(handler), delays=delays,
                     sleep=clock.sleep, clock=clock), clock


def test_requests_to_one_host_are_spaced_and_cache_hits_are_not(tmp_path):
    c, clock = make(tmp_path, lambda r: httpx.Response(200, text="x"),
                    {"default": 1.0, "arxiv.org": 15.0})
    c.get("https://arxiv.org/a")
    c.get("https://arxiv.org/b")
    c.get("https://arxiv.org/a")                  # cached
    c.get("https://repo.example/a")               # another host does not wait for arXiv
    assert clock.waits == [15.0]


def test_pace_is_shared_between_clients(tmp_path):
    clock = Clock()
    ok = lambda r: httpx.Response(200, text="x")
    a, _ = make(tmp_path / "a", ok, {"default": 5.0}, clock)
    b, _ = make(tmp_path / "b", ok, {"default": 5.0}, clock)
    a.get("https://repo.example/1")
    b.get("https://repo.example/2")
    assert clock.waits == [5.0]


def test_retry_after_is_honoured_once(tmp_path):
    answers = iter([httpx.Response(429, headers={"retry-after": "20"}), httpx.Response(200, text="ok")])
    c, clock = make(tmp_path, lambda r: next(answers))
    assert c.get("https://repo.example/x").text == "ok"
    assert clock.waits == [20.0]


def test_a_long_requested_pause_stops_further_requests_to_that_host(tmp_path):
    seen = []

    def handler(r):
        seen.append(str(r.url))
        return httpx.Response(429, headers={"retry-after": "3600"})

    c, _ = make(tmp_path, handler)
    assert c.get("https://repo.example/x").status == 429
    with pytest.raises(NetworkError):
        c.get("https://repo.example/y")
    assert len(seen) == 1


def robots_handler(robots, seen):
    def handler(r):
        seen.append(r.url.path)
        if r.url.path == "/robots.txt":
            return robots
        if r.url.path == "/go":
            return httpx.Response(302, headers={"location": "https://repo.example/private/p.pdf"})
        return httpx.Response(200, text="doc")
    return handler


def test_document_downloads_obey_robots_including_after_a_redirect(tmp_path):
    seen = []
    c, clock = make(tmp_path, robots_handler(httpx.Response(
        200, text="User-agent: *\nDisallow: /private/\nCrawl-delay: 7\n"), seen))
    with pytest.raises(RobotsDisallowed):
        c.get("https://repo.example/go", robots=True)
    assert "/private/p.pdf" not in seen
    assert c.get("https://repo.example/public.pdf", robots=True).text == "doc"
    assert 7.0 in clock.waits


@pytest.mark.parametrize("status,allowed", [(404, True), (403, False), (500, False)])
def test_missing_versus_unreadable_robots(tmp_path, status, allowed):
    c, _ = make(tmp_path, robots_handler(httpx.Response(status), []))
    if allowed:
        assert c.get("https://repo.example/a.pdf", robots=True).status == 200
    else:
        with pytest.raises(RobotsDisallowed):
            c.get("https://repo.example/a.pdf", robots=True)


def test_user_agent_names_only_the_tool(tmp_path):
    agents = []

    def handler(r):
        agents.append(r.headers["user-agent"])
        return httpx.Response(200)

    make(tmp_path, handler)[0].get("https://repo.example/a")
    assert agents == ["materials-triage/0.1"]


def test_retry_after_formats():
    assert retry_after("12") == 12
    assert retry_after("Thu, 01 Jan 1970 00:00:30 GMT", now=10) == 20
    assert retry_after("soon") is None


def test_our_own_queue_is_waited_out_however_long(tmp_path):
    class Frozen(Clock):
        def sleep(self, seconds):
            self.waits.append(seconds)      # the clock does not move: requests pile up

    c, clock = make(tmp_path, lambda r: httpx.Response(200), {"default": 60.0}, Frozen())
    for n in range(4):
        assert c.get(f"https://repo.example/{n}").status == 200
    assert clock.waits == [60.0, 120.0, 180.0]


def test_a_timeout_is_retried_after_a_pause(tmp_path):
    calls = []

    def handler(r):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=r)
        return httpx.Response(200, text="ok")

    c, clock = make(tmp_path, handler)
    assert c.get("https://arxiv.org/a").status == 200 and len(calls) == 2
    assert max(clock.waits) >= 10


def test_repeated_timeouts_give_up(tmp_path):
    def handler(r):
        raise httpx.ReadTimeout("slow", request=r)

    c, _ = make(tmp_path, handler)
    with pytest.raises(NetworkError, match="after 2 retries"):
        c.get("https://arxiv.org/a")
