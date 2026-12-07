"""Three config layers. A later layer can only change what the earlier one allows.

Each layer is its own strict model (extra keys are rejected), so a scientist's
profile cannot even express a change to domains, tiers or budgets.
"""
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

TIERS = ("measured", "computed", "ml_predicted", "inferred")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoleModel(_Strict):
    provider: str                      # anthropic | openai_compatible
    model: str
    effort: str | None = None          # reasoning effort, if the model supports it
    requests_per_minute: float | None = None   # openai_compatible only: space out calls
    base_url: str | None = None        # openai_compatible only
    api_key_env: str | None = None
    # openai_compatible only: a model on the same endpoint and key that answers when this one's
    # daily quota is used up or it stays overloaded after retries.
    fallback_model: str | None = None
    # Further models, possibly on other endpoints, tried in order after the fallback model.
    fallbacks: list["RoleModel"] = []
    # A per-minute token allowance (free tiers): requests are paced to it, and a request larger
    # than it goes straight to the next model.
    tokens_per_minute: int | None = None
    max_tries: int | None = None       # attempts per request (default 5) for overload and rate limits


class Budgets(_Strict):
    max_candidates: int = 20
    seed_papers: int = 8              # literature seeding, before per-candidate search
    max_papers_per_candidate: int = 8
    max_search_results: int = 25
    landscape_reviews: int = 5            # the most relevant reviews, read in any form
    landscape_extra_reviews: int = 2      # further reviews that can be read in full
    landscape_frontier: int = 8           # recent citing papers and preprints
    landscape_chunks: int = 2             # parts read of a long review
    unexplored_max_mentions: int = 1      # at or below this, a candidate has little literature
    # Database-seeded plans: quoted materials the screen did not pass that may join the pool.
    landscape_mentions_db: int = 5
    max_chars_per_paper: int = 40_000
    # Materials outside the shortlist that papers gave a verified value, evaluated after it.
    max_found_candidates: int = 10
    gap_candidates: int = 5               # candidates whose missing cells get a gap check
    gap_papers: int = 2                   # new papers read per gap-check search
    resolve_pairs: int = 25               # name pairs judged by entity resolution layer 3; 0: off
    trace_papers: int = 3                 # cited papers read to trace second-hand values; 0: off
    relation_papers: int = 8              # papers read for typed relations (path queries only)
    relation_targeted_papers: int = 8     # more, found by searching each host per relation; 0: off
    relation_hosts: int = 4               # hosts searched that way (seed materials, then found)
    relation_citation_papers: int = 12    # more, found by following citations from relation papers; 0: off
    relation_citation_seeds: int = 4      # relation papers whose citations are followed
    relation_citation_expand: int = 3     # on-topic cited works whose citing works are fetched
    relation_start_hosts: int = 4         # hosts named by verified 'stabilizes' relations that may start a chain
    path_candidates: int = 5              # materials a chain points to that join the evaluation
    requirement_searches: int = 4         # targeted searches for a chain's missing requirement value
    requirement_papers: int = 3           # papers per such search
    requirement_citation_papers: int = 3  # more, cited by the papers that stated the chain's relation
    parallel_reads: int = 4               # papers downloaded and read at once; 1: one at a time
    chat_searches: int = 3                # follow-up paper searches per chat conversation
    chat_search_papers: int = 4           # papers read per follow-up search


class SiteConfig(_Strict):
    allowed_domains: list[str]
    contact_email: str = ""            # sent to Unpaywall only; blank = Unpaywall is skipped
    llm: dict[str, RoleModel]          # screener, planner, reader, narrator
    # Seconds between requests to one host. Subdomains inherit a named host's delay.
    # Whether landscape role labels may be presented and may add candidates. Off: they are shown
    # only as mentions to review. Turn on only after the role check proves reliable.
    landscape_use_labels: bool = False
    # While labels are off: let materials quoted in the literature join the candidates, tagged
    # only as mentioned.
    landscape_mentions_join: bool = True
    # One evidence graph shared by every run (site/graph.sqlite): runs publish verified paper
    # evidence there, and later runs import what it holds about their candidates.
    site_graph: bool = True
    # Analyses the plan asks for that no registered tool covers: model-written code run in an
    # OS sandbox with no network (analysis/sandbox.py). Off: such analyses are listed, not run.
    analysis_sandbox: bool = True
    # Site-level cache of paper readings, shared across runs. Relative paths are under the
    # project folder; TRIAGE_SITE_DIR overrides it.
    cache_dir: str | None = None
    # Search services, in order of preference for breaking ties in ranking.
    # OpenAlex semantic search alongside keyword search, for searches on the request's context
    # (reviews, recent papers, literature seeding). Searches naming a material stay keyword-only.
    semantic_search: bool = True
    literature_sources: list[str] = Field(
        default_factory=lambda: ["openalex", "europepmc", "crossref", "arxiv"])
    request_delays: dict[str, float] = Field(
        default_factory=lambda: {"default": 1.0, "arxiv.org": 15.0})
    # model -> requests allowed per day. Runs stop at the limit instead of half-failing.
    daily_request_limits: dict[str, int] = Field(default_factory=dict)
    blocklisted_elements: list[str] = Field(default_factory=list)
    toxicity_sources: list[str] = Field(default_factory=list)
    allowed_score_tiers: list[str] = Field(default_factory=lambda: list(TIERS[:3]))
    budgets: Budgets = Field(default_factory=Budgets)


class DeploymentConfig(_Strict):
    registry_files: list[str] = Field(default_factory=lambda: ["registry/catalog.yaml"])
    glossary: dict[str, str] = Field(default_factory=dict)
    default_top_n: int = 15
    default_missing_policy: str = "auto"
    # ranking | pareto | auto: the Pareto-optimal set instead of a ranking when coverage among
    # ranked candidates differs by more than pareto_coverage_spread.
    default_output: str = "auto"
    pareto_coverage_spread: float = 0.5


class Profile(_Strict):
    weights: dict[str, float] = Field(default_factory=dict)
    top_n: int | None = None
    missing_policy: str | None = None  # auto | zero | neutral | renormalize
    score_tiers: list[str] | None = None
    output: str | None = None          # ranking | pareto | auto


class Config(BaseModel):
    site: SiteConfig
    deployment: DeploymentConfig
    profile: Profile
    config_dir: Path
    top_n: int
    missing_policy: str
    score_tiers: list[str]
    output: str = "auto"
    pareto_spread: float = 0.5


class ConfigError(ValueError):
    pass


def _read(path: Path) -> dict:
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def resolve(site: SiteConfig, dep: DeploymentConfig, prof: Profile, config_dir: Path) -> Config:
    bad = set(site.allowed_score_tiers) - set(TIERS)
    if bad:
        raise ConfigError(f"unknown tiers: {sorted(bad)}")
    tiers = prof.score_tiers if prof.score_tiers is not None else [
        t for t in site.allowed_score_tiers if t != "inferred"]
    extra = set(tiers) - set(site.allowed_score_tiers)
    if extra:
        raise ConfigError(f"profile enables tiers the site does not allow: {sorted(extra)}")
    top_n = prof.top_n or dep.default_top_n
    if not 1 <= top_n <= site.budgets.max_candidates:
        raise ConfigError(f"top_n {top_n} is outside 1..{site.budgets.max_candidates}")
    policy = prof.missing_policy or dep.default_missing_policy
    if policy not in ("auto", "zero", "neutral", "renormalize"):
        raise ConfigError(f"unknown missing_policy {policy!r}")
    output = prof.output or dep.default_output
    if output not in ("auto", "ranking", "pareto"):
        raise ConfigError(f"unknown output {output!r}")
    return Config(site=site, deployment=dep, profile=prof, config_dir=config_dir,
                  top_n=top_n, missing_policy=policy, score_tiers=tiers, output=output,
                  pareto_spread=dep.pareto_coverage_spread)


def load(config_dir: str | Path, profile: str | Path | None = None) -> Config:
    d = Path(config_dir)
    return resolve(
        SiteConfig(**_read(d / "site.yaml")),
        DeploymentConfig(**_read(d / "deployment.yaml")),
        Profile(**_read(Path(profile) if profile else d / "profile.yaml")),
        d,
    )
