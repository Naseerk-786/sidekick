"""Tests for Stage 1 CPU SemanticIntentRouter, learned phrases, and the Part 2 BaseModelRouter drop-in seam."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from agents.app_actions import AppActionRegistry
from agents.app_discovery import AppCatalog, AppEntry
from agents.coordinator import RuleCoordinator
from agents.git_tools import GitToolsAgent
from agents.pc_search import PCFileSearch
from agents.semantic_intent_router import (
    LearnedPhraseStore,
    LexicalCPUEmbedder,
    OllamaCPUEmbedder,
    SemanticIntentRouter,
    extract_entities,
)
from agents.workspace_agent import WorkspaceAgent
from app import build_application
from core.config import load_config
from core.contracts import (
    AgentEvent,
    ModelRequest,
    ModelResponse,
    RoutingMode,
)
from core.ports import BaseEmbeddingProvider, BaseModelRouter
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _make_cascaded_stack(
    tmp_path: Path,
    *,
    embedder: BaseEmbeddingProvider | None = None,
    model_router: BaseModelRouter | None = None,
) -> tuple[Path, Path, WorkspaceAgent, RuleCoordinator]:
    d_sim = tmp_path / "sim_d"
    d_sim.mkdir(parents=True, exist_ok=True)
    (d_sim / "notes.md").write_text("# Notes\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=str(d_sim), check=True, capture_output=True)

    c_docs = tmp_path / "sim_docs"
    c_docs.mkdir(parents=True, exist_ok=True)
    (c_docs / "My_Resume.pdf").write_text("pdf", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    for app_id, disp, exe_name, aliases in [
        ("brave", "Brave Browser", "brave.exe", ["brave", "brave browser"]),
        ("chrome", "Google Chrome", "chrome.exe", ["chrome", "google chrome"]),
        ("spotify", "Spotify", "Spotify.exe", ["spotify"]),
        ("vscode", "Visual Studio Code", "Code.exe", ["vscode", "vs code", "code"]),
        ("explorer", "File Explorer", "explorer.exe", ["explorer", "file explorer"]),
    ]:
        p = fake_bin / exe_name
        p.write_bytes(b"FAKE")
        catalog._register(
            AppEntry(
                app_id=app_id,
                display_name=disp,
                path=str(p),
                kind="exe",
                source="programs",
                aliases=aliases,
            )
        )

    policy = PolicyEngine(allowed_roots=[str(d_sim)], read_roots=[str(c_docs)])
    audit = AuditLogger(tmp_path / "logs" / "actions.jsonl")
    ws_agent = WorkspaceAgent(
        policy,
        audit,
        default_root=str(d_sim),
        app_catalog=catalog,
        pc_search=PCFileSearch(search_roots=[str(d_sim), str(c_docs)]),
        action_registry=AppActionRegistry(),
    )
    git_agent = GitToolsAgent(policy, audit, default_repo=str(d_sim))
    reg = PluginRegistry({"agents": {"workspace": True, "git_tools": True}})
    reg.register_agent(ws_agent)
    reg.register_agent(git_agent)

    sem_router = SemanticIntentRouter(
        embedder=embedder,
        phrase_store=LearnedPhraseStore(tmp_path / "learned_phrases.json"),
    )
    coord = RuleCoordinator(
        registry=reg,
        audit=audit,
        default_root=str(d_sim),
        policy=policy,
        app_catalog=catalog,
        semantic_router=sem_router,
        model_router=model_router,
    )
    return d_sim, c_docs, ws_agent, coord


def test_lexical_cpu_embedder_and_entity_extractor(tmp_path: Path) -> None:
    _d, _c, ws, _coord = _make_cascaded_stack(tmp_path)
    emb = LexicalCPUEmbedder()
    assert emb.is_available() is True
    vecs = emb.embed_texts(["i am in the mood for chill jazz", "hello world"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 256

    ent = extract_entities(
        "could you check brave browser for github.com or my D drive bluetooth?",
        catalog=ws.app_catalog,
        registry=ws.action_registry,
    )
    assert "brave" in ent.apps
    assert any("brave" in b for b in ent.browsers)
    assert "github.com" in ent.urls_or_domains
    assert "D:\\" in ent.drive_paths
    assert "bluetooth" in ent.settings_pages


def test_out_of_the_box_human_phrasings_via_semantic_router(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d_sim, _c, _ws, coord = _make_cascaded_stack(tmp_path)

    started_uris: list[str] = []
    spawned: list[list[str]] = []
    real_popen = subprocess.Popen

    def _safe_popen(cmd, **kw):
        if cmd and str(cmd[0]).lower().endswith("git"):
            return real_popen(cmd, **kw)
        spawned.append(list(cmd))
        return None

    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", _safe_popen)

    # 1. Zero exact command words — mood-based music phrasing -> Spotify search
    r_mood = coord.handle(AgentEvent(trigger="chat", text="I'm in the mood to hear some chill jazz tunes"))
    assert r_mood.ok is True, r_mood.message
    assert any("SemanticRouter: play_media" in t for t in r_mood.trace)
    assert started_uris[-1].startswith("spotify:search:")
    assert "chill" in started_uris[-1] and "jazz" in started_uris[-1]

    # 2. Conversational Git phrasing outside hardcoded rules
    r_git = coord.handle(AgentEvent(trigger="chat", text="did i mess up anything in my repo today?"))
    assert r_git.ok is True, r_git.message
    assert any("SemanticRouter: git_summary" in t for t in r_git.trace)
    assert "unborn HEAD" in r_git.message

    # 3. Indirect settings phrasing without "open" verb at start
    r_bt = coord.handle(AgentEvent(trigger="chat", text="pop up the bluetooth preference panel"))
    assert r_bt.ok is True, r_bt.message
    assert started_uris[-1] == "ms-settings:bluetooth"

    # 4. Indirect PC search ("i lost My_Resume.pdf somewhere on my laptop")
    r_lost = coord.handle(AgentEvent(trigger="chat", text="i lost My_Resume.pdf somewhere on my laptop"))
    assert r_lost.ok is True, r_lost.message
    assert "My_Resume.pdf" in r_lost.message

    # 5. Indirect software inventory phrasing ("what software sits on this laptop")
    r_sw = coord.handle(AgentEvent(trigger="chat", text="what programs are sitting on this machine?"))
    assert r_sw.ok is True, r_sw.message
    assert "Brave Browser" in r_sw.message

    # 6. Indirect scaffold ("bootstrap a python template project called demo_lab")
    r_scaf = coord.handle(
        AgentEvent(trigger="chat", text="bootstrap a starter python workspace called demo_lab")
    )
    assert r_scaf.ok is True, r_scaf.message
    assert r_scaf.proposal is not None and r_scaf.proposal.kind == "scaffold"
    assert Path(r_scaf.proposal.target_path).resolve() == (d_sim / "demo_lab").resolve()


def test_learned_phrase_memory_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _d, _c, _ws, coord = _make_cascaded_stack(tmp_path)
    started_uris: list[str] = []
    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)

    # Natural teaching syntax ("when I say chill mode, play lofi beats in spotify")
    r_teach = coord.handle(
        AgentEvent(trigger="chat", text="when I say chill mode, play lofi beats in spotify")
    )
    assert r_teach.ok is True and "Learned:" in r_teach.message

    # Invoking the learned phrase executes the mapped action
    r_run = coord.handle(AgentEvent(trigger="chat", text="chill mode"))
    assert r_run.ok is True
    assert started_uris[-1] == "spotify:search:lofi%20beats"

    # /phrases lists it & disk persistence works across fresh LearnedPhraseStore load
    r_list = coord.handle(AgentEvent(trigger="chat", text="/phrases"))
    assert "chill mode" in r_list.message

    reloaded = LearnedPhraseStore(tmp_path / "learned_phrases.json")
    assert reloaded.match("chill mode") == "play lofi beats in spotify"

    # /unlearn removes it cleanly
    r_forget = coord.handle(AgentEvent(trigger="chat", text="/unlearn chill mode"))
    assert r_forget.ok is True
    reloaded_after = LearnedPhraseStore(tmp_path / "learned_phrases.json")
    assert reloaded_after.match("chill mode") is None


def test_part2_model_router_drop_in_seam_and_cascaded_refinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_requests: list[ModelRequest] = []

    class _MockPart2ModelRouter(BaseModelRouter):
        def infer(self, request: ModelRequest) -> ModelResponse:
            seen_requests.append(request)
            if "something dark" in request.prompt.lower():
                # Part 2 refines ambiguous intent into 'windows_settings'
                return ModelResponse(
                    text="Opening display settings.",
                    model_used="gemma3:4b",
                    is_local=(request.mode != RoutingMode.CLOUD),
                    confidence=0.92,
                    routing_reason="part2_local_refined",
                    refined_intent="windows_settings",
                )
            return ModelResponse(
                text="Answered cleanly by Part 2 orchestrator!",
                model_used="gemini-cloud" if request.mode == RoutingMode.CLOUD else "gemma3:4b",
                is_local=(request.mode != RoutingMode.CLOUD),
                confidence=0.95,
                routing_reason="part2_cloud_escalated" if request.mode == RoutingMode.CLOUD else "part2_local_llm",
                redactions_applied=1 if request.mode == RoutingMode.CLOUD else 0,
            )

    # Part 1 alone: ambiguous prompt gives clarification & sets ready_for_part2 metadata
    _d1, _c1, _ws1, coord_part1 = _make_cascaded_stack(tmp_path / "p1")
    r_ambig = coord_part1.handle(AgentEvent(trigger="chat", text="notes layout please"))
    assert r_ambig.ok is False
    assert r_ambig.metadata.get("ready_for_part2") is True
    assert len(r_ambig.metadata.get("semantic_candidates", [])) >= 1

    # Drop Part 2 ModelRouter onto the SAME coordinator seam -> cascaded refinement works!
    started_uris: list[str] = []
    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)

    coord_part1.bind_model_router(_MockPart2ModelRouter())

    # 1. Refined intent execution on a vague prompt -> ModelRequest receives narrowed candidates + entities
    r_ref = coord_part1.handle(AgentEvent(trigger="chat", text="night light something dark"))
    assert r_ref.ok is True
    assert r_ref.model_used == "gemma3:4b"
    assert r_ref.routing_reason == "part2_local_refined"
    assert started_uris[-1] == "ms-settings:"
    assert seen_requests[-1].task_type == "routing"
    assert len(seen_requests[-1].candidate_intents) >= 1
    assert seen_requests[-1].extracted_entities is not None

    # 2. Free-form Q&A in CLOUD mode propagates local/cloud/redaction telemetry cleanly to UI
    r_cloud = coord_part1.handle(
        AgentEvent(
            trigger="chat",
            text="compare quicksort and mergesort trade-offs?",
            mode=RoutingMode.CLOUD,
        )
    )
    assert r_cloud.ok is True
    assert r_cloud.is_local is False
    assert r_cloud.model_used == "gemini-cloud"
    assert r_cloud.redactions_applied == 1
    assert "Answered cleanly by Part 2 orchestrator!" in r_cloud.message


def test_ollama_cpu_embedder_strict_cpu_and_offline_graceful_fallback() -> None:
    # Unreachable port -> is_available() safely returns False and SemanticIntentRouter stays online via lexical CPU embedder
    off_emb = OllamaCPUEmbedder(ollama_url="http://127.0.0.1:59999", timeout_sec=0.3)
    assert off_emb.is_available() is False
    sem_router = SemanticIntentRouter(embedder=off_emb)
    res = sem_router.analyze("did i break anything in my git repo today?")
    assert res.top_intent == "git_summary"
    assert res.route_tier == "direct"
    assert res.used_dense_embeddings is False


def test_build_application_wires_semantic_router_and_optional_model_router(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.semantic_router.enabled is True
    assert cfg.part2_orchestrator.enabled is True
    assert cfg.part2_orchestrator.general_local_model == "qwen3:4b"

    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    reg, coord, _pol, _aud = build_application(cfg, app_catalog=catalog)
    assert coord.semantic_router is not None
    assert coord.model_router is not None
    assert "ollama" in reg.list_providers()
    assert "gemini" in reg.list_providers()

    st = coord.handle(AgentEvent(trigger="chat", text="/status"))
    assert "Semantic NLU:" in st.message
    assert "Part 2 ModelRouter:" in st.message
    assert "active (qwen3:4b)" in st.message

    # Disabling part2_orchestrator keeps the seam pluggable and detached cleanly
    disabled_cfg = cfg.model_copy(
        update={
            "part2_orchestrator": cfg.part2_orchestrator.model_copy(update={"enabled": False}),
            "audit_log_path": str(tmp_path / "actions.jsonl"),
        }
    )
    _reg2, coord2, _pol2, _aud2 = build_application(disabled_cfg, app_catalog=catalog)
    assert coord2.model_router is None
