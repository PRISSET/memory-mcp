import json
import subprocess
from pathlib import Path

import pytest

from memory_mcp.documents import Document, chunk, content_hash, parse
from memory_mcp.index import Index
from memory_mcp.repo import KnowledgeRepo
from memory_mcp.service import KnowledgeService, NotFound, pack

FACTS = [
    ("Wan 2.2 speed on RTX 4090", "Генерация 5-секундного клипа 1280x720 в Wan 2.2 на RTX 4090 заняла 210 секунд.",
     "result", "video-exp", []),
    ("TeaCache rejected", "Пользователь отклонил workflow с TeaCache: лица плывут, детали замылены.",
     "rejected", "video-exp", []),
    ("TensorRT engine", "Сборка TensorRT engine для SDXL: скорость как у ComfyUI (~4 с на кадр), но на 40% меньше VRAM.",
     "result", "trt-bench", []),
    ("uv вместо pip", "Пользователь предпочитает uv вместо pip и всегда отвечать по-русски.", "preference", None, []),
    ("Production deploy", "Production API runs on port 8080 behind nginx, deploy via rsync and systemd.",
     "fact", "web-api", []),
    ("Dataset labels", "Для LoRA на датасете faces-v2 доверять меткам пользователя, не переразмечать.",
     "decision", "faces-dataset", []),
    ("LoRA Network Dimension", "Для персонажной LoRA на SDXL хватает network_dim 32; 64 даёт переобучение лица.",
     "result", None, ["network rank", "network_dim", "размерность сети", "ранг LoRA"]),
]
QUERIES = [
    ("сколько секунд генерация видео на 4090", 0),
    ("какие workflow я отклонял", 1),
    ("что известно про TensorRT", 2),
    ("pip или uv", 3),
    ("где крутится прод и как деплоить", 4),
    ("как размечать датасет faces", 5),
    ("какой ранг LoRA взять для персонажа", 6),
    ("network rank for a character", 6),
]


def make_service(tmp: Path, name: str, remote: str | None) -> KnowledgeService:
    repo = KnowledgeRepo(tmp / name / "repo", remote=remote)
    svc = KnowledgeService(repo, Index(tmp / name / "index.db"), push_after_write=False)
    svc.start()
    return svc


@pytest.fixture(scope="module")
def remote(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("remote") / "kb.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(path)], check=True)
    return str(path)


@pytest.fixture(scope="module")
def svc(tmp_path_factory) -> KnowledgeService:
    s = make_service(tmp_path_factory.mktemp("kb"), "a", None)
    for title, text, kind, project, aliases in FACTS:
        r = s.add(title, text, kind=kind, project=project, aliases=aliases, category="lora" if aliases else "general")
        assert r["status"] == "created", r
    return s


# ---------- documents ----------

def test_roundtrip_keeps_id_and_hash():
    d = Document(title="LoRA Network Dimension", body="Текст.\n\n## Results\nnetwork_dim 32", aliases="dim, rank")
    back = parse(d.render())
    assert back.id == d.id and back.aliases == ["dim", "rank"] and back.content_hash() == d.content_hash()


def test_hash_is_conservative():
    assert content_hash("T", "a  \r\nb\n\n\n\nc") == content_hash("T", "a\nb\n\nc")
    assert content_hash("T", "lr = 1e-4") != content_hash("T", "lr = 1e-5")


def test_chunks_carry_their_heading():
    body = "Intro.\n\n## Results\n" + ("Результат эксперимента. " * 80) + "\n\n## Limits\nТолько SDXL."
    parts = chunk(Document(title="X", body=body), limit=600)
    assert len(parts) > 2 and parts[-1].startswith("Limits:")


# ---------- search ----------

@pytest.mark.parametrize("query,want", QUERIES)
def test_top1(svc, query, want):
    hits = svc.search(query, top_k=3)["results"]
    assert hits and hits[0]["title"] == FACTS[want][0], [(h["title"], h["sim"]) for h in hits]


def test_alias_is_a_ranking_of_its_own(svc):
    r = svc.search("что такое network_dim", top_k=3)["results"]
    assert r[0]["title"] == "LoRA Network Dimension" and "alias" in r[0]["matched_by"]


def test_unrelated_query_finds_little(svc):
    assert len(svc.search("рецепт борща со сметаной", top_k=5)["results"]) <= 1


def test_category_filter(svc):
    r = svc.search("network rank", category=["general"])["results"]
    assert all(x["category"] == "general" for x in r)


def test_explain(svc):
    doc = svc.search("ранг LoRA")["results"][0]
    e = svc.explain("ранг LoRA", doc["id"])
    assert e["methods"]["alias"]["rank"] == 1 and e["cosine_best_chunk"] > 0.5


def test_pack_budget(svc):
    out = pack(svc.search("", top_k=10)["results"], budget_tokens=60)
    assert len(out) <= 60 * 3.2 + 40


# ---------- duplicates, archive, relations ----------

def test_exact_duplicate_refused(svc):
    title, text, *_ = FACTS[3]
    r = svc.add(title, text)
    assert r["status"] == "duplicate"


def test_near_duplicate_refused_unless_forced(svc):
    r = svc.add("uv вместо pip", "Пользователь предпочитает uv вместо pip, и всегда отвечать по-русски.",
                kind="preference")
    assert r["status"] in ("probable_duplicate", "created")
    if r["status"] == "created":
        assert r["review"], r      # at least flagged for review


def test_other_numbers_are_new_knowledge(svc):
    r = svc.add("Wan 2.2 speed on RTX 3090", "Генерация 5-секундного клипа 1280x720 в Wan 2.2 на RTX 3090 заняла 380 секунд.",
                kind="result", project="video-exp")
    assert r["status"] == "created", r
    assert any(x["type"] in ("related", "semantic_duplicate") for x in svc.get(r["id"])["relations"])


def test_archive_and_supersede(svc):
    old = svc.add("Старый совет", "Для LoRA всегда ставить learning rate 1e-3, без исключений.")["id"]
    new = svc.add("Новый совет", "Для LoRA на SDXL learning rate 1e-4, на SD1.5 можно 5e-4.")["id"]
    svc.archive(old, reason="устарело", superseded_by=new)
    assert svc.get(old)["status"] == "superseded"
    assert all(h["id"] != old for h in svc.search("learning rate для LoRA")["results"])
    rel = svc.get(new)["relations"]
    assert any(r["type"] == "supersedes" and r["id"] == old for r in rel)
    assert (svc.repo.root / svc.get(old)["path"]).exists()      # never deleted


def test_update_moves_file_and_keeps_id(svc):
    doc = svc.search("TensorRT engine")["results"][0]
    r = svc.update(doc["id"], category="engines/tensorrt", add_aliases=["trt"])
    got = svc.get(doc["id"][:8])
    assert got["path"].startswith("personal/knowledge/engines/tensorrt/") and "trt" in got["aliases"]
    assert not (svc.repo.root / doc["path"]).exists() and r["id"] == doc["id"]


def test_not_found(svc):
    with pytest.raises(NotFound):
        svc.get("deadbeef")


# ---------- claims and contradictions ----------

def test_claims_contradiction_and_conditions(svc):
    a = svc.add("LR для LoRA (A)", "Рекомендуемый learning rate для персонажной LoRA на SDXL с AdamW: 1e-4.",
                claims=[{"subject": "LoRA training", "predicate": "recommended_learning_rate", "value": "1e-4",
                         "conditions": {"model": "SDXL", "optimizer": "AdamW"}}])
    b = svc.add("LR для LoRA (B)", "По нашим замерам на SDXL с AdamW лучше learning rate 3e-4 для персонажей.",
                claims=[{"subject": "lora training", "predicate": "recommended learning rate", "value": "3e-4",
                         "conditions": {"model": "SDXL", "optimizer": "AdamW"}}])
    c = svc.add("LR для LoRA (C)", "На SD1.5 с Prodigy learning rate 1.0 — это нормально.",
                claims=[{"subject": "LoRA training", "predicate": "recommended_learning_rate", "value": "1.0",
                         "conditions": {"model": "SD1.5", "optimizer": "Prodigy"}}])
    assert b["claim_conflicts"] and b["claim_conflicts"][0]["rule"] == "contradiction"
    rules = {x["rule"] for x in c["claim_conflicts"]}
    assert rules == {"conditional"}
    open_ = [x for x in svc.conflicts() if x["kind"] == "claim" and x["rule"] == "contradiction"]
    pair = open_[0]["pair"]
    svc.resolve_conflict(pair, "contradiction", "разные замеры", 0.8)
    assert all(x["pair"] != pair for x in svc.conflicts())
    assert any(x["verdict"] == "contradiction" for x in svc.conflicts("confirmed"))
    warn = svc.search("learning rate LoRA SDXL AdamW")["warnings"]
    assert any("contradicts" in w for w in warn), warn
    assert a["status"] == "created"


def test_duplicates_listing_and_verdict(svc):
    items = svc.duplicates()
    sem = [x for x in items if x["kind"] == "semantic"]
    if sem:
        svc.resolve_conflict(":".join(sem[0]["ids"]), "not_duplicate")
        assert all(set(x["ids"]) != set(sem[0]["ids"]) for x in svc.duplicates())


# ---------- index is derived data ----------

def test_rebuild_restores_everything(svc):
    before = svc.health()
    svc.rebuild()
    after = svc.health()
    assert after["documents"] == before["documents"] and after["relations"] == before["relations"]
    assert after["claims"] == before["claims"] and after["integrity"] == "ok"


def test_hand_edit_is_picked_up(svc):
    doc = svc.search("Production deploy")["results"][0]
    path = svc.repo.root / doc["path"]
    path.write_text(path.read_text().replace("port 8080", "port 9090"))
    assert svc.refresh()["indexed"] == 1
    assert "9090" in svc.get(doc["id"])["body"]


def test_broken_file_does_not_break_index(svc):
    (svc.repo.root / "knowledge/general/broken.md").write_text("no front matter here")
    stats = svc.refresh()
    assert stats["errors"] == 1 and svc.health()["index_errors"]
    (svc.repo.root / "knowledge/general/broken.md").unlink()


# ---------- two machines, one remote ----------

def test_two_machines(tmp_path, remote):
    a = make_service(tmp_path, "a", remote)
    a.sync()
    b = make_service(tmp_path, "b", remote)
    b.sync()
    x = a.add("Док машины A", "На машине A: torch.compile ускоряет Wan 2.2 на 18% на 4090.")["id"]
    y = b.add("Док машины B", "На машине B: FP8 веса Flux занимают 12 ГБ VRAM вместо 23.")["id"]
    for s in (a, b, a):
        r = s.sync()
        assert r["error"] is None, r
    assert a.get(y)["title"] == "Док машины B" and b.get(x)["title"] == "Док машины A"
    assert b.search("torch.compile Wan")["results"][0]["id"] == x

    # both edit the same document: nothing is lost, a conflict is recorded
    a.update(x, content="На машине A: torch.compile ускоряет Wan 2.2 на 20% на 4090.")
    b.update(x, content="На машине B проверили: torch.compile даёт 15% на 4090.")
    assert a.sync()["error"] is None
    r = b.sync()
    assert r["error"] is None and len(r["conflicts"]) == 1, r
    conflict = r["conflicts"][0]
    assert "20%" in b.get(x)["body"]                                   # remote version at the path
    assert "15%" in (b.repo.root / conflict["local_copy"]).read_text()  # local version kept
    key = next(c["pair"] for c in b.conflicts() if c["kind"] == "sync")
    b.resolve_conflict(key, "keep_local")
    assert "15%" in b.get(x)["body"]
    assert not [c for c in b.conflicts() if c["kind"] == "sync"]
    b.sync()
    a.sync()
    assert "15%" in a.get(x)["body"]
    assert a.health()["unpushed_commits"] == 0 and b.health()["unpushed_commits"] == 0


def test_offline_machine_keeps_working(tmp_path):
    s = make_service(tmp_path, "off", str(tmp_path / "missing.git"))
    r = s.add("Офлайн заметка", "Без сети документ сохраняется локально и уйдёт при следующем sync.")
    assert r["status"] == "created"
    assert s.sync()["error"]                 # reported, not raised
    assert s.search("офлайн заметка")["results"]


def test_poll_syncs_only_on_change(tmp_path, remote):
    a = make_service(tmp_path, "pa", remote)
    a.sync()
    b = make_service(tmp_path, "pb", remote)
    b.sync()
    assert a.poll() is None and b.poll() is None          # nothing moved: just one ls-remote each
    z = b.add("Poll doc", "Пулл каждые 5 секунд подхватывает документ с другой машины.")["id"]
    rb = b.poll()
    assert rb and rb["pushed_commits"] >= 1, rb               # local commits waiting -> pushed
    r = a.poll()
    assert r and r["pulled_files"] >= 1 and a.get(z)["title"] == "Poll doc"
    assert a.poll() is None


# ---------- client configs ----------

def test_clients_config_roundtrip(tmp_path, monkeypatch):
    from memory_mcp import clients
    other = {"mcpServers": {"research": {"command": "uv"}}, "theme": "dark"}
    path = tmp_path / "mcp_config.json"
    path.write_text(json.dumps(other))
    agy = clients.JsonClient("agy", path, "mcpServers", {"serverUrl": clients.MCP_URL}, lambda: True)
    assert clients.json_merge(path, clients._set_entry(agy, False))
    data = json.loads(path.read_text())
    assert data["mcpServers"]["memory"] == {"serverUrl": clients.MCP_URL} and data["mcpServers"]["research"]
    assert not clients.json_merge(path, clients._set_entry(agy, False))          # idempotent
    clients.json_merge(path, clients._set_entry(agy, True))
    assert json.loads(path.read_text()) == other

    toml = tmp_path / "config.toml"
    toml.write_text('model = "x"\n\n[mcp_servers.other]\ncommand = "y"\n')
    monkeypatch.setattr(clients, "CODEX_TOML", toml)
    assert clients._codex(False) and not clients._codex(False)
    assert 'url = "' in toml.read_text() and "[mcp_servers.other]" in toml.read_text()
    clients._codex(True)
    assert toml.read_text() == 'model = "x"\n\n[mcp_servers.other]\ncommand = "y"\n'

    md = "# Mine\n\ntext\n\n## Other\nkeep\n"
    added = clients.rules_section(md, clients.RULES.format(mark=clients.RULE_MARK, repo="r"))
    assert "knowledge_add" in added and "## Other\nkeep" in added
    assert clients.rules_section(added, "").strip() == md.strip()


def test_clients_nested_section(tmp_path):
    from memory_mcp import clients
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"mcp": {"servers": {"research": {"type": "local"}}}}))
    oc = clients.JsonClient("opencode", path, "mcp.servers", {"type": "remote", "url": "u"}, lambda: True)
    clients.json_merge(path, clients._set_entry(oc, False))
    assert json.loads(path.read_text())["mcp"]["servers"]["memory"]["url"] == "u"
    clients.json_merge(path, clients._set_entry(oc, True))
    assert json.loads(path.read_text()) == {"mcp": {"servers": {"research": {"type": "local"}}}}


# ---------- shared vs personal ----------

def test_project_and_preferences_never_reach_git(tmp_path, remote):
    a = make_service(tmp_path, "pa", remote)
    shared = a.add("Flux FP8 VRAM", "FP8 веса Flux занимают 12 ГБ VRAM вместо 23 на 4090.", kind="result",
                   claims=[{"subject": "Flux FP8", "predicate": "VRAM", "value": "12 GB"}])
    proj = a.add("Прод сервер", "API проекта крутится на порту 8080, деплой через rsync.", project="web-api",
                 claims=[{"subject": "web-api", "predicate": "port", "value": 8080}])
    pref = a.add("Ответы по-русски", "Пользователь хочет ответы только по-русски.", kind="preference")
    assert shared["scope"] == "shared" and proj["scope"] == "personal" and pref["scope"] == "personal"
    a.link(proj["id"], shared["id"], "references")
    assert a.sync()["error"] is None

    tracked = a.repo.git("ls-files")
    assert "Прод" not in tracked and "personal/" not in tracked
    shared_logs = "".join(a.repo.read(f) for f in ("relations/claims.jsonl", "relations/document-relations.jsonl"))
    assert proj["id"] not in shared_logs and shared["id"] in shared_logs and "8080" not in shared_logs

    b = make_service(tmp_path, "pb", remote)
    b.sync()
    assert b.get(shared["id"])["title"] == "Flux FP8 VRAM"
    with pytest.raises(NotFound):
        b.get(proj["id"])
    # the owner still finds personal documents, with their claims and relations
    hit = a.search("на каком порту прод")["results"][0]
    assert hit["id"] == proj["id"] and hit["scope"] == "personal"
    assert a.get(proj["id"])["claims"] and a.get(proj["id"])["relations"]

    with pytest.raises(ValueError):
        a.add("Смешанный", "Обучение LoRA проекта X: lr 1e-4.", project="x", scope="shared")


def test_scope_moves_document_and_its_records(tmp_path, remote):
    a = make_service(tmp_path, "sa", remote)
    d = a.add("Wan скорость", "Wan 2.2 на 4090: 210 секунд на клип 1280x720.", kind="result",
              claims=[{"subject": "Wan 2.2", "predicate": "time 4090", "value": "210 s"}])["id"]
    a.sync()
    a.update(d, scope="personal")
    a.sync()
    assert d not in a.repo.read("relations/claims.jsonl") and d in a.repo.read("personal/relations/claims.jsonl")
    assert "Wan" not in a.repo.git("ls-files")
    assert a.get(d)["claims"]
    a.update(d, scope="shared")
    assert d in a.repo.read("relations/claims.jsonl") and d not in a.repo.read("personal/relations/claims.jsonl")


def test_privatize_moves_old_project_docs(tmp_path):
    s = make_service(tmp_path, "pv", None)
    d = s.add("Старый проектный", "Сервер проекта на 10.0.0.5.", category="projects/web", scope=None)["id"]
    assert s.get(d)["path"].startswith("personal/")
    s.update(d, scope="shared", category="infra")            # pretend it was written before scopes existed
    assert [x["id"] for x in s.privatize()] == []
    s.update(d, project="web", scope="personal")
    s.update(d, scope="personal")
    s.repo.move(s.get(d)["path"], s.get(d)["path"].removeprefix("personal/"))   # an old shared file
    s.refresh()
    assert [x["id"] for x in s.privatize()] == [d]
    s.privatize(apply=True)
    assert s.get(d)["path"].startswith("personal/") and not s.privatize()
