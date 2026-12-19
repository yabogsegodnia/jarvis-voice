"""Мета и гайды по Доте: разбор страниц Dota2ProTracker без сети."""
import os

import httpx
import pytest

os.environ["JARVIS_DRY_RUN"] = "1"

from jarvis import dota  # noqa: E402

GUIDES = "".join(f'<a href="/guides/{s}">x</a>' for s in (
    "abaddon-pos3", "earthshaker-pos2", "earthshaker-pos4", "earthshaker-pos2#pros", "queen-of-pain-pos2",
    "role/mid"))


def _row(name, matches, wins, tier="null", pos=2):
    return (f'{{hero_id:1,hero_name:"{name}",npc:"x",position:"pos {pos}",mmr:7000,period:"8",league_id:0,tier:{tier},'
            f'facet_name:"No Facet",description:"Synthetic.",matches:{matches},all_role_matches:99999,wins:{wins},win_rate:.5,'
            f'detailed_stats:{{best_build_winrate:{{num_wins:1,position:"pos {pos}"}},radiant_matches:1}}}}')


META = "<script>" + ",".join([
    _row("Sand King", 5356, 2780, '"A"'), _row("Earthshaker", 6684, 3670, '"S"'), _row("Pudge", 6000, 2700, '"C"'),
    _row("Visage", 60, 50),                       # винрейт 83%, но это пара мейнеров, а не мета
    _row("Axe", 3000, 2900, pos=3)]) + "</script>"  # чужая роль
GUIDE = """<div>Patch 7.42a</div><div>D2PT Rating A 79 /100</div><div>Win rate 52.2%</div><div>Games 6,695</div>
<div>Start fights from fog and take Talents that fit.</div><div>How to play Abaddon Offlane in 7.42a</div><p>Wears down the carry with <b><img alt="">Aphotic Shield</b>.</p>
<div>Key rule 1</div><p>Max <b>Aphotic Shield</b> first.</p><div>Key rule 2</div><p>Rush Aghanim&#39;s Scepter.</p>
<div>Item build</div><div>Start</div><div><img alt="Tango"><img alt="Circlet"> 2</div><div>Core progression</div>
<div>Ability build</div><div>Levels 1–10</div><div><img alt="Aphotic Shield">1</div>
<div><img alt="Curse of Avernus">2</div><div>Talents</div><div>10 +25 Curse of Avernus DPS</div><div>Game flow</div>
<div>0–5 min</div><div>Trade Around</div><p>Goal: Trade in lane.</p><p>Avoid: Razor without shield.</p>
<div>Core items</div><div><img alt=""></div><div>Phase Boots</div><div>6–8 min</div><p>Gives armor.</p>
<div>Also common in this role</div><div>Magic Wand 87%</div><div>Situational items</div>
<div>In lane against the enemy Carry</div><div>Riki +3.3%</div><div>Razor -8.1%</div><div>Even lane</div>
<div>Biggest ways games are thrown on Abaddon</div><div>1</div><div>Getting caught alone</div><p>Step off vision.</p>
<div>5</div><div>Next: How to Climb</div>"""


NOW = 1797000000  # 11.12.2026
PATCHES = [("7.41f", NOW - 80 * 86400), ("7.42", NOW - 23 * 86400), ("7.42a", NOW - 17 * 86400)]


@pytest.fixture(autouse=True)
def patches(monkeypatch):
    found = list(PATCHES)
    monkeypatch.setattr(dota, "_patches", lambda hour: found)
    monkeypatch.setattr(dota.time, "time", lambda: NOW)
    dota._heroes.cache_clear()
    yield found
    dota._heroes.cache_clear()


@pytest.fixture
def site(monkeypatch):
    asked = []

    def page(path):
        asked.append(path)
        return {"/guides": GUIDES, "/meta?position=pos%202": META}.get(path, GUIDE)

    monkeypatch.setattr(dota, "_page", page)
    return asked


def test_meta_is_sorted_by_winrate_and_names_the_patch(site):
    out = dota.lookup("mid").splitlines()
    assert "патч 7.42a (с 24.11)" in out[0] and "прошлом" not in out[0]
    assert out[1:] == ["Earthshaker: 54.9% побед, 6684 матчей, тир S", "Sand King: 51.9% побед, 5356 матчей, тир A",
                       "Pudge: 45.0% побед, 6000 матчей, тир C"]


def test_meta_warns_about_a_fresh_patch_and_works_without_it(site, patches):
    patches.append(("7.42b", NOW - 2 * 86400))
    assert "патч 7.42b" in (out := dota.lookup("mid")) and "2 дн. назад" in out
    patches.clear()
    assert "патч" not in dota.lookup("mid") and "Earthshaker: 54.9%" in dota.lookup("mid")


def test_patch_list_takes_the_current_one_and_its_version(monkeypatch):
    monkeypatch.undo()
    listed = {"patches": [{"patch_number": n, "patch_timestamp": t} for n, t in (
        ("7.42", 100), ("7.41", 50), ("7.42a", 200), ("7.43", 9e12))]}  # 7.43 объявлен, но ещё не вышел
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(200, json=listed, request=httpx.Request("GET", url)))
    dota._patches.cache_clear()
    assert dota._patch() == [("7.42a", 200), ("7.42", 100)]
    dota._patches.cache_clear()
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(503, request=httpx.Request("GET", url)))
    assert dota._patch() == []
    dota._patches.cache_clear()


def test_guide_has_build_skills_and_playstyle(site):
    out = dota.lookup("offlane", "Abaddon")
    assert site[-1] == "/guides/abaddon-pos3"
    for part in ("7.42a", "52.2%", "6,695", "Max Aphotic Shield first.", "Tango, Circlet ×2",
                 "Phase Boots (6–8 min): Gives armor.", "Magic Wand 87%", "1 Aphotic Shield, 2 Curse of Avernus",
                 "10 +25 Curse of Avernus DPS", "Goal: Trade in lane.", "Avoid: Razor without shield.",
                 "Razor -8.1%", "Getting caught alone", "dotabuff.com/heroes/abaddon"):
        assert part in out, part


@pytest.mark.parametrize("role,hero,slug", [
    ("", "Abaddon", "abaddon-pos3"),            # роль не назвали — берём ту, для которой есть гайд
    ("support", "Earth Shaker", "earthshaker-pos4"),
    ("mid", "Queen of Pain", "queen-of-pain-pos2"),
    ("3", "abadon", "abaddon-pos3"),            # распознавание речи теряет буквы
])
def test_finds_the_guide(site, role, hero, slug):
    dota.lookup(role, hero)
    assert site[-1] == f"/guides/{slug}"


def test_no_guide_for_the_role_names_the_existing_ones(site):
    assert "mid, support" in dota.lookup("carry", "Earthshaker")


def test_unknown_hero_and_role_are_said_plainly(site):
    assert "нет" in dota.lookup("mid", "Геральт")
    with pytest.raises(ValueError):
        dota.lookup("лес")


def test_changed_layout_is_an_error_not_an_empty_guide(monkeypatch):
    monkeypatch.setattr(dota, "_page", lambda path: GUIDES if path == "/guides" else "<p>New design</p>")
    with pytest.raises(RuntimeError):
        dota.lookup("offlane", "Abaddon")
    with pytest.raises(RuntimeError):
        dota.lookup("mid")


# ── гайды закрыты: сборка по про-матчам OpenDota (16.12: три запроса подряд — 403) ─

def _match(lane, wards, ts=NOW - 86400, extra=()):
    return {"lane": lane, "wards": wards, "ts": ts, "skills": [1, 2, 2, 1, 2, 3, 2, 1, 1, 4],
            "buys": [{"key": "tango", "time": -60}, {"key": "boots", "time": 100}, {"key": "phase_boots", "time": 420},
                     {"key": "blink", "time": 900}, {"key": "blink", "time": 2400}, *extra]}


@pytest.fixture
def opendota(monkeypatch):
    rows = [_match(3, 1) for _ in range(24)] + [_match(1, 14) for _ in range(12)] + [_match(2, 0)]
    api = {"/heroes": [{"id": 2, "localized_name": "Axe"}, {"id": 36, "localized_name": "Nature's Prophet"}],
           "/constants/items": {"tango": {"dname": "Tango", "cost": 90}, "boots": {"dname": "Boots of Speed", "cost": 500},
                                "phase_boots": {"dname": "Phase Boots", "cost": 1450, "created": True, "components": ["boots"]},
                                "blink": {"dname": "Blink Dagger", "cost": 2250, "created": False}},
           "/constants/ability_ids": {"1": "a", "2": "b", "3": "c", "4": "special_bonus", "5,6": "x"},
           "/constants/abilities": {"a": {"dname": "Battle Hunger"}, "b": {"dname": "Counter Helix"},
                                    "c": {"dname": "Culling Blade"}, "special_bonus": {"dname": "+15 Strength"}},
           "/explorer": {"rows": rows}}

    def closed(path):
        r = httpx.Response(403, request=httpx.Request("GET", dota.SITE + path))
        r.raise_for_status()

    monkeypatch.setattr(dota, "_page", closed)
    monkeypatch.setattr(dota, "_api", lambda path, **kw: api[path])
    dota._names.cache_clear()
    yield api
    dota._names.cache_clear()


def test_closed_guides_fall_back_to_pro_matches(opendota):
    out = dota.lookup("offlane", "Axe")
    for part in ("Axe, offlane, патч 7.42a, матчи с 10.12", "из 24 про-матчей", "Винрейт героя сейчас не узнать", "Старт: Tango", "Phase Boots 7 мин (100%)",
                 "Blink Dagger 15 мин (100%)", "1 Battle Hunger, 2 Counter Helix", "+15 Strength (100%)",
                 "dotabuff.com/heroes/axe", "Стиля игры и плана на линию в этих данных нет"):
        assert part in out, part
    assert "Boots of Speed" not in out


def test_build_comes_from_the_current_patch(opendota):
    """16.12 «43% побед у Акса» было долей в про-матчах за три патча, а сборка — смесью старых и новых предметов."""
    old = {"key": "phase_boots", "time": 999}
    fresh = [_match(3, 1) for _ in range(12)]
    opendota["/explorer"] = {"rows": fresh + [_match(3, 1, ts=NOW - 60 * 86400, extra=[old]) for _ in range(50)]}
    assert "патч 7.42a" in (out := dota.lookup("", "Axe")) and "из 12 про-матчей" in out
    opendota["/explorer"] = {"rows": fresh[:4] + [_match(3, 1, ts=NOW - 20 * 86400) for _ in range(9)]}
    assert "патч 7.42, " in (out := dota.lookup("offlane", "Axe")) and "на 7.42a их ещё мало" in out and "из 13" in out
    opendota["/explorer"] = {"rows": [_match(3, 1, ts=NOW - 60 * 86400) for _ in range(50)]}
    assert "может быть устаревшей" in dota.lookup("offlane", "Axe")


def test_build_names_the_role_winrate_from_the_meta_table(opendota, monkeypatch):
    def page(path):
        if path.startswith("/meta"):
            return _row("Axe", 2972, 1343, '"C"', pos=3)
        return httpx.Response(403, request=httpx.Request("GET", dota.SITE + path)).raise_for_status()
    monkeypatch.setattr(dota, "_page", page)
    assert "Винрейт на этой роли: 45.2% в 2972 матчах" in dota.lookup("offlane", "Axe")


def test_rare_upgrade_does_not_hide_the_main_item(opendota):
    """16.12, Doom: Blink берут все, Overwhelming Blink — каждый пятый, и в сборке оставался только он."""
    opendota["/constants/items"]["overwhelming_blink"] = {"dname": "Overwhelming Blink", "cost": 6800, "created": True,
                                                          "components": ["blink", "reaver"]}
    late = {"key": "overwhelming_blink", "time": 2600}
    opendota["/explorer"] = {"rows": [_match(3, 1, extra=[late] if i < 4 else []) for i in range(20)]}
    out = dota.lookup("offlane", "Axe")
    assert "Blink Dagger 15 мин (100%)" in out and "Overwhelming Blink 43 мин (20%)" in out


def test_missing_data_is_left_out(opendota):
    rows = [{**_match(3, None), "skills": s, "buys": []} for s in (None, [99] * 10) for _ in range(8)]
    opendota["/explorer"] = {"rows": rows}
    out = dota.lookup("offlane", "Axe")
    assert "из 16 про-матчей" in out and "Прокачка" not in out and "Предметы" not in out and "Старт" not in out


def test_opendota_refusal_is_short(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(429))
    with pytest.raises(RuntimeError, match=r"^OpenDota сейчас не отвечает \(код 429\)$"):
        dota._api("/explorer", sql="select 1")


def test_pro_matches_pick_the_usual_role_and_name_the_others(opendota):
    assert dota.lookup("", "axe").startswith("Axe, offlane")
    assert dota.lookup("hard support", "Axe").startswith("Axe, hard support, патч 7.42a")
    assert "Есть для ролей: offlane, hard support" in dota.lookup("mid", "Axe")  # один матч — не роль


def test_pro_matches_unknown_hero_and_empty_history(opendota):
    assert "нет" in dota.lookup("mid", "Геральт")
    opendota["/explorer"] = {"rows": []}
    assert "слишком мало" in dota.lookup("", "Nature's Prophet")


def test_meta_stays_an_error_when_the_site_closes_it(opendota):
    with pytest.raises(httpx.HTTPStatusError):
        dota.lookup("mid")
