"""Suggest detection models (and each model's slice of the prompt) from a generation prompt.

Two deciders, same output:

* keyword rules — ``auto_mapping.py`` clusters; instant, no dependencies.
* a decision-model server — anything that speaks the Jev / System One wire format
  (``POST /v1/systemone``: a ``state`` plus typed ``questions``, answers come back as
  probabilities), e.g. ``laya-serve`` from forge-neo-decider-lab, Kev, JevK5 or hosted Jev.
  It runs in its own process: those models need newer torch/transformers than Forge's venv.

Standard library only, and no imports from the rest of ``lib_adetailer`` at module level, so
the decider lab can load this file by path and drive it with an in-process model.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

# ---------------------------------------------------------------------------
#  Regions: what a detector finds, in booru terms, and the model files for it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    key: str
    description: str
    models: tuple[str, ...]  # preference order; the first one installed is used

    def pick_model(self, available: Iterable[str]) -> str | None:
        available = set(available)
        return next((m for m in self.models if m in available), None)


# Keys match the auto_mapping cluster names where both exist.
REGIONS: tuple[Region, ...] = (
    Region("face", "a character's face: eyes, mouth, expression", (
        "face_yolov8s.pt", "face_yolov8n.pt", "AnzhcFace.pt", "FacesV1.pt")),
    Region("eyes", "eyes in close detail: iris, pupils, eyelashes, eye color", (
        "Anzhceyes.pt", "PitEyeDetailer-v2-seg.pt")),
    Region("mouth", "mouth in close detail: lips, teeth, tongue, open mouth", (
        "adetailer2dMouth_v10.pt",)),
    Region("hair", "hair and hairstyle", ("HairOnly.pt",)),
    Region("hands", "hands and fingers, things held in hands, hand gestures", (
        "hand_yolov8s.pt", "animehand.pt", "hand_yolov8n.pt")),
    Region("feet", "feet, toes, soles, shoes, footwear", ("adetailerFootYolov8x_v20.pt",)),
    Region("person", "a whole character or person's body", (
        "person_yolov8s-seg.pt", "anime_person.pt", "yolo12l-person-seg-extended.pt")),
    Region("breasts", "breasts, chest, cleavage", ("breasts_seg.pt", "Anzhcbreasts.pt")),
    Region("nipples", "nipples, areola", (
        "nipples_v2_yolov11s-seg.pt", "ntd11_anime_nsfw_segm_v4_nipples.pt")),
    Region("belly", "belly, midriff, navel, stomach", (
        "belly_seg_v2.42_less_groin.pt", "navel_best.pt")),
    Region("armpit", "armpits, arms raised", ("armpit_seg_v1.1.pt",)),
    Region("butt", "buttocks, ass, hips from behind", ("assdetailer-seg.pt",)),
    Region("anus", "anus", ("anus_v4.pt", "ntd11_anime_nsfw_segm_v4_anus.pt")),
    Region("female_genitals", "vulva, pussy, female genitals", (
        "pussy_yolo11s_seg_best.pt", "pussy.pt", "ntd11_anime_nsfw_segm_v4_pussy.pt")),
    Region("pubic_hair", "female pubic hair", ("female_pubic_hair_detector_v1.0.pt",)),
    Region("male_genitals", "penis, testicles, male genitals", (
        "cockAndBallDetection2D_v20.pt", "penis.pt", "ntd11_anime_nsfw_segm_v4_penis.pt")),
    Region("bra", "bra, bikini top, strapless top", ("anime_bra_strapless-seg_v10.pt",)),
    Region("panties", "panties, underwear bottoms", ("womensUnderwear_pantiesSegV3b.pt",)),
    Region("top_clothes", "shirt, top, upper-body clothing", ("female_clothes_top_seg.pt",)),
    Region("clothing", "clothing and outfit in general", ("clothing1.pt",)),
)
REGION_BY_KEY = {r.key: r for r in REGIONS}


def region_for_model(model: str) -> str | None:
    return next((r.key for r in REGIONS if model in r.models), None)


# ---------------------------------------------------------------------------
#  Prompt -> tags
# ---------------------------------------------------------------------------

_LORA_RE = re.compile(r"<[^<>]*>")
_WEIGHT_RE = re.compile(r":\s*-?\d+(?:\.\d+)?\s*(?=[)\]])")
QUALITY_TAGS = {
    "masterpiece", "best quality", "high quality", "amazing quality", "very aesthetic",
    "absurdres", "highres", "newest", "good quality", "normal quality",
}


def split_tags(prompt: str) -> list[str]:
    """Comma-separated tags with LoRA calls, emphasis weights, brackets and quality tags removed.

    ``(small penis, testicles:0.6)`` -> ``small penis``, ``testicles``. Escaped brackets are part
    of the tag: ``poppy \\(league of legends\\)`` -> ``poppy (league of legends)``.
    """
    text = _LORA_RE.sub(",", prompt or "")
    text = text.replace("\\(", "\x00").replace("\\)", "\x01")
    text = _WEIGHT_RE.sub("", text)
    text = re.sub(r"[()\[\]{}]", "", text)
    text = text.replace("\x00", "(").replace("\x01", ")")
    tags, seen = [], set()
    for raw in re.split(r"[,\n]", text):
        tag = " ".join(raw.split())
        key = tag.lower()
        if not tag or key in QUALITY_TAGS or key in seen:
            continue
        seen.add(key)
        tags.append(tag)
    return tags


# ---------------------------------------------------------------------------
#  Deciders
# ---------------------------------------------------------------------------


@dataclass
class Suggestion:
    region: str
    model: str
    score: float
    tags: list[str] = field(default_factory=list)


@dataclass
class Suggestions:
    decider: str
    items: list[Suggestion]
    scores: dict[str, float] = field(default_factory=dict)  # every region asked, not only chosen
    notes: list[str] = field(default_factory=list)


def keyword_suggest(prompt: str, available: Iterable[str]) -> Suggestions:
    """hamdetailer's keyword clusters (auto_mapping.py)."""
    from lib_adetailer.auto_mapping import build_auto_prompts, load_auto_mapping

    available = set(available)
    items, notes = [], []
    for hit in build_auto_prompts(prompt, load_auto_mapping(None)):
        model = hit["model"]
        if model not in available:
            region = REGION_BY_KEY.get(hit["name"])
            model = region.pick_model(available) if region else None
            if not model:
                notes.append(f"{hit['name']}: no installed model")
                continue
        items.append(Suggestion(hit["name"], model, 1.0, split_tags(hit["prompt"])))
    return Suggestions("keyword rules", items, notes=notes)


class SystemOneClient(Protocol):
    label: str

    def run(self, states: list[Any], questions: dict[str, Any]) -> list[dict[str, Any]]: ...


class SystemOneHTTP:
    """POST /v1/systemone, one request per state."""

    def __init__(self, base_url: str, model: str | None = None, api_key: str | None = None,
                 timeout: float = 60):
        self.url = base_url.rstrip("/") + "/v1/systemone"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.label = f"{base_url}" + (f" ({model})" if model else "")

    def run(self, states, questions):
        out = []
        for state in states:
            body: dict[str, Any] = {"state": state, "questions": questions}
            if self.model:
                body["model"] = self.model
            req = urllib.request.Request(
                self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            if self.api_key:
                req.add_header("Authorization", f"Bearer {self.api_key}")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                out.append(json.load(resp))
        return out


class ServerLauncher:
    """Starts a local System One server on demand and stops it when this process exits.

    Only a server this launcher started is ever stopped; one already answering is left alone.
    """

    # Forge's venv must not leak into the server's own environment (e.g. `uv run`).
    _ENV_DROP = ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        atexit.register(self.stop)

    @staticmethod
    def healthy(base_url: str, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=timeout):
                return True
        except urllib.error.HTTPError:  # it answered (e.g. 401 behind an API key): it is up
            return True
        except OSError:
            return False

    def ensure(self, base_url: str, command: str, wait: float = 180) -> bool:
        """Make the server at base_url reachable, running command if needed. True if started now."""
        if self.healthy(base_url):
            return False
        if self.proc is None or self.proc.poll() is not None:
            env = {k: v for k, v in os.environ.items() if k not in self._ENV_DROP}
            if os.name == "nt":
                self.proc = subprocess.Popen(command, env=env,
                                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            else:
                self.proc = subprocess.Popen(shlex.split(command), env=env, start_new_session=True)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if self.healthy(base_url):
                return True
            if self.proc.poll() is not None:
                code, self.proc = self.proc.returncode, None
                raise RuntimeError(f"server command exited with code {code}")
            time.sleep(1)
        raise RuntimeError(f"server not reachable {wait:.0f}s after starting it")

    def stop(self):
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        # Kill the whole tree: a launcher like `uv run` leaves the real server as a child.
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)


launcher = ServerLauncher()


def region_question(region: Region) -> dict[str, Any]:
    """Step-1 question for one region. A fine-tuned checkpoint is trained on exactly this text."""
    return {
        "type": "noul",
        "instructions": "This is a text-to-image prompt (booru tags). Will the generated "
                        f"image clearly show {region.description}?",
    }


def tag_question(chosen: Iterable[Region]) -> dict[str, Any]:
    """Step-2 question: which of the chosen regions (or none) one tag describes."""
    criteria = {r.key: r.description for r in chosen}
    criteria["none"] = "the whole image, character identity, pose, setting, style or quality"
    return {
        "type": "choice",
        "instructions": "Which body part or item does this image tag describe?",
        "criteria": criteria,
    }


class DecisionModelDecider:
    """Two typed-decision steps over a System One client.

    1. Regions: one yes/no question per installed region, in chunks so none is truncated.
    2. Tags: per prompt tag, one choice among the chosen regions plus "none".
    """

    def __init__(self, client: SystemOneClient, threshold: float = 0.5, chunk: int = 6):
        self.client = client
        self.threshold = threshold
        self.chunk = chunk

    def region_scores(self, tags: list[str], regions: list[Region]) -> tuple[dict[str, float], list[str]]:
        state = ", ".join(tags)
        scores, notes = {}, []
        for i in range(0, len(regions), self.chunk):
            group = regions[i:i + self.chunk]
            questions = {r.key: region_question(r) for r in group}
            res = self.client.run([state], questions)[0]
            notes += [f"truncated: {q}" for q in res.get("usage", {}).get("truncated_questions", [])]
            scores.update({k: float(v["noul"]) for k, v in res["answers"].items()})
        return scores, notes

    def assign_tags(self, tags: list[str], chosen: list[Region]) -> dict[str, list[str]]:
        question = {"region": tag_question(chosen)}
        by_region: dict[str, list[str]] = {r.key: [] for r in chosen}
        for tag, res in zip(tags, self.client.run(tags, question)):
            pick = res["answers"]["region"]["choice"]
            if pick in by_region:
                by_region[pick].append(tag)
        return by_region

    def suggest(self, prompt: str, available: Iterable[str]) -> Suggestions:
        available = set(available)
        tags = split_tags(prompt)
        regions = [r for r in REGIONS if r.pick_model(available)]
        if not tags or not regions:
            return Suggestions(self.client.label, [])
        scores, notes = self.region_scores(tags, regions)
        chosen = sorted((r for r in regions if scores[r.key] >= self.threshold),
                        key=lambda r: -scores[r.key])
        by_region = self.assign_tags(tags, chosen) if chosen else {}
        items = [Suggestion(r.key, r.pick_model(available), scores[r.key], by_region[r.key])
                 for r in chosen]
        return Suggestions(self.client.label, items, scores, notes)


# ---------------------------------------------------------------------------
#  Rules: fixed routing on top of either decider
# ---------------------------------------------------------------------------

# A sub-region's crop sits inside its parent's, so the parent pass gets its tags too.
PARENT = {"eyes": "face", "mouth": "face", "hair": "face", "nipples": "breasts",
          "pubic_hair": "female_genitals", "anus": "butt"}
# What the subject looks like: every pass redraws its crop blind, so each one needs these.
_SUBJECT_RE = re.compile(r"^(?:mature (?:female|male)|otoko no ko|old (?:man|woman))$")
# How many people / who is in focus: meaningless inside a crop (and "2girls" invites a second
# face), so these are dropped from every pass, even when the decider picked them.
_COUNT_RE = re.compile(
    r"^(?:\d\+?(?:girl|boy|other)s?|solo|solo focus|male focus|female focus|multiple (?:girls|boys))$")
_HAIR_RE = re.compile(r"\bhair|\bbangs\b|\bponytail|\btwintails|\bbraid|\bahoge\b|\bsidelocks\b")
_NOT_HEAD_HAIR = ("pubic hair", "armpit hair", "body hair", "chest hair", "leg hair", "hairy")
_LORA_CALL_RE = re.compile(r"<(?:lora|lyco):([^:>]+)(?::[^>]*)?>", re.I)

CHARACTER, ARTIST = 4, 1  # Danbooru tag categories


def load_tag_categories(path) -> dict[str, int]:
    """Danbooru tag -> category from tagcomplete's danbooru.csv (tag,category,count,"aliases").

    Keys are lower-case with spaces for underscores. A qualified artist also answers to its bare
    name when that isn't a tag itself (``kokemomo (makesound)`` -> ``kokemomo``), for LoRA names.
    Characters don't: a bare ``mercenary`` is not ``mercenary (zero kara hajimeru …)``, and a
    LoRA wrongly taken for a character lands in the face pass.
    """
    import csv

    cats: dict[str, int] = {}
    bare: dict[str, int] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[1].lstrip("-").isdigit():
                continue
            cat = int(row[1])
            names = [row[0], *(row[3].split(",") if len(row) > 3 and row[3] else [])]
            for n in names:
                key = n.strip().lower().replace("_", " ")
                cats.setdefault(key, cat)
                if cat == ARTIST and key.endswith(")") and " (" in key:
                    bare.setdefault(key.rsplit(" (", 1)[0], cat)
    for k, v in bare.items():
        cats.setdefault(k, v)
    return cats


def tag_category(tag: str, categories: dict[str, int]) -> int | None:
    return categories.get(tag.lower().replace("_", " "))


@dataclass
class LoraInfo:
    name: str
    call: str               # the <lora:...> text as written, weight included
    kind: str               # character / style / concept / unknown
    source: str             # how kind was decided
    triggers: list[str] = field(default_factory=list)


class LoraCatalog:
    """Says which LoRAs are character LoRAs, from what is known about each file.

    In order: the face/skip override lists (name fragments); Civitai tags in StabilityMatrix's
    ``<name>.cm-info.json``; the LoRA name looked up in Danbooru (a character name -> character,
    an artist -> style). Anything else is unknown, and unknown LoRAs stay out of the face pass.
    Trigger words come from ``cm-info`` TrainedWords or the A1111 ``<name>.json`` activation text.
    """

    def __init__(self, dirs: Iterable = (), categories: dict[str, int] | None = None,
                 face: Iterable[str] = (), skip: Iterable[str] = ()):
        from pathlib import Path

        self.categories = categories or {}
        self.face = [f.strip().lower() for f in face if f.strip()]
        self.skip = [f.strip().lower() for f in skip if f.strip()]
        self.files: dict[str, Any] = {}
        for d in dirs:
            if d and Path(d).is_dir():
                for p in Path(d).rglob("*.safetensors"):
                    self.files.setdefault(p.stem.lower(), p)

    def classify(self, name: str, call: str = "") -> LoraInfo:
        low = name.lower()
        info = LoraInfo(name, call or f"<lora:{name}>", "unknown", "nothing known")
        path = self.files.get(low)
        if path is not None:
            info.triggers = self._triggers(path)
        if any(f in low for f in self.skip):
            info.kind, info.source = "skip", "skip list"
        elif any(f in low for f in self.face):
            info.kind, info.source = "character", "face list"
        elif (kind := self._civitai_kind(path)) is not None:
            info.kind, info.source = kind, "Civitai tags"
        elif (cat := self._danbooru_name(low)) is not None:
            info.kind = "character" if cat == CHARACTER else "style"
            info.source = "Danbooru " + ("character" if cat == CHARACTER else "artist")
        return info

    @staticmethod
    def _read_json(path) -> dict:
        try:
            return json.loads(path.read_text("utf-8-sig"))
        except (OSError, ValueError):
            return {}

    def _civitai_kind(self, path) -> str | None:
        if path is None:
            return None
        tags = [str(t).lower() for t in self._read_json(path.with_name(path.stem + ".cm-info.json")).get("Tags") or []]
        return next((k for k in ("character", "concept", "style") if k in tags), None)

    def _triggers(self, path) -> list[str]:
        words = self._read_json(path.with_name(path.stem + ".cm-info.json")).get("TrainedWords") or []
        words += [self._read_json(path.with_name(path.stem + ".json")).get("activation text") or ""]
        return [t for w in words for t in split_tags(str(w))]

    # Base-model and packaging words in LoRA file names; "illustrious" is also a Danbooru character.
    _NAME_NOISE = {"illustrious", "illustriousxl", "illu", "illuxl", "ilxl", "il", "xl", "sdxl", "sd15",
                   "pony", "ponyxl", "noob", "noobai", "nai", "naixl", "anima", "lora", "locon", "lyco",
                   "lycoris", "dora", "loha", "lokr", "v", "ver", "version", "final", "epoch"}

    def _danbooru_name(self, low: str) -> int | None:
        """Longest run of name tokens that is a Danbooru character or artist (5+ characters).

        Two-token runs are also tried reversed: Japanese names come in either order.
        """
        tokens = [t for t in re.split(r"[^a-z0-9]+", low)
                  if t and t not in self._NAME_NOISE and not re.fullmatch(r"v?\d+[a-z]?\d*|e\d+", t)]
        for size in range(len(tokens), 0, -1):
            for i in range(len(tokens) - size + 1):
                run = tokens[i:i + size]
                for span in {" ".join(run), " ".join(reversed(run)) if size == 2 else " ".join(run)}:
                    if len(span) >= 5 and self.categories.get(span) in (CHARACTER, ARTIST):
                        return self.categories[span]
        return None


def apply_rules(result: Suggestions, prompt: str, available: Iterable[str],
                categories: dict[str, int] | None = None, loras: LoraCatalog | None = None) -> Suggestions:
    """Fixed routing on top of a decider's suggestions:

    * a suggested sub-region pulls in its parent (eyes -> face), and the parent pass gets the
      sub-region's tags; hair tags go to the face pass;
    * appearance tags (mature female, otoko no ko, …) and Danbooru artist tags go to every pass;
      count/focus tags (1girl, 2girls, solo, …) are removed from every pass;
    * Danbooru character tags, character LoRAs and those LoRAs' trigger words go to the face pass.
      Other LoRAs (style, concept, unknown) go nowhere.
    """
    categories = categories or {}
    available = set(available)
    items = {s.region: Suggestion(s.region, s.model, s.score, list(s.tags)) for s in result.items}
    notes = list(result.notes)

    for child, parent in PARENT.items():
        if child in items and parent not in items:
            model = REGION_BY_KEY[parent].pick_model(available)
            if model:
                items[parent] = Suggestion(parent, model, items[child].score, [])
                notes.append(f"{parent}: added because {child} was suggested")

    tags = split_tags(prompt)
    every = [t for t in tags if _SUBJECT_RE.match(t.lower()) or tag_category(t, categories) == ARTIST]
    face = [t for t in tags if tag_category(t, categories) == CHARACTER]
    face += [t for t in tags if _HAIR_RE.search(t.lower()) and not any(n in t.lower() for n in _NOT_HEAD_HAIR)]
    lora_calls: list[str] = []
    if loras is not None:
        for m in _LORA_CALL_RE.finditer(prompt or ""):
            info = loras.classify(m.group(1).strip(), m.group(0))
            notes.append(f"LoRA {info.name}: {info.kind} ({info.source})"
                         + (" → face pass" if info.kind == "character" else " → left out"))
            if info.kind == "character":
                lora_calls.append(info.call)
                trig = {t.lower() for t in info.triggers}
                face += [t for t in tags if t.lower() in trig]

    def add(region: str, new: Iterable[str], front: bool = False):
        s = items.get(region)
        if s is None:
            return
        new = [t for t in new if t not in s.tags]
        s.tags = [*new, *s.tags] if front else [*s.tags, *new]

    for child, parent in PARENT.items():
        if child in items:
            add(parent, items[child].tags)
    add("face", list(dict.fromkeys(face)), front=True)
    add("face", lora_calls, front=True)
    for region in items:
        add(region, every, front=True)
        items[region].tags = [t for t in items[region].tags if not _COUNT_RE.match(t.lower())]

    ordered = [items[s.region] for s in result.items] + [s for k, s in items.items()
                                                          if k not in {x.region for x in result.items}]
    return Suggestions(result.decider, ordered, result.scores, notes)


# ---------------------------------------------------------------------------
#  Passes -> prompts
# ---------------------------------------------------------------------------


def prompts_for_passes(passes: list[dict], labels: list[str], suggestions: list[dict]) -> list[str]:
    """Prompt per pass: the suggested tags of every region its detections came from.

    ``labels`` are the detection model names (detection_state["labels"]); ``suggestions``
    are Suggestion dicts. A pass whose models were not suggested gets "".
    """
    tags_by_model: dict[str, list[str]] = {}
    for s in suggestions:
        # a detector picked by hand for the same region still gets the region's tags
        region = REGION_BY_KEY.get(s["region"])
        for m in {s["model"], *(region.models if region else ())}:
            tags_by_model.setdefault(m, []).extend(s["tags"])
    out = []
    for p in passes:
        tags: list[str] = []
        for i in p.get("det_indices", []):
            for t in tags_by_model.get(labels[i], []) if i < len(labels) else []:
                if t not in tags:
                    tags.append(t)
        out.append(", ".join(tags))
    return out
