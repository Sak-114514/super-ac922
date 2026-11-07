"""Small typed-plan compiler for an optional one-call H3 director."""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable


PLAN_SCHEMA = "h3-director-plan-v1"
REF_MODE = "reference-video"
TEXT_MODE = "text-video"
REF_SECTIONS = ("subject_definitions", "summary", "retention_analysis",
                "detailed_description", "overall_soundscape", "non_diegetic_music")
TEXT_SECTIONS = ("integrated_multimodal_description", "overall_soundscape",
                 "non_diegetic_music")
RETENTION = {"fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference"}
_H3_LABEL = re.compile(r"<(?:Picture|Subject|Video|Audio)\s*\d+>", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"\{[^{}]+\}")
_FORMAT_TAG = re.compile(r"(?im)^(?:" + "|".join(sorted(set(REF_SECTIONS + TEXT_SECTIONS))) + r")\s*:")
_PLAN_FIELDS = {"schema", "summary", "references", "subjects", "shots", "text_elements",
                "dialogue", "soundscape", "music", "locked_text"}


class DirectorPlanError(ValueError):
    """A plan cannot be compiled without inventing or dropping information."""


def _object(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise DirectorPlanError(f"{name} must be an object")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DirectorPlanError(f"{name} must be a nonempty string")
    return value.strip()


def _safe_prose(value: Any, name: str) -> str:
    content = _text(value, name)
    if _PLACEHOLDER.search(content):
        raise DirectorPlanError(f"{name} has an unresolved placeholder")
    if _H3_LABEL.search(content):
        raise DirectorPlanError(f"{name} contains a reference label reserved for the compiler")
    if _FORMAT_TAG.search(content) or re.search(r"\[Shot\s+\d+\]|</?d>", content, re.IGNORECASE):
        raise DirectorPlanError(f"{name} contains formatting reserved for the compiler")
    return content


def _frame(value: Any, name: str, frames: int) -> int:
    if type(value) is not int or not 0 <= value <= frames:
        raise DirectorPlanError(f"{name} must be an integer frame within [0, {frames}]")
    return value


def _timecode(frame: int, fps: int) -> str:
    millis = (frame * 1000 + fps // 2) // fps
    return f"{millis // 60000:02d}:{millis // 1000 % 60:02d}.{millis % 1000:03d}"


def _quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _compile_plan(plan: dict, *, mode: str, frames: int, fps: int,
                  references: list[dict], locked_text: list[dict] | None = None) -> str:
    _object(plan, "plan")
    if plan.get("schema") != PLAN_SCHEMA:
        raise DirectorPlanError(f"plan schema must be {PLAN_SCHEMA}")
    unknown = set(plan) - _PLAN_FIELDS
    if unknown:
        raise DirectorPlanError(f"unsupported plan fields: {', '.join(sorted(unknown))}")
    if (mode not in (REF_MODE, TEXT_MODE) or type(frames) is not int
            or type(fps) is not int or frames <= 0 or fps <= 0):
        raise DirectorPlanError("unsupported mode, frame count, or frame rate")
    if not isinstance(references, list):
        raise DirectorPlanError("references must be an ordered list")
    for order, item in enumerate(references):
        if not isinstance(item, dict) or item.get("order", order) != order:
            raise DirectorPlanError("references must retain their zero-based upload order")
    if mode == TEXT_MODE and references:
        raise DirectorPlanError("text-video mode cannot consume reference images")
    if mode == REF_MODE and not references:
        raise DirectorPlanError("reference-video mode requires an ordered image reference")

    summary = _safe_prose(plan.get("summary"), "summary")
    scene_sound = _safe_prose(plan.get("soundscape", "N/A"), "soundscape")
    music = _safe_prose(plan.get("music", "N/A"), "music")
    references_in = plan.get("references", [])
    subjects_in = plan.get("subjects", [])
    shots_in = plan.get("shots", [])
    text_in = plan.get("text_elements", [])
    if not all(isinstance(value, list) for value in
               (references_in, subjects_in, shots_in, text_in)):
        raise DirectorPlanError("references, subjects, shots and text_elements must be arrays")
    if mode == REF_MODE and len(references_in) != len(references):
        raise DirectorPlanError("the director plan must bind every uploaded reference exactly once")
    if mode == TEXT_MODE and (references_in or any(
            isinstance(subject, dict) and subject.get("asset_order") is not None
            for subject in subjects_in)):
        raise DirectorPlanError("text-video mode cannot bind image references")

    picture_by_order: dict[int, dict] = {}
    for order, raw in enumerate(references_in):
        item = _object(raw, f"references[{order}]")
        ref_order = item.get("asset_order")
        if type(ref_order) is not int or not 0 <= ref_order < len(references) or ref_order in picture_by_order:
            raise DirectorPlanError("reference asset_order must bind each uploaded image exactly once")
        source = references[ref_order]
        if item.get("asset_id") != source.get("asset_id"):
            raise DirectorPlanError(f"reference {ref_order} asset_id does not match the ordered upload")
        if item.get("role") != source.get("role"):
            raise DirectorPlanError(f"reference {ref_order} role does not match the ordered upload")
        retention = item.get("retention")
        if not isinstance(retention, str) or retention not in RETENTION:
            raise DirectorPlanError(f"reference {ref_order} has an unsupported retention value")
        picture_by_order[ref_order] = {
            "role": _safe_prose(item.get("use"), f"references[{order}].use"),
            "description": _safe_prose(item.get("description"), f"references[{order}].description"),
            "retention": retention,
        }

    subject_by_id: dict[str, dict] = {}
    for index, raw in enumerate(subjects_in):
        item = _object(raw, f"subjects[{index}]")
        subject_id = _text(item.get("id"), f"subjects[{index}].id")
        if subject_id in subject_by_id:
            raise DirectorPlanError(f"duplicate subject id {subject_id!r}")
        retention = item.get("retention")
        if not isinstance(retention, str) or retention not in RETENTION:
            raise DirectorPlanError(f"subject {subject_id!r} has an unsupported retention value")
        orders = item.get("asset_orders", [])
        if (not isinstance(orders, list) or any(type(order) is not int for order in orders)
                or len(set(orders)) != len(orders)
                or any(order not in picture_by_order for order in orders)):
            raise DirectorPlanError(f"subject {subject_id!r} refers to an undefined reference")
        preserve = item.get("preserve", [])
        if not isinstance(preserve, list):
            raise DirectorPlanError(f"subject {subject_id!r} preserve must be an array")
        subject_by_id[subject_id] = {
            "id": subject_id,
            "label": f"<Subject {index + 1}>",
            "description": _safe_prose(item.get("description"), f"subjects[{index}].description"),
            "preserve": [_safe_prose(x, f"subjects[{index}].preserve") for x in preserve],
            "retention": retention,
            "orders": orders,
        }

    if mode == REF_MODE and not subject_by_id:
        raise DirectorPlanError("reference-video mode needs at least one defined subject")
    if set(picture_by_order) != {order for subject in subject_by_id.values() for order in subject["orders"]}:
        raise DirectorPlanError("each uploaded reference needs a subject binding")

    locked_text = plan.get("locked_text", []) if locked_text is None else locked_text
    if not isinstance(locked_text, list):
        raise DirectorPlanError("locked_text must be an array")
    locks = {}
    for index, item in enumerate(locked_text):
        item = _object(item, f"locked_text[{index}]")
        identifier, literal = item.get("id"), item.get("text")
        if (not isinstance(identifier, str) or not identifier or identifier in locks
                or not isinstance(literal, str) or not literal.strip()):
            raise DirectorPlanError(f"locked_text[{index}] needs a unique id and literal text")
        locks[identifier] = literal

    text_by_id: dict[str, dict] = {}
    for index, raw in enumerate(text_in):
        item = _object(raw, f"text_elements[{index}]")
        text_id = _text(item.get("id"), f"text_elements[{index}].id")
        if text_id in text_by_id:
            raise DirectorPlanError(f"duplicate text id {text_id!r}")
        start = _frame(item.get("start_frame"), f"text {text_id} start_frame", frames)
        end = _frame(item.get("end_frame"), f"text {text_id} end_frame", frames)
        if end <= start:
            raise DirectorPlanError(f"text {text_id!r} has an empty frame interval")
        literal = item.get("text")
        if not isinstance(literal, str) or not literal.strip():
            raise DirectorPlanError(f"text_elements[{index}].text must be nonempty literal text")
        if text_id in locks and literal != locks[text_id]:
            raise DirectorPlanError(f"locked text {text_id!r} was changed by the director")
        text_by_id[text_id] = {
            "text": literal,
            "placement": _safe_prose(item.get("placement"), f"text_elements[{index}].placement"),
            "start": start, "end": end,
        }

    dialogue_in = plan.get("dialogue", [])
    if not isinstance(dialogue_in, list):
        raise DirectorPlanError("dialogue must be an array")
    dialogue_by_shot: list[list[dict]] = []
    for index, raw in enumerate(dialogue_in):
        item = _object(raw, f"dialogue[{index}]")
        speaker = item.get("subject_id")
        if not isinstance(speaker, str) or speaker not in subject_by_id:
            raise DirectorPlanError(f"dialogue[{index}] refers to an undefined speaker")
        start = _frame(item.get("start_frame"), f"dialogue[{index}].start_frame", frames)
        end = _frame(item.get("end_frame"), f"dialogue[{index}].end_frame", frames)
        if end <= start:
            raise DirectorPlanError(f"dialogue[{index}] has an empty frame interval")
        language = _text(item.get("language"), f"dialogue[{index}].language")
        if not re.fullmatch(r"[A-Za-z][A-Za-z ()-]{0,39}", language):
            raise DirectorPlanError("dialogue language must be an English language label")
        line = item.get("line")
        if (not isinstance(line, str) or not line.strip() or "[" in line or "]" in line
                or "<d>" in line or "</d>" in line):
            raise DirectorPlanError("dialogue must not supply H3 language or speaker markup")
        speech = {"subject_id": speaker, "start": start, "end": end,
                  "language": language, "line": line,
                  "delivery": _safe_prose(item.get("delivery", ""), f"dialogue[{index}].delivery")
                              if item.get("delivery") else ""}
        dialogue_by_shot.append(speech)

    if not shots_in:
        raise DirectorPlanError("at least one shot is required")
    shots: list[dict] = []
    cursor = 0
    for index, raw in enumerate(shots_in):
        item = _object(raw, f"shots[{index}]")
        start = _frame(item.get("start_frame"), f"shots[{index}].start_frame", frames)
        end = _frame(item.get("end_frame"), f"shots[{index}].end_frame", frames)
        if start != cursor or end <= start:
            raise DirectorPlanError("shots must cover the frame range in order without gaps or overlaps")
        ids = item.get("subject_ids", [])
        if not isinstance(ids, list) or any(not isinstance(x, str) or x not in subject_by_id for x in ids):
            raise DirectorPlanError(f"shots[{index}] refers to an undefined subject")
        text_ids = item.get("text_ids", [])
        if not isinstance(text_ids, list) or any(not isinstance(x, str) or x not in text_by_id for x in text_ids):
            raise DirectorPlanError(f"shots[{index}] refers to undefined locked text")
        for text_id in text_ids:
            text = text_by_id[text_id]
            if max(start, text["start"]) >= min(end, text["end"]):
                raise DirectorPlanError(f"shot {index + 1} declares invisible text {text_id!r}")
        description = _safe_prose(item.get("description"), f"shots[{index}].description")
        beats = []
        previous_beat_end = start
        beat_rows = item.get("beats", [])
        if not isinstance(beat_rows, list):
            raise DirectorPlanError(f"shots[{index}].beats must be an array")
        for beat_index, beat_raw in enumerate(beat_rows):
            beat = _object(beat_raw, f"shots[{index}].beats[{beat_index}]")
            beat_start = _frame(beat.get("start_frame"), "beat start_frame", frames)
            beat_end = _frame(beat.get("end_frame"), "beat end_frame", frames)
            if beat_start < start or beat_end > end or beat_start < previous_beat_end or beat_end <= beat_start:
                raise DirectorPlanError(f"shot {index + 1} has an unordered or out-of-shot beat")
            action = _safe_prose(beat.get("action"), "beat action")
            beats.append((beat_start, beat_end, action))
            previous_beat_end = beat_end
        shots.append({"start": start, "end": end, "description": description,
                      "subjects": ids, "text_ids": text_ids, "beats": beats,
                      "dialogue": []})
        cursor = end
    if cursor != frames:
        raise DirectorPlanError("shots must end at the requested frame count")
    if set(text_by_id) != set(locks):
        raise DirectorPlanError("director output must include exactly the supplied locked text IDs")

    speaker_ids = {}
    for dialogue in sorted(dialogue_by_shot, key=lambda row: row["start"]):
        owners = [shot for shot in shots
                  if shot["start"] <= dialogue["start"] < dialogue["end"] <= shot["end"]]
        if len(owners) != 1 or dialogue["subject_id"] not in owners[0]["subjects"]:
            raise DirectorPlanError("each dialogue line must fit one shot with its speaking subject")
        dialogue["speaker_number"] = speaker_ids.setdefault(dialogue["subject_id"], len(speaker_ids) + 1)
        owners[0]["dialogue"].append(dialogue)
    for shot in shots:
        for text_id, text in text_by_id.items():
            overlaps = max(shot["start"], text["start"]) < min(shot["end"], text["end"])
            if overlaps != (text_id in shot["text_ids"]):
                raise DirectorPlanError(f"shot text references do not cover locked text {text_id!r} exactly when visible")

    for ref_order, item in picture_by_order.items():
        label = f"<Picture {ref_order + 1}>"
        if label in summary or any(label in shot["description"] for shot in shots):
            raise DirectorPlanError("reference tags are generated from asset order; remove hand-written tags")

    def rendered_shot(index: int, shot: dict) -> str:
        initial = f"{summary} {shot['description']}" if mode == TEXT_MODE else shot["description"]
        opening = f"[Shot 1] {initial}" if index == 0 else (
            f"[Shot {index + 1}] At {_timecode(shot['start'], fps)}, {shot['description']}")
        if shot["subjects"]:
            labels = []
            for subject_id in shot["subjects"]:
                subject = subject_by_id[subject_id]
                picture = "".join(f" from <Picture {order + 1}>" for order in subject["orders"])
                labels.append(subject["label"] + picture if mode == REF_MODE else subject["description"])
            labels = ", ".join(labels)
            opening += f" The visible subjects are {labels}."
        for beat_start, beat_end, action in shot["beats"]:
            opening += f" From {_timecode(beat_start, fps)} until {_timecode(beat_end, fps)}, {action}"
        visible = []
        for text_id in shot["text_ids"]:
            text = text_by_id[text_id]
            lo, hi = max(text["start"], shot["start"]), min(text["end"], shot["end"])
            visible.append(f"{_quote(text['text'])} appears at {text['placement']} from {_timecode(lo, fps)} until {_timecode(hi, fps)}")
        if visible:
            opening += " Locked visible text: " + "; ".join(visible) + "."
        for dialogue in shot["dialogue"]:
            subject = subject_by_id[dialogue["subject_id"]]
            speaker = subject["label"] if mode == REF_MODE else subject["description"]
            delivered = f" {dialogue['delivery']}" if dialogue["delivery"] else ""
            opening += (f" At {_timecode(dialogue['start'], fps)}, {speaker} (S{dialogue['speaker_number']}){delivered} says "
                        f"<d>[{dialogue['language']}] {dialogue['line']}</d>")
        return opening

    if mode == REF_MODE:
        prefix = f"[reference generation] The target video lasts {frames / fps:.2f} seconds at {fps} fps. {summary}"
        sections = ["subject_definitions:"]
        for subject in subject_by_id.values():
            picture_sources = "".join(f" from <Picture {order + 1}>" for order in subject["orders"])
            preserve = " ".join(subject["preserve"])
            line = f"{subject['label']} is {subject['description']}{picture_sources}."
            for order in subject["orders"]:
                source = picture_by_order[order]
                line += f" <Picture {order + 1}> supplies {source['role']}. {source['description']}."
            if preserve:
                line += f" Preserve {preserve}."
            sections.append(line)
        sections.extend(("", "summary:", prefix, "", "retention_analysis:"))
        for subject in subject_by_id.values():
            appearances = [f"[Shot {i + 1}]" for i, shot in enumerate(shots)
                           if subject["id"] in shot["subjects"]]
            if appearances:
                detail = "; ".join(subject["preserve"]) or subject["description"]
                sections.append(f"{subject['label']} (appears in {', '.join(appearances)}): "
                                f"{subject['retention']} - {detail}")
        for item in text_by_id.values():
            sections.append(f"Locked text {_quote(item['text'])} is an exact inscription; preserve every character and punctuation mark in order.")
        sections.extend(("", "detailed_description:"))
        sections.extend(rendered_shot(index, shot) for index, shot in enumerate(shots))
    else:
        description = [rendered_shot(index, shot) for index, shot in enumerate(shots)]
        sections = ["integrated_multimodal_description:", " ".join(description)]

    if text_by_id:
        sections.append("Visible text is exactly " + ", ".join(_quote(row["text"]) for row in text_by_id.values())
                        + ". Preserve every character and punctuation mark.")

    sections.extend(("", "overall_soundscape:", scene_sound,
                     "", "non_diegetic_music:", music))
    return "\n".join(sections).rstrip() + "\n"


def compile_plan(plan: dict, *, mode: str, frames: int, fps: int,
                 references: list[dict], locked_text: list[dict] | None = None) -> str:
    """Render a validated typed plan into native H3 prompt text."""
    return _compile_plan(plan, mode=mode, frames=frames, fps=fps, references=references,
                         locked_text=locked_text)


def plan_once(provider: Callable[[str, dict], dict], brief: str,
              context: dict) -> dict:
    """Request one structured plan, then validate it before any H3 work starts."""
    brief = _text(brief, "brief")
    _object(context, "director context")
    for key in ("mode", "frames", "fps", "references"):
        if key not in context:
            raise DirectorPlanError(f"director context is missing {key}")
    trusted_context = copy.deepcopy(context)
    provider_context = copy.deepcopy(trusted_context)
    trusted_locks = trusted_context.get("locked_text", [])
    provider_context["locked_text"] = copy.deepcopy(trusted_locks)
    provider_context["response_schema"] = PLAN_SCHEMA
    provider_context["response_fields"] = sorted(_PLAN_FIELDS)
    result = provider(brief, provider_context)
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError as exc:
            raise DirectorPlanError("director returned invalid plan JSON") from exc
    plan = copy.deepcopy(_object(result, "director plan"))
    plan["locked_text"] = trusted_locks
    prompt = compile_plan(plan, mode=trusted_context["mode"], frames=trusted_context["frames"],
                          fps=trusted_context["fps"], references=trusted_context["references"],
                          locked_text=trusted_locks)
    return {"plan": plan, "prompt": prompt, "director_calls": 1, "fallback": False}
