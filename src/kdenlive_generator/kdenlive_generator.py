import math
import os
import uuid
from typing import Optional

import pandas as pd
import yaml
from lxml import etree
from moviepy.editor import AudioFileClip, VideoFileClip


def _posix_abs_path(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/")


def _sec_to_tc(sec: float, fps: float) -> str:
    if sec < 0:
        sec = 0.0
    frames = int(round(sec * fps))
    sec_q = frames / fps
    h = int(sec_q // 3600)
    m = int((sec_q % 3600) // 60)
    s = int(sec_q % 60)
    ms = int(round((sec_q - int(sec_q)) * 1000.0))
    if ms >= 1000:
        s += 1
        ms -= 1000
    if s >= 60:
        m += 1
        s -= 60
    if m >= 60:
        h += 1
        m -= 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _duration_to_frames(duration_sec: float, fps: float) -> int:
    return int(round(duration_sec * fps))


def _get_next_numeric_id(root: etree._Element, tag: str, prefix: str) -> int:
    best = -1
    for el in root.iter(tag):
        el_id = el.get("id")
        if not el_id or not el_id.startswith(prefix):
            continue
        tail = el_id[len(prefix) :]
        if tail.isdigit():
            best = max(best, int(tail))
    return best + 1


def _find_by_id(root: etree._Element, tag: str, el_id: str) -> Optional[etree._Element]:
    for el in root.iter(tag):
        if el.get("id") == el_id:
            return el
    return None


def _find_sequence_tractor(root: etree._Element) -> etree._Element:
    for tr in root.iter("tractor"):
        for p in tr.findall("property"):
            if p.get("name") == "kdenlive:clipname":
                return tr
    raise RuntimeError("Failed to find sequence tractor in template")


def _set_prop(parent: etree._Element, name: str, text: str) -> None:
    p = etree.SubElement(parent, "property", name=name)
    p.text = text


def _make_chain(
    chain_id: str,
    resource_path: str,
    duration_sec: float,
    fps: float,
    kdenlive_id: int,
    clip_type: int,
    has_video: bool,
    has_audio: bool,
) -> etree._Element:
    out_tc = _sec_to_tc(duration_sec, fps)
    length_frames = _duration_to_frames(duration_sec, fps) + 1
    chain = etree.Element("chain", id=chain_id, out=out_tc)

    _set_prop(chain, "length", str(length_frames))
    _set_prop(chain, "eof", "pause")
    _set_prop(chain, "resource", _posix_abs_path(resource_path))
    _set_prop(chain, "mlt_service", "avformat-novalidate")
    _set_prop(chain, "seekable", "1")

    if has_audio:
        _set_prop(chain, "audio_index", "1" if has_video else "0")
    else:
        _set_prop(chain, "audio_index", "-1")

    if has_video:
        _set_prop(chain, "video_index", "0")
        _set_prop(chain, "vstream", "0")
    else:
        _set_prop(chain, "video_index", "-1")

    if has_audio:
        _set_prop(chain, "astream", "0")

    _set_prop(chain, "kdenlive:folderid", "-1")
    _set_prop(chain, "kdenlive:id", str(kdenlive_id))
    _set_prop(chain, "kdenlive:control_uuid", "{" + str(uuid.uuid4()) + "}")
    _set_prop(chain, "mute_on_pause", "0")
    _set_prop(chain, "kdenlive:clip_type", str(clip_type))

    try:
        _set_prop(chain, "kdenlive:file_size", str(os.path.getsize(resource_path)))
    except OSError:
        _set_prop(chain, "kdenlive:file_size", "0")

    _set_prop(chain, "kdenlive:kextractor", "1")
    _set_prop(chain, "kdenlive:monitorPosition", "0")
    return chain


def _rect_from_transform(scale_pct: float, x: float, y: float, w: int, h: int) -> str:
    sw = w * (float(scale_pct) / 100.0)
    sh = h * (float(scale_pct) / 100.0)
    rx = -((sw - w) / 2.0) + float(x)
    ry = -((sh - h) / 2.0) + float(y)
    return f"{int(round(rx))} {int(round(ry))} {int(round(sw))} {int(round(sh))} 1.000000"


def _clear_children(parent: etree._Element, tag: str) -> None:
    for el in list(parent.findall(tag)):
        parent.remove(el)


def _update_tractor_out(tr: etree._Element, out_tc: str) -> None:
    if "out" in tr.attrib:
        tr.set("out", out_tc)
    for p in tr.findall("property"):
        if p.get("name") == "kdenlive:duration":
            p.text = out_tc


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Input CSV path")
    parser.add_argument("--output", type=str, default=None, help="Output .kdenlive path")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))

    config_path = os.path.join(project_root, "config", "kdenlive_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    project_w = int(config["project"]["width"])
    project_h = int(config["project"]["height"])
    fps = float(config["project"]["fps"])

    transform_cfg = config["effects"]["transform"]
    crop_cfg = config["effects"]["crop"]
    wipe_duration = float(config["effects"]["wipe_duration"])
    audio_fade_out_duration = float(config["effects"].get("audio_fade_out_duration", 2.0))

    csv_path = args.csv or os.path.join(project_root, "kdenlive_scripts", "test_input.csv")
    df = pd.read_csv(csv_path).sort_values("index")
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    videos = df[df["type"] == "video"].to_dict("records")
    audios = df[df["type"] == "audio"].to_dict("records")
    if not videos:
        raise RuntimeError("CSV has no video rows (type=video)")
    if not audios:
        raise RuntimeError("CSV has no audio rows (type=audio)")
    if len(audios) != 1:
        raise RuntimeError("CSV must contain exactly one audio row (type=audio) for BGM")

    video_durations: list[float] = []
    total_video_len = 0.0
    video_clips: list[VideoFileClip] = []
    try:
        for r in videos:
            clip = VideoFileClip(r["path"])
            video_clips.append(clip)
            d = float(clip.duration)
            video_durations.append(d)
            total_video_len += d

        bgm_path = audios[0]["path"]
        bgm_clip = AudioFileClip(bgm_path)
        try:
            bgm_len = float(bgm_clip.duration)
        finally:
            bgm_clip.close()
    finally:
        for c in video_clips:
            c.close()

    template_path = os.path.join(project_root, "kdenlive_scripts", "very_short.kdenlive")
    tree = etree.parse(template_path)
    root = tree.getroot()

    profile = root.find("profile")
    if profile is not None:
        profile.set("width", str(project_w))
        profile.set("height", str(project_h))
        profile.set("frame_rate_num", str(int(round(fps))))
        profile.set("frame_rate_den", "1")
        profile.set("description", f"HD {project_h}p {int(round(fps))} fps")

    for p in root.findall(".//property[@name='kdenlive:docproperties.profile']"):
        if project_w == 1920 and project_h == 1080:
            p.text = f"atsc_1080p_{int(round(fps))}"

    seq_tr = _find_sequence_tractor(root)
    seq_out_tc = _sec_to_tc(total_video_len, fps)

    for tr in root.iter("tractor"):
        _update_tractor_out(tr, seq_out_tc)

    producer0 = _find_by_id(root, "producer", "producer0")
    if producer0 is not None and "out" in producer0.attrib:
        producer0.set("out", seq_out_tc)

    for chain in list(root.findall("chain")):
        root.remove(chain)

    main_bin = _find_by_id(root, "playlist", "main_bin")
    if main_bin is None:
        raise RuntimeError("Failed to find main_bin in template")
    keep_entries = []
    for e in main_bin.findall("entry"):
        prod = e.get("producer", "")
        if prod == seq_tr.get("id"):
            keep_entries.append(e)
    _clear_children(main_bin, "entry")
    for e in keep_entries:
        main_bin.append(e)

    playlist_video = _find_by_id(root, "playlist", "playlist4")
    if playlist_video is None:
        raise RuntimeError("Failed to find video playlist (playlist4) in template")
    _clear_children(playlist_video, "entry")

    playlist_audio = _find_by_id(root, "playlist", "playlist0")
    if playlist_audio is None:
        raise RuntimeError("Failed to find audio playlist (playlist0) in template")
    _clear_children(playlist_audio, "entry")

    playlist_clip_audio = _find_by_id(root, "playlist", "playlist2")
    if playlist_clip_audio is not None:
        _clear_children(playlist_clip_audio, "entry")

    next_filter = _get_next_numeric_id(root, "filter", "filter")
    next_transition = _get_next_numeric_id(root, "transition", "transition")

    def alloc_filter_id() -> str:
        nonlocal next_filter
        fid = f"filter{next_filter}"
        next_filter += 1
        return fid

    def alloc_transition_id() -> str:
        nonlocal next_transition
        tid = f"transition{next_transition}"
        next_transition += 1
        return tid

    max_kid = 0
    for p in root.findall(".//property[@name='kdenlive:id']"):
        try:
            max_kid = max(max_kid, int((p.text or "0").strip()))
        except ValueError:
            pass
    next_kid = max(max_kid + 1, 4)

    bgm_chain_id = "chain0"
    bgm_kid = next_kid
    next_kid += 1
    bgm_chain = _make_chain(
        chain_id=bgm_chain_id,
        resource_path=bgm_path,
        duration_sec=bgm_len,
        fps=fps,
        kdenlive_id=bgm_kid,
        clip_type=1,
        has_video=False,
        has_audio=True,
    )
    root.insert(0, bgm_chain)
    etree.SubElement(main_bin, "entry", producer=bgm_chain_id)

    cumulative = 0.0
    clip_end_times: list[float] = []
    for i, r in enumerate(videos):
        chain_id = f"chain{i + 1}"
        kid = next_kid
        next_kid += 1
        dur = video_durations[i]
        ch = _make_chain(
            chain_id=chain_id,
            resource_path=r["path"],
            duration_sec=dur,
            fps=fps,
            kdenlive_id=kid,
            clip_type=0,
            has_video=True,
            has_audio=True,
        )
        root.insert(0, ch)
        etree.SubElement(main_bin, "entry", producer=chain_id)

        entry = etree.SubElement(
            playlist_video,
            "entry",
            attrib={"in": "00:00:00.000", "out": _sec_to_tc(dur, fps), "producer": chain_id},
        )
        _set_prop(entry, "kdenlive:id", str(kid))
        _set_prop(entry, "kdenlive:activeeffect", "0")

        qt = etree.SubElement(entry, "filter", id=alloc_filter_id())
        _set_prop(qt, "rotate_center", "1")
        _set_prop(qt, "mlt_service", "qtblend")
        _set_prop(qt, "kdenlive_id", "qtblend")
        _set_prop(qt, "compositing", "0")
        _set_prop(qt, "distort", "0")

        t0 = 0.0
        t1 = dur / 2.0
        t2 = dur
        r0 = _rect_from_transform(transform_cfg["start"]["scale"], transform_cfg["start"]["x"], transform_cfg["start"]["y"], project_w, project_h)
        r1 = _rect_from_transform(transform_cfg["middle"]["scale"], transform_cfg["middle"]["x"], transform_cfg["middle"]["y"], project_w, project_h)
        r2 = _rect_from_transform(transform_cfg["end"]["scale"], transform_cfg["end"]["x"], transform_cfg["end"]["y"], project_w, project_h)
        rect = f"{_sec_to_tc(t0, fps)}={r0};{_sec_to_tc(t1, fps)}={r1};{_sec_to_tc(t2, fps)}={r2}"
        _set_prop(qt, "rect", rect)
        rot = f"{_sec_to_tc(t0, fps)}=0;{_sec_to_tc(t1, fps)}=0;{_sec_to_tc(t2, fps)}=0"
        _set_prop(qt, "rotation", rot)
        _set_prop(qt, "kdenlive:collapsed", "0")

        cr = etree.SubElement(entry, "filter", id=alloc_filter_id())
        _set_prop(cr, "mlt_service", "crop")
        _set_prop(cr, "kdenlive_id", "crop")
        _set_prop(cr, "top", "0")
        _set_prop(cr, "left", str(int(crop_cfg["left"])))
        _set_prop(cr, "bottom", "0")
        _set_prop(cr, "right", str(int(crop_cfg["right"])))
        _set_prop(cr, "center", "0")
        _set_prop(cr, "center_bias", "0")
        _set_prop(cr, "use_profile", "1")
        _set_prop(cr, "kdenlive:collapsed", "0")

        if playlist_clip_audio is not None:
            a_entry = etree.SubElement(
                playlist_clip_audio,
                "entry",
                attrib={"in": "00:00:00.000", "out": _sec_to_tc(dur, fps), "producer": chain_id},
            )
            _set_prop(a_entry, "kdenlive:id", str(kid))
            _set_prop(a_entry, "kdenlive:activeeffect", "0")

        cumulative += dur
        clip_end_times.append(cumulative)

    remaining = total_video_len
    while remaining > 0.0:
        seg = min(bgm_len, remaining)
        entry = etree.SubElement(
            playlist_audio,
            "entry",
            attrib={"in": "00:00:00.000", "out": _sec_to_tc(seg, fps), "producer": bgm_chain_id},
        )
        _set_prop(entry, "kdenlive:id", str(bgm_kid))
        _set_prop(entry, "kdenlive:activeeffect", "0")
        remaining -= seg
        if remaining <= 0.0 and audio_fade_out_duration > 0:
            fade_dur = min(audio_fade_out_duration, seg)
            fi = seg - fade_dur
            fo = seg
            flt = etree.SubElement(
                entry,
                "filter",
                id=alloc_filter_id(),
                attrib={"in": _sec_to_tc(fi, fps), "out": _sec_to_tc(fo, fps)},
            )
            _set_prop(flt, "window", "75")
            _set_prop(flt, "max_gain", "20dB")
            _set_prop(flt, "channel_mask", "-1")
            _set_prop(flt, "mlt_service", "volume")
            _set_prop(flt, "kdenlive_id", "fadeout")
            _set_prop(flt, "gain", "1")
            _set_prop(flt, "end", "0")
            _set_prop(flt, "kdenlive:collapsed", "0")

    for tr in list(seq_tr.findall("transition")):
        for p in tr.findall("property"):
            if p.get("name") == "kdenlive_id" and (p.text or "").strip() == "wipe":
                seq_tr.remove(tr)
                break

    wipe_dur = max(0.0, wipe_duration)
    for end_t in clip_end_times:
        if wipe_dur <= 0.0:
            continue
        in_t = max(0.0, end_t - wipe_dur)
        tr = etree.SubElement(
            seq_tr,
            "transition",
            id=alloc_transition_id(),
            attrib={"in": _sec_to_tc(in_t, fps), "out": _sec_to_tc(end_t, fps)},
        )
        _set_prop(tr, "a_track", "0")
        _set_prop(tr, "b_track", "3")
        geom = f"{_sec_to_tc(0.0, fps)}=0% 0% 100% 100% 100%;{_sec_to_tc(wipe_dur, fps)}=0% 0% 100% 100% 0%"
        _set_prop(tr, "geometry", geom)
        _set_prop(tr, "factory", "loader")
        _set_prop(tr, "aligned", "0")
        _set_prop(tr, "progressive", "1")
        _set_prop(tr, "mlt_service", "composite")
        _set_prop(tr, "kdenlive_id", "wipe")
        _set_prop(tr, "luma", "")
        _set_prop(tr, "softness", "0")
        _set_prop(tr, "luma_invert", "0")
        _set_prop(tr, "fill", "1")

    for p in seq_tr.findall("property"):
        if p.get("name") == "kdenlive:sequenceproperties.groups":
            p.text = "[]"

    output_path = args.output or os.path.join(project_root, "kdenlive_scripts", "auto_project.kdenlive")
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)
    tree.write(output_path, encoding="utf-8", xml_declaration=True, pretty_print=True)
    print(output_path)


if __name__ == "__main__":
    main()
