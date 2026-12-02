#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""采集 Video2Motion 真实界面与操作，生成截图、连续录屏帧，并用 ffmpeg 编码视频 / GIF。

所有画面都来自真实运行的 Flask 页面（http://127.0.0.1:8000）：
  - 示例视频、3D 动作、BIP 均取自 static/demo/ 的真实素材；
  - 交互通过 Playwright 驱动系统 Edge 完成，不跑 GPU 推理、不启动 3ds Max / Blender；
  - 同时用 CDP Page.startScreencast 录制连续屏幕帧。

用法：
    .venv/Scripts/python.exe docs/showcase/capture_showcase.py
    .venv/Scripts/python.exe docs/showcase/capture_showcase.py --skip-capture   # 仅重新编码
    .venv/Scripts/python.exe docs/showcase/capture_showcase.py --skip-encode    # 仅采集
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
FFMPEG = ROOT / "video2motion" / "tools" / "bin" / "ffmpeg.exe"
OUT = ROOT / "docs" / "showcase"
WORK = OUT / "_work"
SCREENS = OUT / "assets" / "screens"
FRAMES = WORK / "frames"
GIFWORK = WORK / "gif"
VIDEOS = OUT / "assets" / "video"
GIFS = OUT / "assets" / "gif"
PORT = "8000"
BASE = f"http://127.0.0.1:{PORT}"

VIEWER_READY = """() => {
    const v = window.__viewer;
    const vid = document.getElementById('uploadPreview');
    return !!(v && v.state && v.state.ready && !v.state.loading &&
              !v.state.error && v.model && vid && vid.readyState >= 2);
}"""


def log(msg: str) -> None:
    print(f"[showcase] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dirs() -> None:
    for d in (SCREENS, FRAMES, GIFWORK, VIDEOS, GIFS, WORK):
        d.mkdir(parents=True, exist_ok=True)
    for d in (FRAMES, GIFWORK):
        for f in d.glob("*"):
            if f.is_file():
                f.unlink()
            elif f.is_dir():
                for sub in f.glob("*"):
                    sub.unlink()
                f.rmdir()
    for p in SCREENS.glob("*.png"):
        p.unlink()


def start_server():
    logf = (WORK / "server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(PY), "app.py", PORT], cwd=str(ROOT),
        stdout=logf, stderr=subprocess.STDOUT,
    )
    for _ in range(150):
        try:
            with urllib.request.urlopen(BASE + "/api/version", timeout=1) as r:
                if r.status == 200:
                    log("Flask 服务已就绪")
                    return proc, logf
        except Exception:
            pass
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("Flask 服务启动失败，请查看 docs/showcase/_work/server.log")


def wait_viewer(page, timeout: int = 45000) -> None:
    page.wait_for_function(VIEWER_READY, timeout=timeout)
    page.wait_for_timeout(500)


def step(page, t0, manifest, name, caption, duration, note) -> None:
    page.wait_for_timeout(1800)
    clean = SCREENS / f"{name}.png"
    # 不再往页面注入字幕：连续录屏会把它一起录进去，造成和烧录字幕重复
    page.screenshot(path=str(clean))
    manifest.append({
        "step": name, "caption": caption, "duration": duration, "note": note,
        "time": round(time.monotonic() - t0, 2),
        "sha256": sha256(clean),
    })
    log(f"截图 {name}.png  ({note})")


def box_of(page, selector: str) -> dict:
    b = page.locator(selector).bounding_box()
    return {"x": round(b["x"]), "y": round(b["y"]),
            "w": round(b["width"]), "h": round(b["height"])}


def play_video(page) -> None:
    page.evaluate("""() => {
        const v = document.getElementById('uploadPreview');
        v.currentTime = 0;
        v.play().catch(() => {});
    }""")
    page.wait_for_timeout(700)


def pause_video(page) -> None:
    page.evaluate("() => document.getElementById('uploadPreview').pause()")


def open_demo_panel(page) -> None:
    if not page.evaluate("() => document.getElementById('demoPopover').classList.contains('open')"):
        page.click("#demoToggle")
        page.wait_for_timeout(250)


def select_demo(page, index: int, name: str) -> None:
    open_demo_panel(page)
    page.click(f"#demoBtn{index}")
    page.wait_for_function(
        "(n) => document.getElementById('fileInfoText').textContent.includes(n)",
        arg=name, timeout=30000,
    )
    wait_viewer(page)


def capture() -> None:
    ensure_dirs()
    proc, logf = start_server()
    manifest: list[dict] = []
    timestamps: list[tuple[float, str]] = []
    windows: dict[str, list[float]] = {}
    regions: dict[str, dict] = {}
    frame_count = 0
    t0 = time.monotonic()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="msedge", headless=True,
                args=[
                    "--autoplay-policy=no-user-gesture-required",
                    "--disable-features=Translate",
                ],
            )
            ctx = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=1, accept_downloads=True,
            )
            page = ctx.new_page()

            # 连续录屏：CDP screencast
            cdp = ctx.new_cdp_session(page)
            cdp.send("Page.enable")

            def on_frame(frame):
                nonlocal frame_count
                try:
                    cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]})
                    frame_count += 1
                    name = f"f_{frame_count:06d}.jpg"
                    (FRAMES / name).write_bytes(base64.b64decode(frame["data"]))
                    timestamps.append((time.monotonic(), name))
                except Exception as exc:  # 单帧失败不应中断采集
                    log(f"录屏帧异常: {exc}")

            cdp.on("Page.screencastFrame", on_frame)
            cdp.send("Page.startScreencast", {
                "format": "jpeg", "quality": 68,
                "maxWidth": 1280, "maxHeight": 720, "everyNthFrame": 2,
            })
            log("CDP 连续录屏已开始")

            try:
                # ---- 1 首屏 ----
                page.goto(BASE, wait_until="domcontentloaded")
                wait_viewer(page)
                step(page, t0, manifest, "01_home",
                     "Video2Motion  ·  上传人体动作视频，重建 3D 动作并导出 3ds Max BIP",
                     6, "打开首页，示例视频与 3D 预览已同步加载")

                # ---- 2 示例面板 ----
                page.click("#demoToggle")
                page.wait_for_timeout(400)
                step(page, t0, manifest, "02_demo_panel",
                     "点击「示例视频」快速预览：三组真实视频转动作结果",
                     5, "展开示例面板")

                # ---- 3 示例一 ----
                select_demo(page, 0, "last_year_summer_30")
                regions["demo1"] = box_of(page, ".top-grid")
                play_video(page)
                w0 = time.monotonic()
                page.wait_for_timeout(8000)
                windows["demo1"] = [w0, time.monotonic()]
                pause_video(page)
                step(page, t0, manifest, "03_demo1",
                     "示例一 · 去年夏天：左侧原视频，右侧 3D 人体动作逐帧同步播放",
                     7, "示例一视频与 3D 动作对照")

                # ---- 4 示例二 ----
                select_demo(page, 1, "man_dance_30")
                regions["demo2"] = box_of(page, ".top-grid")
                play_video(page)
                w0 = time.monotonic()
                page.wait_for_timeout(8000)
                windows["demo2"] = [w0, time.monotonic()]
                pause_video(page)
                step(page, t0, manifest, "04_demo2",
                     "示例二 · 男子舞蹈：舞蹈动作的 3D 重建结果",
                     7, "切换到男子舞蹈示例")

                # ---- 5 示例三 ----
                select_demo(page, 2, "women_dance_30")
                regions["demo3"] = box_of(page, ".top-grid")
                play_video(page)
                w0 = time.monotonic()
                page.wait_for_timeout(8000)
                windows["demo3"] = [w0, time.monotonic()]
                pause_video(page)
                step(page, t0, manifest, "05_demo3",
                     "示例三 · 女子舞蹈：切换到不同人物与动作",
                     7, "切换到女子舞蹈示例")

                # ---- 6 预设视角 ----
                for view in ("front", "back", "left", "right", "top"):
                    page.click(f'[data-view="{view}"]')
                    page.wait_for_timeout(800)
                step(page, t0, manifest, "06_views",
                     "3D 视角：正面 / 背面 / 左侧 / 右侧 / 顶视，一键切换",
                     6, "逐个点击预设视角")

                # ---- 7 鼠标自由旋转 ----
                page.click('[data-view="reset"]')
                page.wait_for_timeout(400)
                box = page.locator("#viewerCanvas").bounding_box()
                cx = box["x"] + box["width"] / 2
                cy = box["y"] + box["height"] / 2
                regions["view_rotate"] = box_of(page, "#viewerArea")
                page.mouse.move(cx, cy)
                page.mouse.down()
                w0 = time.monotonic()
                for i in range(70):
                    page.mouse.move(cx + i * 4, cy + int(20 * math.sin(i / 6.0)))
                    page.wait_for_timeout(80)
                windows["view_rotate"] = [w0, time.monotonic()]
                page.mouse.up()
                step(page, t0, manifest, "07_free_rotate",
                     "鼠标拖拽可自由旋转 3D 视角，从不同角度检查动作",
                     6, "拖拽 3D 画布自由旋转")

                # ---- 8 播放控制 ----
                page.click('[data-view="reset"]')
                page.click("#viewerFirst")
                for _ in range(6):
                    page.click("#viewerNext")
                    page.wait_for_timeout(120)
                page.click("#viewerLast")
                page.wait_for_timeout(300)
                page.select_option("#viewerSpeed", "2")
                page.wait_for_timeout(300)
                step(page, t0, manifest, "08_playback",
                     "逐帧 / 首末帧 / 时间轴 / 倍速播放，方便核对每一帧动作",
                     6, "操作播放控制条")

                # ---- 9 参数配置 ----
                page.locator(".params-section").scroll_into_view_if_needed()
                page.wait_for_timeout(400)
                step(page, t0, manifest, "09_params",
                     "下方参数区：相机、动作修正、预览模型、肘朝向等，均参与生成",
                     6, "展示参数配置区")

                # ---- 10 下载 BIP ----
                page.locator("#btnBip").scroll_into_view_if_needed()
                page.wait_for_timeout(300)
                with page.expect_download(timeout=15000) as info:
                    page.click("#btnBip")
                download = info.value
                saved = WORK / "downloaded.bip"
                download.save_as(str(saved))
                if saved.stat().st_size < 1000:
                    raise RuntimeError("下载的 BIP 文件异常")
                step(page, t0, manifest, "10_bip_download",
                     f"点击「下载 BIP 动作文件」：真实下载 {saved.stat().st_size / 1024:.0f} KB 的 BIP",
                     6, "验证真实下载 BIP 文件")

                # ---- 11 浅色主题 ----
                page.click("#themeSwitch")
                page.wait_for_timeout(500)
                step(page, t0, manifest, "11_light_theme",
                     "支持深色 / 浅色主题切换，长时间查看更舒适",
                     5, "切换到浅色主题")

            finally:
                try:
                    cdp.send("Page.stopScreencast")
                except Exception:
                    pass
                try:
                    browser.close()
                except Exception:
                    pass
                total = 0
                with (WORK / "timestamps.csv").open("w", encoding="utf-8", newline="") as f:
                    f.write("t,name\n")
                    for t, name in timestamps:
                        f.write(f"{t:.6f},{name}\n")
                    for i in range(1, len(timestamps)):
                        total += timestamps[i][0] - timestamps[i - 1][0]
                log(f"录屏帧 {frame_count} 张，时长约 {total:.1f} 秒")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()

    (WORK / "manifest.json").write_text(
        json.dumps({
            "source": BASE,
            "note": "所有截图与录屏帧均来自真实 Flask 页面与 Playwright 操作",
            "steps": manifest,
            "t0": t0,
            "windows": windows,
            "regions": regions,
            "screencast_frames": frame_count,
            "screencast_seconds": round(total, 2),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    log("采集完成，manifest 已写入")


def run_ffmpeg(args: list[str], cwd: Path | None = None) -> None:
    cmd = [str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error"] + args
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg 失败: {r.stderr[-1500:]}")


def concat_list(paths: list[str], durations: list[float], out: Path) -> None:
    lines = []
    for path, dur in zip(paths, durations):
        lines.append(f"file '{path}'")
        lines.append(f"duration {dur:.3f}")
    if paths:
        lines.append(f"file '{paths[-1]}'")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


# 最终视频里出现的步骤，字幕逐条对应画面操作
CAPTIONS = {
    "01_home": "上传视频 → 重建 3D 人体动作 → 导出 3ds Max BIP 动作文件",
    "02_demo_panel": "点击「示例视频」，快速预览三组真实的视频转动作结果",
    "03_demo1": "示例一 · 去年夏天：左侧原视频与右侧 3D 动作逐帧同步播放",
    "04_demo2": "示例二 · 男子舞蹈：舞蹈动作的 3D 重建结果",
    "05_demo3": "示例三 · 女子舞蹈：不同人物与动作的重建效果",
    "07_free_rotate": "按住鼠标拖拽，自由旋转 3D 视角检查动作细节",
    "08_playback": "逐帧、首末帧、时间轴与倍速播放，精确核对每一帧",
    "09_params": "参数区：相机、动作修正、预览模型、肘朝向等均可配置",
    "10_bip_download": "点击「下载 BIP 动作文件」，获得可导入 3ds Max 的动作文件",
}
# 不展示在最终视频里的步骤：预设视角切换、主题切换
DROP_STEPS = {"06_views", "11_light_theme"}


def write_srt(entries: list[tuple[float, float, str]], path: Path) -> None:
    def stamp(t: float) -> str:
        h, m = int(t // 3600), int((t % 3600) // 60)
        s = t - h * 3600 - m * 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

    lines = []
    for i, (start, end, text) in enumerate(entries, 1):
        lines += [str(i), f"{stamp(start)} --> {stamp(end)}", text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def encode() -> None:
    manifest = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    steps = manifest["steps"]
    windows = manifest["windows"]
    regions = manifest["regions"]
    t0 = manifest["t0"]

    rows = []
    with (WORK / "timestamps.csv").open(encoding="utf-8") as f:
        next(f)
        for line in f:
            t, name = line.strip().split(",")
            rows.append((float(t), name))
    if len(rows) < 2:
        raise RuntimeError("录屏帧不足，无法生成视频")

    # 完整录屏仅作为 GIF 源，不进入 assets
    full_names = [n for _, n in rows]
    full_durs = [max(0.02, rows[i + 1][0] - rows[i][0]) for i in range(len(rows) - 1)]
    concat_list(full_names, full_durs, FRAMES / "frames.txt")
    run_ffmpeg([
        "-f", "concat", "-safe", "0", "-i", "frames.txt",
        "-vf", "scale=1280:720:flags=lanczos,fps=25",
        "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", str(WORK / "screencast_full.mp4"),
    ], cwd=FRAMES)

    # GIF：从连续录屏中按真实时间窗口截取（示例播放 / 鼠标旋转）
    screencast = WORK / "screencast_full.mp4"
    video_t0 = rows[0][0]
    scale = 1280 / 1920  # CDP 录屏从 1920x1080 缩到 1280x720
    for prefix in ("demo1", "demo2", "demo3", "view_rotate"):
        w0, w1 = windows[prefix]
        ss = max(0.0, w0 - video_t0)
        dur = max(0.5, w1 - w0)
        if prefix == "view_rotate":
            ss += 0.6
            dur = max(0.5, dur - 0.6)
        r = regions[prefix]
        cw = max(16, int(r["w"] * scale) // 2 * 2)
        ch = max(16, int(r["h"] * scale) // 2 * 2)
        cx = max(0, int(r["x"] * scale) // 2 * 2)
        cy = max(0, int(r["y"] * scale) // 2 * 2)
        if prefix == "view_rotate":
            # GitHub 对 GIF 的渲染上限是 10 MB，控制到约 5 MB
            vf = (f"crop={cw}:{ch}:{cx}:{cy},fps=8,"
                  "scale=640:-1:flags=lanczos,split[s0][s1];"
                  "[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a")
            cmd = ["-ss", f"{ss:.3f}", "-i", str(screencast), "-t", "5",
                   "-vf", vf, "-loop", "0", str(GIFS / f"{prefix}.gif")]
        else:
            vf = (f"crop={cw}:{ch}:{cx}:{cy},scale=960:-1:flags=lanczos,fps=10,"
                  "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse")
            cmd = ["-i", str(screencast), "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}",
                   "-vf", vf, "-loop", "0", str(GIFS / f"{prefix}.gif")]
        run_ffmpeg(cmd)
        log(f"GIF 已生成: {prefix}.gif")

    # 剪掉「预设视角切换」和「主题切换」两段：按真实时间剔除对应帧
    by_step = {s["step"]: s for s in steps}
    cut1_start = t0 + by_step["05_demo3"]["time"] + 0.5
    cut1_end = windows["view_rotate"][0] - 0.5  # 旋转开始前
    # 不留余量：主题切换紧接着 BIP 截图发生，留 0.5 秒会把浅色主题带进结尾
    cut2_start = t0 + by_step["10_bip_download"]["time"]
    kept = [(t, n) for t, n in rows
            if not (cut1_start <= t <= cut1_end or t >= cut2_start)]
    kept_durs = []
    for i in range(len(kept) - 1):
        a, b = kept[i][0], kept[i + 1][0]
        # 被剪掉的区间跨过这两帧时按硬切处理，否则会留下数秒冻结画面
        if a <= cut1_start and cut1_end <= b:
            kept_durs.append(0.04)
        else:
            kept_durs.append(max(0.02, b - a))
    concat_list([n for _, n in kept], kept_durs, FRAMES / "video_frames.txt")
    run_ffmpeg([
        "-f", "concat", "-safe", "0", "-i", "video_frames.txt",
        "-vf", "scale=1280:720:flags=lanczos,fps=25",
        "-c:v", "libx264", "-crf", "22", "-preset", "medium",
        "-pix_fmt", "yuv420p", str(WORK / "demo_nosub.mp4"),
    ], cwd=FRAMES)

    # 把每个步骤的原始时刻映射到剪辑后的新时间轴，让字幕紧贴对应操作
    anchors, pos = [], 0.0
    for i, (t, _) in enumerate(kept):
        anchors.append((t, pos))
        if i < len(kept_durs):
            pos += kept_durs[i]
    total = pos

    def anchor(absolute_t: float) -> float:
        return min(anchors, key=lambda p: abs(p[0] - absolute_t))[1]

    kept_steps = [s for s in steps if s["step"] not in DROP_STEPS]
    srt = []
    for i, s in enumerate(kept_steps):
        start = 0.0 if i == 0 else anchor(t0 + kept_steps[i - 1]["time"]) + 1.0
        end = total if i == len(kept_steps) - 1 else anchor(t0 + s["time"]) + 1.0
        if end <= start:
            end = start + 1.0
        srt.append((start, end, CAPTIONS[s["step"]]))
    write_srt(srt, WORK / "captions.srt")

    style = ("FontName=Microsoft YaHei,FontSize=12,PrimaryColour=&H00FFFFFF,"
             "OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,"
             "Alignment=2,MarginV=28")
    run_ffmpeg([
        "-i", str(WORK / "demo_nosub.mp4"),
        "-vf", f"subtitles=captions.srt:force_style='{style}'",
        "-c:v", "libx264", "-crf", "22", "-preset", "medium",
        "-pix_fmt", "yuv420p", str(VIDEOS / "showcase_demo.mp4"),
    ], cwd=WORK)
    for old in ("showcase_slides.mp4", "showcase_screencast.mp4"):
        (VIDEOS / old).unlink(missing_ok=True)
    log(f"单一演示视频已生成：showcase_demo.mp4（{total:.1f} 秒）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-capture", action="store_true", help="跳过采集，仅重新编码")
    ap.add_argument("--skip-encode", action="store_true", help="仅采集，不编码")
    args = ap.parse_args()
    if not args.skip_capture:
        capture()
    if not args.skip_encode:
        encode()
    log("全部完成")


if __name__ == "__main__":
    main()
