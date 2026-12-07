"""Static contract tests for the Aqua desktop (Tauri v2) frontend, packaging script and workflows.

CPU only, no network, no npm/tauri build. Requires PyYAML; `node` and Windows PowerShell
are used when available (the corresponding tests are skipped otherwise).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "aqua_desktop"
FRONTEND = DESKTOP / "frontend"
INDEX = FRONTEND / "index.html"
STYLES = FRONTEND / "styles.css"
APP_JS = FRONTEND / "app.js"
PACKAGE_JSON = DESKTOP / "package.json"
PACKAGE_PS1 = DESKTOP / "scripts" / "package_windows.ps1"
README = DESKTOP / "README.md"
RELEASE_YML = ROOT / ".github" / "workflows" / "release.yml"
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"

IPC_COMMANDS = {
    "get_app_info": [],
    "discover_photos": ["dirs"],
    "pick_files": ["kind", "multiple"],
    "pick_save_path": ["default_name", "extension"],
    "load_photo": ["path", "model_path", "provider", "refit", "mock_depth"],
    "render_photo": ["photo_id", "tier", "params"],
    "close_photo": ["photo_id"],
    "save_photo": ["photo_id", "output_path", "params"],
    "list_presets": [],
    "save_preset": ["name", "params"],
    "delete_preset": ["name"],
    "probe_video": ["path"],
    "prepare_video_preview": ["path", "max_seconds"],
    "start_video_job": ["req"],
    "start_batch_photos": ["req"],
    "cancel_job": ["job_id"],
    "open_in_shell": ["path"],
}
IPC_EVENTS = ["video:progress", "batch:progress"]
TUNE_KEYS = [
    "max_gain", "z_clip", "auto_z_clip", "strength", "near_preserve_z", "bluewater_protect",
    "far_desat_strength", "far_desat_start_frac", "contrast_strength", "camera_matrix_weight",
    "chroma_denoise_strength", "wb_mode",
]
VIDEO_DEFAULTS = {
    "keyframe_interval": "15", "ema_alpha": "0.08", "depth_ema": "0.25", "tone_ema": "0.08",
    "depth_scale": "0.5", "max_gain": "4.5", "bluewater_protect": "0.65", "contrast": "0.35",
    "chroma_denoise": "4.0", "crf": "18",
}


def read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8-sig")  # raises on invalid UTF-8


def workflow_on(doc: dict):
    # YAML 1.1 parses a bare `on:` key as boolean True.
    return doc.get("on", doc.get(True))


class _TagCollector(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.ids: list[str] = []
        self.tags: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if "id" in a:
            self.ids.append(a["id"])
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> (open: {self.stack[-3:]})")
            if tag in self.stack:
                while self.stack and self.stack.pop() != tag:
                    pass
            return
        self.stack.pop()


class FilesExistAndParseTest(unittest.TestCase):
    def test_files_exist_and_are_utf8(self):
        for p in (INDEX, STYLES, APP_JS, PACKAGE_JSON, PACKAGE_PS1, README, RELEASE_YML, CI_YML):
            with self.subTest(path=str(p.relative_to(ROOT))):
                self.assertTrue(p.is_file(), f"missing {p}")
                self.assertGreater(len(read_text(p).strip()), 0)

    def test_package_json(self):
        pkg = json.loads(read_text(PACKAGE_JSON))
        self.assertEqual(pkg["devDependencies"]["@tauri-apps/cli"], "^2")
        self.assertEqual(pkg["scripts"]["tauri"], "tauri")
        self.assertEqual(pkg["scripts"]["build"], "tauri build")

    def test_workflows_are_valid_yaml(self):
        for p in (RELEASE_YML, CI_YML):
            with self.subTest(path=p.name):
                doc = yaml.safe_load(read_text(p))
                self.assertIsInstance(doc, dict)
                self.assertIsNotNone(workflow_on(doc))
                self.assertIn("jobs", doc)

    def test_html_is_well_formed(self):
        parser = _TagCollector()
        parser.feed(read_text(INDEX))
        parser.close()
        self.assertEqual(parser.errors, [])
        self.assertEqual(parser.stack, [], f"unclosed tags: {parser.stack}")
        dupes = {i for i in parser.ids if parser.ids.count(i) > 1}
        self.assertEqual(dupes, set(), f"duplicate ids: {dupes}")

    def test_css_braces_balanced(self):
        css = re.sub(r"/\*.*?\*/", "", read_text(STYLES), flags=re.S)
        self.assertEqual(css.count("{"), css.count("}"))
        for token in ("#0b121a", "#111c27", "#22d3ee", "#f97316", "Segoe UI Variable", "Malgun Gothic"):
            self.assertIn(token, css)


class FrontendContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.js = read_text(APP_JS)
        cls.html = read_text(INDEX)
        parser = _TagCollector()
        parser.feed(cls.html)
        cls.ids = set(parser.ids)
        cls.tags = parser.tags

    @unittest.skipUnless(shutil.which("node"), "node not on PATH")
    def test_node_check_app_js(self):
        res = subprocess.run(["node", "--check", str(APP_JS)], capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_tauri_globals_and_mock_bridge(self):
        for token in ("__TAURI__", "core.invoke", "event.listen", "convertFileSrc", "createMockBridge"):
            self.assertIn(token, self.js)
        self.assertIn('src="app.js"', self.html)
        self.assertIn('href="styles.css"', self.html)

    def test_every_ipc_command_and_argument_is_used(self):
        for cmd, args in IPC_COMMANDS.items():
            with self.subTest(cmd=cmd):
                self.assertRegex(self.js, rf'"{cmd}"', f"command {cmd} missing")
                const = cmd.upper()
                calls = re.findall(rf"invoke\(CMD\.{const}\b([^;]*)", self.js)
                self.assertTrue(calls, f"no invoke(CMD.{const}, ...) call")
                for arg in args:
                    pattern = rf"(\b{arg}\s*:|[{{,]\s*{arg}\s*[,}}])"
                    self.assertTrue(any(re.search(pattern, c) for c in calls),
                                    f"{cmd}: argument {arg!r} not passed in any call")
                # mock bridge implements it too
                self.assertRegex(self.js, rf"async {cmd}\(")

    def test_events(self):
        for evt in IPC_EVENTS:
            self.assertIn(f'"{evt}"', self.js)
        self.assertIn("bridge.listen(EVT.VIDEO_PROGRESS", self.js)
        self.assertIn("bridge.listen(EVT.BATCH_PROGRESS", self.js)
        for key in ("pct", "processed", "total", "fps", "elapsed_sec", "eta_sec"):
            self.assertIn(f'"{key}"', self.js)

    def test_tune_params_keys(self):
        m = re.search(r"const TUNE_KEYS = Object\.freeze\(\[(.*?)\]\)", self.js, re.S)
        self.assertIsNotNone(m)
        declared = re.findall(r'"([a-z_]+)"', m.group(1))
        self.assertEqual(sorted(declared), sorted(TUNE_KEYS))
        d = re.search(r"const DEFAULT_PARAMS = Object\.freeze\(\{(.*?)\}\)", self.js, re.S)
        self.assertEqual(sorted(re.findall(r"^\s*([a-z_]+):", d.group(1), re.M)), sorted(TUNE_KEYS))
        for key in TUNE_KEYS:
            with self.subTest(key=key):
                self.assertIn(f"p_{key}", self.ids, f"no control #p_{key} in index.html")

    def test_slider_ranges(self):
        ranges = {
            "bluewater_protect": ("0", "1"), "far_desat_strength": ("0", "1"), "far_desat_start_frac": ("0.2", "0.95"),
            "max_gain": ("1", "20"), "z_clip": ("2", "12"), "contrast_strength": ("0", "1"),
            "camera_matrix_weight": ("0", "1"), "chroma_denoise_strength": ("0", "15"), "strength": ("0", "1"),
            "near_preserve_z": ("0", "5"),
        }
        by_id = {a.get("id"): a for _, a in self.tags if a.get("id")}
        for key, (lo, hi) in ranges.items():
            with self.subTest(key=key):
                a = by_id[f"p_{key}"]
                self.assertEqual(a.get("type"), "range")
                self.assertEqual((a.get("min"), a.get("max")), (lo, hi))
        options = [a.get("value") for t, a in self.tags if t == "option"]
        for mode in ("gray_world", "percentile", "none"):
            self.assertIn(mode, options)

    def test_two_tier_rendering_with_stale_guard(self):
        self.assertIn('"draft"', self.js)
        self.assertIn('"preview"', self.js)
        self.assertRegex(self.js, r"PREVIEW_SETTLE_MS\s*=\s*140")
        self.assertIn("renderSeq", self.js)
        self.assertIn("paintedSeq", self.js)
        self.assertIn("depth_jpeg_b64", self.js)

    def test_three_tabs(self):
        for tab, ko, en in (("photo", "사진 보정", "Photo Studio"), ("video", "영상 복원", "Video Studio"),
                            ("batch", "일괄 처리 &amp; 설정", "Batch &amp; Settings")):
            with self.subTest(tab=tab):
                self.assertIn(f"tab-{tab}", self.ids)
                self.assertIn(f"panel-{tab}", self.ids)
                self.assertIn(ko, self.html)
                self.assertIn(en, self.html)
        self.assertIn("Aqua — Sea-Thru Studio", self.html)
        for pill in ("pillProvider", "pillModel", "pillFfmpeg"):
            self.assertIn(pill, self.ids)

    def test_curtain_slider(self):
        self.assertIn('data-component="curtain-slider"', self.html)
        for i in ("viewport", "beforeImg", "afterImg", "curtainDivider", "latencyBadge", "busyOverlay"):
            self.assertIn(i, self.ids)
        self.assertIn('role="slider"', self.html)
        for token in ("ArrowLeft", "ArrowRight", "dblclick", "pointerdown", "setSplit(50)"):
            self.assertIn(token, self.js)
        for label in ("Original", "Sea-Thru"):
            self.assertIn(label, self.html)

    def test_photo_toolbar(self):
        for label in ("파일 열기", "폴더 열기", "파일 닫기", "깊이 재추정", "깊이 맵 보기", "풀해상도 저장"):
            self.assertIn(label, self.html)

    def test_synchronized_video_player(self):
        self.assertIn('data-component="sync-video-player"', self.html)
        videos = [a for t, a in self.tags if t == "video"]
        self.assertEqual(len(videos), 2)
        for i in ("videoOriginal", "videoRestored", "videoPlayBtn", "videoScrub", "videoRevealBtn"):
            self.assertIn(i, self.ids)
        for label in ("영상 선택", "10초 미리보기 테스트", "전체 영상 복원 시작", "취소", "폴더에서 열기"):
            self.assertIn(label, self.html)
        self.assertIn("preview_clip_seconds", self.js)
        self.assertIn("startVideo(10)", self.js)
        self.assertIn("startVideo(null)", self.js)
        self.assertIn("_seathru.mp4", self.js)

    def test_video_defaults(self):
        by_id = {a.get("id"): a for _, a in self.tags if a.get("id")}
        for key, val in VIDEO_DEFAULTS.items():
            with self.subTest(key=key):
                self.assertEqual(by_id[f"v_{key}"].get("value"), val)
        self.assertIn("checked", by_id["v_interpolate"])
        options = [a.get("value") for t, a in self.tags if t == "option"]
        for v in ("directml", "cpu", "auto", "fast", "medium", "veryfast"):
            self.assertIn(v, options)

    def test_preset_controls(self):
        for i in ("presetSelect", "presetSaveBtn", "presetDeleteBtn", "resetBtn"):
            self.assertIn(i, self.ids)
        for label in ("저장", "삭제", "기본값 초기화"):
            self.assertIn(label, self.html)
        for name in ("Deep Reef", "Open Bluewater", "Close-up Coral"):
            self.assertIn(name, self.js)

    def test_batch_and_settings(self):
        for label in ("사진 여러 장 추가", "출력 폴더 선택", "일괄 복원 시작", "출력 폴더 열기", "모델 파일 선택 (.onnx)"):
            self.assertIn(label, self.html)
        for i in ("batchFormat", "batchQueue", "batchLog", "batchProgress", "modelPath", "openPresetsBtn"):
            self.assertIn(i, self.ids)
        for kind in ("photo", "folder", "video", "model"):
            self.assertIn(f'kind: "{kind}"', self.js)


class WorkflowContentTest(unittest.TestCase):
    def test_release_workflow(self):
        text = read_text(RELEASE_YML)
        doc = yaml.safe_load(text)
        on = workflow_on(doc)
        self.assertIn("v*", on["push"]["tags"])
        self.assertIn("workflow_dispatch", on)
        self.assertIn("release_tag", on["workflow_dispatch"]["inputs"])
        self.assertEqual(doc["permissions"]["contents"], "write")
        job = next(iter(doc["jobs"].values()))
        self.assertEqual(job["runs-on"], "windows-latest")
        uses = [s.get("uses", "") for s in job["steps"]]
        for action in ("actions/checkout@v4", "dtolnay/rust-toolchain@stable", "Swatinem/rust-cache@v2",
                       "actions/setup-node@v4", "softprops/action-gh-release@v2"):
            self.assertIn(action, uses)
        for token in ("package_windows.ps1", "SHA256SUMS.txt", "--features directml",
                      "aqua_desktop/src-tauri/Cargo.toml", "npm install", "generate_release_notes: true"):
            self.assertIn(token, text)
        rel = next(s for s in job["steps"] if s.get("uses", "").startswith("softprops/action-gh-release"))
        files = rel["with"]["files"]
        for pattern in ("*.exe", "*.msi", "*.zip", "SHA256SUMS.txt"):
            self.assertIn(pattern, files)

    def test_ci_workflow(self):
        text = read_text(CI_YML)
        doc = yaml.safe_load(text)
        on = workflow_on(doc)
        self.assertIn("main", on["push"]["branches"])
        self.assertIn("pull_request", on)
        job = next(iter(doc["jobs"].values()))
        self.assertEqual(job["runs-on"], "windows-latest")
        for token in ("node --check aqua_desktop/frontend/app.js", "rust_aqua/Cargo.toml",
                      "aqua_desktop/src-tauri/Cargo.toml", "test_desktop_frontend.py"):
            self.assertIn(token, text)


class PackagingScriptTest(unittest.TestCase):
    def test_ps51_compatible_and_has_options(self):
        text = read_text(PACKAGE_PS1)
        code = re.sub(r"<#.*?#>", "", text, flags=re.S)  # block comments (help text)
        code = re.sub(r'@"\r?\n.*?\r?\n"@', "", code, flags=re.S)  # here-strings (README text)
        code = "\n".join(line for line in code.splitlines() if not line.lstrip().startswith("#"))
        code_no_strings = re.sub(r'"[^"\n]*"', '""', code)
        self.assertNotIn("&&", code_no_strings)
        self.assertNotIn("||", code_no_strings)
        self.assertNotIn("??", code_no_strings)
        for opt in ("SkipInstallers", "SkipPortable", "DryRun", "ModelPath", "OutDir", "IncludeFfmpeg"):
            self.assertRegex(text, rf"\${opt}\b")
        for token in ("Compress-Archive", "SHA256SUMS.txt", "Aqua-Studio-Portable-win64", "nsis,msi",
                      "onnxruntime*.dll", "depth_anything_v2_small.onnx", "README.txt", ".cargo\\bin"):
            self.assertIn(token, text)
        # Korean text in the script requires a BOM for Windows PowerShell 5.1.
        self.assertTrue(PACKAGE_PS1.read_bytes().startswith(b"\xef\xbb\xbf"))

    @unittest.skipUnless(shutil.which("powershell"), "Windows PowerShell not available")
    def test_dry_run_exits_zero(self):
        res = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PACKAGE_PS1), "-DryRun"],
            capture_output=True, timeout=180, cwd=str(ROOT),
        )
        out = res.stdout.decode("utf-8", "replace") + res.stderr.decode("utf-8", "replace")
        self.assertEqual(res.returncode, 0, out)
        self.assertIn("Dry run complete", out)
        self.assertFalse((DESKTOP / "dist" / "SHA256SUMS.txt").exists() and "would write" not in out)


if __name__ == "__main__":
    unittest.main()
