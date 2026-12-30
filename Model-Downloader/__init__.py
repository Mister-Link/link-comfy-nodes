import asyncio
import contextlib
from decimal import Decimal, InvalidOperation
import functools
import glob
import json
import os
import re
import signal
import subprocess
import threading
import time

from aiohttp import web

from server import PromptServer

WEB_DIRECTORY = "web"
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

active_downloads = {}
# Popen handles of running node downloads, keyed by download_id (kept out of
# active_downloads so that dict stays JSON-friendly).
_download_procs = {}
download_queue = []
current_download = None
event_loop = None

# The image's boot-time tiering job downloads hot models outside this node's
# in-memory queue.  Keep a tiny rate sample here so the node can surface that
# real work instead of showing a misleading idle Download button.
_prefetch_samples = {}


class BandwidthThrottler:
    """Token bucket for bandwidth limiting."""

    def __init__(self, max_bytes_per_sec):
        self.max_bytes_per_sec = max_bytes_per_sec
        self.tokens = max_bytes_per_sec if max_bytes_per_sec else 0
        self.last_refill = time.time()

    def throttle(self, bytes_count):
        if not self.max_bytes_per_sec:
            return

        self.tokens = min(
            self.tokens + (elapsed * self.max_bytes_per_sec), self.max_bytes_per_sec * 2
        )
        self.last_refill = now

        if self.tokens < bytes_count:
            sleep_time = (bytes_count - self.tokens) / self.max_bytes_per_sec
            time.sleep(sleep_time)
            self.tokens = 0
            self.last_refill = time.time()
        else:
            self.tokens -= bytes_count


class ModelManager:
    """Handles model.json operations and file system interactions."""

    @staticmethod
    def models_json_path():
        home = os.path.expanduser("~")
        return os.path.join(home, ".config", "comfy", "models.json")

    @staticmethod
    def load_models():
        path = ModelManager.models_json_path()
        folder = os.path.dirname(path)

        if not os.path.isdir(folder):
            return None, "missing_dir"
        if not os.path.exists(path):
            return None, "missing_file"

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, list):
                return None, "invalid_format"
            return data, None
        except Exception as e:
            return None, str(e)

    @staticmethod
    def add_model(filename, model_path, size="", url=""):
        path = ModelManager.models_json_path()

        if not os.path.exists(path):
            raise FileNotFoundError("models.json not found")

        with open(path, "r", encoding="utf-8") as f:
            models_data = json.load(f) if os.path.getsize(path) > 0 else []

        if not isinstance(models_data, list):
            models_data = []

        if any(m.get("filename", "").lower() == filename.lower() for m in models_data):
            raise ValueError("Model already exists")

        new_model = {"filename": filename, "path": model_path}
        if size:
            new_model["size"] = size
        if url:
            new_model["url"] = url

        models_data.append(new_model)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(models_data, f, indent=2)


class WorkflowAnalyzer:
    """Analyzes workflows and finds model file references."""

    _MODEL_EXTENSIONS = (".safetensors", ".gguf")

    # LiteGraph node modes: 0 always, 2 never (muted), 4 bypass.
    _INACTIVE_MODES = (2, 4)

    @staticmethod
    def extract_models(workflow):
        """Map each actual model widget value to whether any *active* node uses it.

        A node is inactive when it, or a subgraph node containing it, is bypassed
        or muted. The API-format prompt (_api_output) only contains nodes that
        will run, so everything in it counts as active.

        Do not recurse through the complete serialized node here: ComfyUI stores
        model catalog metadata (including download URLs and alternate filenames)
        in ``properties.models``. Those entries describe available models, but
        are not evidence that a model is selected or used by the workflow.
        """
        found = {}

        def strings(obj, skip_subgraph=False):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if skip_subgraph and k == "subgraph":
                        continue
                    yield from strings(v)
            elif isinstance(obj, list):
                for v in obj:
                    yield from strings(v)
            elif isinstance(obj, str) and obj.strip().lower().endswith(
                WorkflowAnalyzer._MODEL_EXTENSIONS
            ):
                yield os.path.basename(obj.strip())

        def widget_values(node):
            # ``widgets_values`` is the serialized graph's selected widget
            # values. ``_widget_values_all`` is added from the live node for
            # widgets converted to linked inputs whose serialized value is
            # otherwise omitted.
            for key in ("widgets_values", "_widget_values_all"):
                yield from strings(node.get(key))

        def walk(nodes, parent_active):
            for node in nodes or []:
                if not isinstance(node, dict):
                    continue
                active = parent_active and node.get("mode", 0) not in WorkflowAnalyzer._INACTIVE_MODES
                for name in widget_values(node):
                    found[name] = found.get(name, False) or active
                sub = node.get("subgraph")
                if isinstance(sub, dict):
                    walk(sub.get("nodes"), active)

        walk(workflow.get("nodes"), True)
        for name in strings(workflow.get("_api_output") or {}):
            found[name] = True
        return found

    @staticmethod
    def add_projectors(found, models_data):
        """Add the vision projector (mmproj) that each GGUF text encoder needs.

        ComfyUI-GGUF picks it up by file name from the text encoder's folder, so no
        node mentions it. Same rule as its gguf_mmproj_loader.
        """
        for name, active in list(found.items()):
            stem, extension = os.path.splitext(name.lower())
            if extension != ".gguf" or "mmproj" in stem:
                continue
            stem = re.sub(r"[-_]?(?:ud-)?i?q[0-9]_[a-z0-9_\-]{1,8}$", "", stem)
            for entry in models_data if stem else ():
                projector = entry.get("filename", "")
                if (
                    "mmproj" in projector.lower()
                    and projector.lower().endswith(".gguf")
                    and stem in projector.lower()
                ):
                    found[projector] = found.get(projector, False) or active
        return found

    @staticmethod
    def extract_safetensors(workflow):
        """Model filenames referenced anywhere in the workflow (kept for callers)."""
        return set(WorkflowAnalyzer.extract_models(workflow))

    @staticmethod
    def match_models(model_names, active=None):
        """Match found model names to models.json entries.

        active: optional {name: bool}; names mapped to False are only used by
        bypassed/muted nodes and come back with bypassed=True.
        """
        models_data, error = ModelManager.load_models()
        if error:
            return [], error

        home = os.path.expanduser("~")
        results = []

        for model_name in sorted(model_names):
            matched = next(
                (
                    m
                    for m in models_data
                    if m.get("filename", "").lower() == model_name.lower()
                ),
                None,
            )

            if matched:
                model_path = matched.get("path") or matched.get("type", "unknown")
                full_path = os.path.join(
                    home, "ComfyUI", "models", model_path, model_name
                )
                results.append(
                    {
                        "name": model_name,
                        "type": model_path,
                        "size": matched.get("size", "unknown"),
                        "url": matched.get("url", ""),
                        "available": True,
                        "exists": os.path.exists(full_path),
                        "bypassed": bool(active is not None and not active.get(model_name, True)),
                    }
                )
            else:
                results.append(
                    {
                        "name": model_name,
                        "type": "unknown",
                        "size": None,
                        "available": False,
                        "exists": False,
                        "bypassed": bool(active is not None and not active.get(model_name, True)),
                    }
                )

        return results, None


# While a model the user asked for downloads, this file is kept fresh and the boot
# preload (vast-config's fetch-r2-models) freezes itself to leave the connection free.
PREFETCH_HOLD_FILE = os.environ.get("R2_PREFETCH_HOLD_FILE") or os.path.join(
    os.path.expanduser("~"), ".cache", "r2-prefetch-hold"
)
PREFETCH_HOLD_FRESH_SECONDS = 10


def _prefetch_held():
    try:
        return time.time() - os.path.getmtime(PREFETCH_HOLD_FILE) < PREFETCH_HOLD_FRESH_SECONDS
    except OSError:
        return False


@contextlib.contextmanager
def _hold_prefetch():
    done = threading.Event()

    def beat():
        while True:
            try:
                os.makedirs(os.path.dirname(PREFETCH_HOLD_FILE), exist_ok=True)
                with open(PREFETCH_HOLD_FILE, "w"):
                    pass
                os.utime(PREFETCH_HOLD_FILE)
            except OSError:
                pass  # only costs speed
            if done.wait(3):
                return

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        if not download_queue:  # otherwise the next click takes over
            with contextlib.suppress(OSError):
                os.remove(PREFETCH_HOLD_FILE)


class Downloader:
    """Handles model downloads with bandwidth limiting."""

    _UNIT_MULTIPLIERS = {
        "B": 1,
        "KB": 1000,
        "MB": 1000**2,
        "GB": 1000**3,
        "TB": 1000**4,
        "KiB": 1024,
        "MiB": 1024**2,
        "GiB": 1024**3,
        "TiB": 1024**4,
    }

    @staticmethod
    def convert_hf_url(url):
        """Convert HuggingFace web URL to direct resolve URL."""
        if "/blob/" in url:
            base, file_path = url.split("/blob/", 1)
            return f"{base}/resolve/{file_path}"
        return url

    @staticmethod
    def extract_filename_from_url(url):
        """Extract the original filename from a URL."""
        path = url.split("?")[0]
        return path.split("/")[-1]

    @staticmethod
    def size_to_bytes(value):
        """Parse catalog sizes such as '32.8 GB'; return 0 when unknown."""
        if not value:
            return 0
        match = re.match(r"^\s*([\d.]+)\s*([KMGT]?i?B)\s*$", str(value), re.I)
        if not match:
            return 0
        try:
            return int(
                Decimal(match.group(1))
                * Downloader._UNIT_MULTIPLIERS.get(match.group(2), 0)
            )
        except (InvalidOperation, ValueError):
            return 0

    @staticmethod
    def run_download(url, target_dir, download_id, filename, max_speed_mbps, loop,
                     object_key=None, expected_bytes=0):
        """Execute download with aria2c (HF/direct URL) or the `r2` CLI (R2 object)."""
        global current_download
        os.makedirs(target_dir, exist_ok=True)

        try:
            with _hold_prefetch():
                if object_key:
                    Downloader._download_with_r2(
                        object_key, target_dir, download_id, filename, expected_bytes
                    )
                else:
                    Downloader._download_with_aria2c(
                        url, target_dir, download_id, filename, max_speed_mbps
                    )
        except Exception as e:
            if download_id in active_downloads:
                active_downloads[download_id]["status"] = "failed"
                active_downloads[download_id]["error"] = str(e)
        finally:
            current_download = None
            if loop:
                loop.call_soon_threadsafe(DownloadQueue.process_next_sync, loop)

    @staticmethod
    def _download_with_aria2c(url, target_dir, download_id, filename, max_speed_mbps):
        """Download using aria2c and stream progress from its console output.

        Written to <name>.part and renamed when complete, so neither this window nor
        ComfyUI's model lists can mistake an unfinished file for the model.
        """
        final_path = os.path.join(target_dir, filename)
        part_path = final_path + ".part"
        direct_url = Downloader.convert_hf_url(url)
        cmd = [
            "aria2c",
            "--enable-color=false",
            "--summary-interval=1",
            "--console-log-level=warn",
            "--show-console-readout=true",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--continue=true",
            "--file-allocation=none",
            "-x",
            "16",
            "-s",
            "16",
            "-k",
            "1M",
            "-d",
            target_dir,
            "-o",
            filename + ".part",
            direct_url,
        ]

        if max_speed_mbps:
            cmd.extend(["--max-download-limit", f"{max_speed_mbps}M"])

        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        _download_procs[download_id] = process

        for line in iter(process.stdout.readline, ""):
            if download_id not in active_downloads:
                continue

            percent = Downloader._parse_aria2c_progress(line)
            if percent is not None:
                active_downloads[download_id]["progress"] = f"{percent:.0f}"
                active_downloads[download_id]["eta_seconds"] = Downloader._parse_aria2c_eta(line)

        returncode = process.wait()
        _download_procs.pop(download_id, None)
        if Downloader._cancel_requested(download_id):
            Downloader._remove_partials([part_path, part_path + ".aria2"])
            Downloader._mark_cancelled(download_id)
            return
        success = (
            returncode == 0
            and os.path.exists(part_path)
            and os.path.getsize(part_path) > 0
        )
        if success:
            os.replace(part_path, final_path)
        elif download_id in active_downloads:
            active_downloads[download_id]["error"] = f"Download failed (aria2c exit code {returncode})"

        Downloader._finalize(download_id, filename, target_dir, success)

    @staticmethod
    def _download_with_r2(object_key, target_dir, download_id, filename, expected_bytes):
        """Download a model straight from the R2 bucket via the `r2` CLI instead of HTTP."""
        final_path = os.path.join(target_dir, filename)
        dest_tmp = final_path + ".part"

        process = subprocess.Popen(
            ["r2", "get", object_key, dest_tmp],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        _download_procs[download_id] = process

        previous_size = 0
        previous_time = time.monotonic()
        # AWS CLI uses a randomized suffix while multipart-copying to the requested
        # .part path.  Account for both names to expose real byte progress.
        while process.poll() is None:
            if download_id not in active_downloads or Downloader._cancel_requested(download_id):
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                _download_procs.pop(download_id, None)
                Downloader._remove_partials(glob.glob(dest_tmp + "*"))
                Downloader._mark_cancelled(download_id)
                return
            partials = glob.glob(dest_tmp + "*")
            downloaded = max((_bytes_on_disk(path) for path in partials), default=0)
            now = time.monotonic()
            elapsed = now - previous_time
            if elapsed > 0:
                speed = max(0.0, (downloaded - previous_size) / elapsed)
                active_downloads[download_id]["speed_bytes_per_second"] = speed
            previous_size, previous_time = downloaded, now
            active_downloads[download_id]["bytes_downloaded"] = downloaded
            active_downloads[download_id]["bytes_total"] = expected_bytes
            if expected_bytes:
                active_downloads[download_id]["progress"] = f"{min(99.9, downloaded * 100 / expected_bytes):.1f}"
                speed = active_downloads[download_id].get("speed_bytes_per_second", 0)
                if speed > 0:
                    active_downloads[download_id]["eta_seconds"] = max(0, (expected_bytes - downloaded) / speed)
            else:
                active_downloads[download_id]["progress"] = "5"
            time.sleep(1)

        _, stderr = process.communicate()
        _download_procs.pop(download_id, None)
        success = (
            process.returncode == 0
            and os.path.exists(dest_tmp)
            and os.path.getsize(dest_tmp) > 0
        )
        if success:
            os.replace(dest_tmp, final_path)
        elif stderr:
            print(f"r2 download failed for {object_key}: {stderr}")

        Downloader._finalize(download_id, filename, target_dir, success)

    @staticmethod
    def _parse_aria2c_progress(line):
        """Parse aria2c progress lines and return percent as float."""
        if "(" in line and "%)" in line:
            match = re.search(r"\((\d+)%\)", line)
            if match:
                return float(match.group(1))

        match = re.search(r"\s([\d.]+)([KMGTP]?i?B)/([\d.]+)([KMGTP]?i?B)\(", line)
        if not match:
            return None

        downloaded = Downloader._to_bytes(match.group(1), match.group(2))
        total = Downloader._to_bytes(match.group(3), match.group(4))
        if total <= 0:
            return None

        return min(100.0, max(0.0, (downloaded / total) * 100))

    @staticmethod
    def _parse_aria2c_eta(line):
        """Seconds left from aria2c's 'ETA:1h2m3s', or None."""
        match = re.search(r"ETA:(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", line)
        if not match or not any(match.groups()):
            return None
        hours, minutes, seconds = (int(part or 0) for part in match.groups())
        return hours * 3600 + minutes * 60 + seconds

    @staticmethod
    def _to_bytes(value, unit):
        """Convert size strings like 6.3GiB to bytes."""
        multiplier = Downloader._UNIT_MULTIPLIERS.get(unit)
        if multiplier is None:
            return 0.0
        return float(value) * multiplier

    @staticmethod
    def _cancel_requested(download_id):
        return bool(active_downloads.get(download_id, {}).get("cancel_requested"))

    @staticmethod
    def _mark_cancelled(download_id):
        if download_id in active_downloads:
            active_downloads[download_id]["status"] = "cancelled"
            active_downloads[download_id]["progress"] = "0"

    @staticmethod
    def _remove_partials(paths):
        for path in paths:
            try:
                os.remove(path)
            except OSError:
                pass

    @staticmethod
    def _finalize(download_id, filename, target_dir, success):
        """Mark download as completed or failed."""
        global current_download
        if download_id in active_downloads:
            if success:
                active_downloads[download_id]["status"] = "completed"
                active_downloads[download_id]["progress"] = "100"
            else:
                active_downloads[download_id]["status"] = "failed"
        current_download = None


class DownloadQueue:
    """Manages download queue to prevent parallel downloads."""

    @staticmethod
    async def add_to_queue(
        url, target_dir, download_id, filename, max_speed_mbps, loop, object_key=None,
        expected_bytes=0
    ):
        """Add download to queue."""
        global current_download

        download_queue.append(
            {
                "url": url,
                "target_dir": target_dir,
                "download_id": download_id,
                "filename": filename,
                "max_speed_mbps": max_speed_mbps,
                "object_key": object_key,
                "expected_bytes": expected_bytes,
            }
        )

        active_downloads[download_id]["status"] = "pending"

        if current_download is None:
            DownloadQueue.process_next_sync(loop)

    @staticmethod
    def process_next_sync(loop):
        """Process next download in queue."""
        global current_download

        if current_download is not None or not download_queue:
            return

        dl = download_queue.pop(0)
        current_download = dl["download_id"]

        active_downloads[dl["download_id"]]["status"] = "downloading"
        active_downloads[dl["download_id"]]["progress"] = "0"

        loop.run_in_executor(
            None,
            functools.partial(
                Downloader.run_download,
                dl["url"],
                dl["target_dir"],
                dl["download_id"],
                dl["filename"],
                dl["max_speed_mbps"],
                loop,
                object_key=dl.get("object_key"),
                expected_bytes=dl.get("expected_bytes", 0),
            ),
        )


# Routes


@PromptServer.instance.routes.get("/workflow_checker/list_models")
async def list_models(request):
    models_data, error = ModelManager.load_models()
    path = ModelManager.models_json_path()

    if error:
        return web.json_response(
            {"ok": False, "reason": error, "path": path}, status=404
        )

    return web.json_response({"ok": True, "path": path, "data": models_data})


@PromptServer.instance.routes.post("/workflow_checker/analyze")
async def analyze_models(request):
    models_data, error = ModelManager.load_models()
    path = ModelManager.models_json_path()

    if error:
        return web.json_response(
            {"ok": False, "reason": error, "path": path}, status=404
        )

    try:
        body = await request.json()
        workflow = body.get("workflow", {}) or {}

        found = WorkflowAnalyzer.add_projectors(
            WorkflowAnalyzer.extract_models(workflow), models_data
        )
        results, error = WorkflowAnalyzer.match_models(found, active=found)

        if error:
            return web.json_response({"ok": False, "reason": error}, status=400)

        return web.json_response({"ok": True, "models": results, "path": path})

    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


@PromptServer.instance.routes.post("/workflow_checker/add_model")
async def add_model(request):
    try:
        body = await request.json()
        ModelManager.add_model(
            body.get("filename"),
            body.get("path"),
            body.get("size", ""),
            body.get("url", ""),
        )
        return web.json_response({"ok": True})
    except FileNotFoundError:
        return web.json_response(
            {"ok": False, "error": "models.json not found"}, status=404
        )
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


def _r2_object_exists(object_key):
    """Synchronous; call via loop.run_in_executor, never directly from a route.

    The `r2` CLI's `ls` always appends a trailing slash to whatever prefix it's
    given (directory-listing semantics), so `r2 ls path/file.ext` silently
    queries the non-existent "directory" path/file.ext/ instead of checking
    the file itself. List the parent directory and match the basename instead.
    """
    if "/" not in object_key:
        return False
    parent, basename = object_key.rsplit("/", 1)
    try:
        # The `r2` CLI re-verifies the Cloudflare token via a live API call on
        # every single invocation (no credential caching) -- ~10-11s observed
        # even for a trivial `ls`, so this needs real headroom above that or
        # every check spuriously times out and silently falls back to HF.
        result = subprocess.run(
            ["r2", "ls", parent + "/"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return False
    if result.returncode != 0:
        return False
    return any(basename == line.split()[-1] for line in result.stdout.splitlines() if line.strip())


def _bytes_on_disk(path):
    """Bytes actually written. Parallel downloads write several parts of the file at
    once, so its apparent size can be near 100% while most of it is still a hole."""
    try:
        info = os.stat(path)
    except OSError:
        return 0
    return min(info.st_size, info.st_blocks * 512)


def _prefetch_paths():
    home = os.path.expanduser("~")
    return (
        os.path.join(home, ".cache", "hot-models-manifest.json"),
        os.path.join(home, ".cache", "r2-model-stage"),
        # Filenames the user cancelled; fetch-r2-models (vast-config) skips them
        # and won't fall back to another source. Per rental, never synced.
        os.environ.get("R2_PREFETCH_SKIP_FILE") or os.path.join(home, ".cache", "r2-prefetch-skip"),
    )


def _prefetch_skipped():
    try:
        with open(_prefetch_paths()[2], "r", encoding="utf-8") as fh:
            return {line.strip() for line in fh if line.strip()}
    except OSError:
        return set()


def _kill_file_holders(prefixes):
    """SIGTERM this user's processes that have a file open under any prefix.

    The prefetch downloader is a separate process tree (fetch-r2-models ->
    r2/aws, aria2c or wget); the open .part file is the reliable way to find
    the process working on one particular model.
    """
    me = os.getpid()
    killed = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        fd_dir = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if any(target.startswith(prefix) for prefix in prefixes):
                try:
                    os.kill(int(pid), signal.SIGTERM)
                    os.kill(int(pid), signal.SIGCONT)  # a paused process can't act on SIGTERM
                    killed += 1
                except OSError:
                    pass
                break
    return killed


def _cancel_prefetch(filename):
    manifest_path, stage_root, skip_file = _prefetch_paths()
    os.makedirs(os.path.dirname(skip_file), exist_ok=True)
    if filename not in _prefetch_skipped():
        with open(skip_file, "a", encoding="utf-8") as fh:
            fh.write(filename + "\n")
    prefixes = [
        os.path.join(stage_root, model_dir, filename + ".part")
        for model_dir in (os.listdir(stage_root) if os.path.isdir(stage_root) else [])
    ]
    killed = _kill_file_holders(prefixes)
    time.sleep(1)
    for prefix in prefixes:
        Downloader._remove_partials(glob.glob(prefix + "*"))
    return killed


def _prefetch_status():
    """Report tiering's staged downloads in the same shape as node downloads."""
    home = os.path.expanduser("~")
    manifest_path, stage_root, _ = _prefetch_paths()
    skipped = _prefetch_skipped()
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}

    now = time.monotonic()
    downloads = {}
    for entry in manifest:
        filename = entry.get("filename")
        model_path = entry.get("path")
        if not filename or not model_path:
            continue
        final_path = os.path.join(home, "ComfyUI", "models", model_path, filename)
        download_id = f"prefetch:{filename}"
        expected = Downloader.size_to_bytes(entry.get("size"))
        if os.path.exists(final_path):
            downloads[download_id] = {
                "status": "completed", "progress": "100", "filename": filename,
                "bytes_downloaded": os.path.getsize(final_path), "bytes_total": expected,
                "source": "hot-model-prefetch",
            }
            continue

        if filename in skipped:
            downloads[download_id] = {
                "status": "cancelled", "progress": "0", "filename": filename,
                "bytes_downloaded": 0, "bytes_total": expected, "source": "hot-model-prefetch",
            }
            continue

        partials = glob.glob(os.path.join(stage_root, model_path, filename + ".part*"))
        if not partials:
            downloads[download_id] = {
                "status": "pending", "progress": "0", "filename": filename,
                "bytes_downloaded": 0, "bytes_total": expected, "source": "hot-model-prefetch",
            }
            continue

        downloaded = max(_bytes_on_disk(path) for path in partials)
        old_time, old_size = _prefetch_samples.get(download_id, (now, downloaded))
        elapsed = now - old_time
        speed = max(0.0, (downloaded - old_size) / elapsed) if elapsed > 0 else 0.0
        _prefetch_samples[download_id] = (now, downloaded)
        downloads[download_id] = {
            "status": "downloading",
            "progress": f"{min(99.9, downloaded * 100 / expected):.1f}" if expected else "0",
            "filename": filename,
            "bytes_downloaded": downloaded,
            "bytes_total": expected,
            "speed_bytes_per_second": speed,
            "eta_seconds": max(0, (expected - downloaded) / speed) if expected and speed else None,
            "source": "hot-model-prefetch",
        }
        if not speed and _prefetch_held():
            downloads[download_id]["phase"] = f"Paused {downloads[download_id]['progress'].split('.')[0]}%"
    return downloads


@PromptServer.instance.routes.post("/workflow_checker/download_model")
async def download_model(request):
    try:
        body = await request.json()
        url = body.get("url")
        path = body.get("path")
        filename = body.get("filename")
        max_speed_mbps = body.get("max_speed_mbps")
        supplied_size = body.get("size", "")

        if not path or not filename:
            return web.json_response(
                {"ok": False, "error": "path and filename required"}, status=400
            )

        # models.json (this static catalog) never actually carries a "source"
        # field -- it's just filename/path/size/url -- so a check that only
        # trusted entry.get("source") == "r2" here would never fire; R2's hot
        # set is dynamic (tier-models, elsewhere) and this catalog was never
        # kept in sync with it. Ask R2 directly whether the object exists
        # right now instead of trusting stale/absent metadata -- if it's
        # there, it's cheaper and faster to pull from than HF regardless of
        # what this catalog entry happens to say.
        models_data, _ = ModelManager.load_models()
        entry = next(
            (
                m
                for m in (models_data or [])
                if m.get("filename", "").lower() == filename.lower()
            ),
            None,
        )

        object_key = None
        candidate_key = (entry.get("object_key") if entry else None) or (
            f"{(entry.get('path') if entry else path).strip('/')}/{filename}"
        )
        loop = asyncio.get_event_loop()
        if await loop.run_in_executor(None, functools.partial(_r2_object_exists, candidate_key)):
            object_key = candidate_key

        if not object_key and not url:
            return web.json_response(
                {"ok": False, "error": "URL and path required"}, status=400
            )

        download_id = f"{filename}_{id(asyncio.current_task())}"
        home = os.path.expanduser("~")
        target_dir = os.path.join(home, "ComfyUI", "models", path)

        active_downloads[download_id] = {
            "status": "pending",
            "progress": "0",
            "filename": filename,
            "final_path": os.path.join(target_dir, filename),
            "bytes_downloaded": 0,
            "bytes_total": Downloader.size_to_bytes(
                supplied_size or (entry.get("size", "") if entry else "")
            ),
        }

        await DownloadQueue.add_to_queue(
            url, target_dir, download_id, filename, max_speed_mbps, loop,
            object_key=object_key,
            expected_bytes=active_downloads[download_id]["bytes_total"],
        )

        return web.json_response({"ok": True, "download_id": download_id})

    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


@PromptServer.instance.routes.post("/workflow_checker/cancel_download")
async def cancel_download(request):
    """Cancel one download: drop it from the queue, or stop it and delete the partial."""
    try:
        body = await request.json()
        download_id = body.get("download_id") or ""
        loop = asyncio.get_event_loop()

        if download_id.startswith("prefetch:"):
            filename = download_id.split(":", 1)[1]
            await loop.run_in_executor(None, functools.partial(_cancel_prefetch, filename))
            return web.json_response({"ok": True, "status": "cancelled"})

        info = active_downloads.get(download_id)
        if info is None:
            return web.json_response({"ok": False, "error": "Download not found"}, status=404)

        queued = next((d for d in download_queue if d["download_id"] == download_id), None)
        if queued is not None:
            download_queue.remove(queued)
            Downloader._mark_cancelled(download_id)
            return web.json_response({"ok": True, "status": "cancelled"})

        if info.get("status") == "downloading":
            info["cancel_requested"] = True
            proc = _download_procs.get(download_id)
            if proc is not None and proc.poll() is None:
                proc.terminate()
            return web.json_response({"ok": True, "status": "cancelling"})

        return web.json_response({"ok": True, "status": info.get("status")})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


@PromptServer.instance.routes.get("/workflow_checker/download_status/{download_id}")
async def download_status(request):
    download_id = request.match_info["download_id"]

    if download_id not in active_downloads:
        return web.json_response(
            {"ok": False, "error": "Download not found"}, status=404
        )

    dl = active_downloads[download_id]
    return web.json_response(
        {
            "ok": True,
            "status": dl["status"],
            "progress": dl.get("progress", "0"),
            "filename": dl.get("filename", ""),
            "error": dl.get("error"),
        }
    )


@PromptServer.instance.routes.get("/workflow_checker/queue_status")
async def queue_status(request):
    """Return current queue state and all active downloads."""
    downloads = {}

    for download_id, info in active_downloads.items():
        filename = info.get("filename", "")
        # Finished entries are history; the file on disk decides. Drop "completed" for a
        # model that has since been deleted, and "failed"/"cancelled" for one that arrived.
        on_disk = os.path.exists(info.get("final_path", ""))
        if info.get("status") == "completed" and not on_disk:
            continue
        if info.get("status") in ("failed", "cancelled") and on_disk:
            continue
        downloads[download_id] = {
            "status": info.get("status"),
            "progress": info.get("progress", "0"),
            "filename": filename,
            "bytes_downloaded": info.get("bytes_downloaded", 0),
            "bytes_total": info.get("bytes_total", 0),
            "speed_bytes_per_second": info.get("speed_bytes_per_second", 0),
            "eta_seconds": info.get("eta_seconds"),
            "error": info.get("error"),
        }

    # A click-initiated download owns the matching model's display state while it
    # exists; otherwise display the autonomous hot-model prefetch state.
    for download_id, info in _prefetch_status().items():
        if not any(existing.get("filename") == info["filename"] for existing in downloads.values()):
            downloads[download_id] = info

    return web.json_response(
        {
            "ok": True,
            "queue": {
                "current_download_id": current_download,
                "downloads": downloads,
                "queued_count": len(download_queue),
            },
        }
    )
