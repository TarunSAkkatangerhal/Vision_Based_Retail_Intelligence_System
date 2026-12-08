"""A local MJPEG player and an isolated vision process shared by dashboard viewers."""

import atexit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import threading
import uuid


def playback_source(source, folder, stop):
    """Decode large recordings at display resolution before competing with CPU inference."""
    import cv2
    from shared.config import FRAME_PROCESS_HEIGHT, FRAME_PROCESS_WIDTH

    if not Path(source).is_file() or min(FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT) <= 0:
        return source
    cap = cv2.VideoCapture(source)
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if cap.get(cv2.CAP_PROP_FRAME_WIDTH) <= 1280 or not 0 < fps <= 240:
            return source
        path = str(Path(folder) / "preview-proxy.avi")
        size = (FRAME_PROCESS_WIDTH, FRAME_PROCESS_HEIGHT)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        if not writer.isOpened():
            return source
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        return path
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def _vision_worker(source, camera, automatic, config_path, sender, stop, folder=None):
    try:
        os.environ["CAMERA_ID"] = camera
        os.environ["MOCK_MODE"] = "false"
        if config_path:
            os.environ["SHELF_CONFIG_PATH"] = config_path
        import cv2
        from main import main

        def publish(frame, index, analyzed, regions, counts, people, customers):
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
            if not ok:
                raise ValueError("Could not encode the video frame.")
            shelves = [{"Shelf": r["shelf_id"], "Visible facings": counts.get(r["shelf_id"], 0),
                        "Customer tracks": sum(c["shelf_id"] == r["shelf_id"] for c in customers)}
                       for r in regions]
            metadata = dict(frame=index, analyzed=analyzed, shelves=shelves, products=sum(counts.values()),
                            people=len(people), tracks=len(customers), customers=customers,
                            outside=counts.get("shelf_unknown", 0))
            sender.send(("frame", jpeg.tobytes(), metadata))

        cv2.setNumThreads(1)
        if folder:
            source = playback_source(source, folder, stop)
        args = [source, "--headless", "--no-skeleton"]
        if not automatic:
            args.append("--no-auto-shelf")
        main(args, preview=publish, stop_event=stop)
        sender.send(("done",))
    except (Exception, SystemExit) as exc:
        if not stop.is_set():
            message = ("Could not finish the video. Check that the source opens and the API is reachable."
                       if isinstance(exc, SystemExit) else str(exc))
            sender.send(("error", message))
    finally:
        sender.close()


class LiveMonitor:
    def __init__(self):
        self.changed = threading.Condition()
        self.control = threading.Lock()
        self.job = ""
        self.phase = "Idle"
        self.name = ""
        self.camera = ""
        self.jpg = None
        self.metadata = {}
        self.error = ""
        self.version = 0
        self.child = None
        self.reader = None
        self.stop_event = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.serve(self)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        atexit.register(self.close)

    def start(self, source, name, camera, automatic, layout=None, upload=None):
        with self.control:
            if self.reader and self.reader.is_alive():
                raise ValueError("Stop the active video before starting another.")
            folder = tempfile.TemporaryDirectory(prefix="retail-video-")
            receiver = sender = None
            try:
                if upload is not None:
                    path = Path(folder.name) / ("input" + Path(name).suffix.lower())
                    path.write_bytes(upload)
                    source = str(path)
                config_path = None
                if layout is not None:
                    path = Path(folder.name) / "shelves.json"
                    path.write_text(json.dumps(layout), encoding="utf-8")
                    config_path = str(path)
                ctx = multiprocessing.get_context("spawn")
                receiver, sender = ctx.Pipe(duplex=False)
                stop = ctx.Event()
                # Streamlit can replace this module while a cached monitor survives.
                # Windows spawn resolves the target through the current module.
                from dashboard.live_video import _vision_worker as current_worker
                child = ctx.Process(target=current_worker,
                                    args=(source, camera, automatic, config_path, sender, stop, folder.name), daemon=True)
                child.start()
            except Exception:
                if receiver:
                    receiver.close()
                folder.cleanup()
                raise
            finally:
                if sender:
                    sender.close()
            with self.changed:
                self.job = uuid.uuid4().hex
                self.phase, self.name, self.camera = "Starting", name, camera
                self.metadata, self.jpg, self.error = {}, None, ""
                self.version = 0
                self.child, self.stop_event = child, stop
                self.changed.notify_all()
            self.reader = threading.Thread(target=self._read, args=(receiver, child, stop, folder), daemon=True)
            self.reader.start()

    def _read(self, pipe, child, stop, folder):
        phase, error = "Failed", "The detector exited before completing the stream."
        try:
            while True:
                item = pipe.recv()
                if item[0] != "frame":
                    phase, error = ("Finished", "") if item[0] == "done" else ("Failed", item[1])
                    break
                with self.changed:
                    self.jpg, self.metadata = item[1:]
                    self.phase = "Playing" if self.metadata["analyzed"] is not None else "Loading detectors"
                    self.version += 1
                    self.changed.notify_all()
        except (OSError, EOFError):
            pass
        finally:
            pipe.close()
            child.join()
            try:
                folder.cleanup()
            finally:
                with self.changed:
                    self.phase, self.error = ("Stopped", "") if stop.is_set() else (phase, error)
                    self.changed.notify_all()

    def stop(self, job):
        with self.control:
            if job == self.job and self.child and self.child.is_alive():
                self.stop_event.set()
                self.child.join(timeout=2)
                if self.child.is_alive():
                    self.child.terminate()
                self.reader.join(timeout=5)

    def close(self):
        self.stop(self.job)
        self.http.shutdown()
        self.http.server_close()

    def status(self):
        with self.changed:
            return dict(job=self.job, phase=self.phase, error=self.error, name=self.name,
                        camera=self.camera, url=f"http://127.0.0.1:{self.http.server_port}/{self.job}",
                        **self.metadata)

    def serve(self, request):
        job = request.path.lstrip("/")
        with self.changed:
            if not job or job != self.job:
                request.send_error(404)
                return
        request.send_response(200)
        request.send_header("Content-Type", "multipart/x-mixed-replace; boundary=retailframe")
        request.send_header("Cache-Control", "no-store")
        request.end_headers()
        version = -1
        try:
            while True:
                with self.changed:
                    self.changed.wait_for(lambda: job != self.job or self.version != version or
                                          self.phase in {"Finished", "Failed", "Stopped"})
                    if job != self.job:
                        return
                    finished = self.phase in {"Finished", "Failed", "Stopped"}
                    jpeg = self.jpg if self.version != version else None
                    version = self.version
                if jpeg:
                    request.wfile.write(f"--retailframe\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode())
                    request.wfile.write(jpeg + b"\r\n")
                    request.wfile.flush()
                if finished:
                    request.wfile.write(b"--retailframe--\r\n")
                    return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
