"""
webapp/app.py

Flask 应用主入口
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

# ── 把项目根目录加入 sys.path，使得 models/、detection/、webapp/ 均可直接导入 ──
_WEBAPP_DIR   = Path(__file__).resolve().parent           # webapp/
_PROJECT_ROOT = _WEBAPP_DIR.parent                        # micro-expression/
for _p in [str(_PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 切换工作目录到项目根，保证相对路径（weights/、checkpoints/ 等）可用
os.chdir(str(_PROJECT_ROOT))

from flask import Flask, render_template
from flask_cors import CORS

from webapp.config import UPLOAD_DIR, MAX_CONTENT_LENGTH


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_WEBAPP_DIR / "templates"),
        static_folder=str(_WEBAPP_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    app.config["UPLOAD_FOLDER"]      = str(UPLOAD_DIR)
    app.config["SECRET_KEY"]         = "me-vis-secret-2026"

    CORS(app)

    # ── 注册蓝图 ──────────────────────────────────────────────
    from webapp.api.recognition import recognition_bp
    from webapp.api.detection    import detection_bp

    app.register_blueprint(recognition_bp, url_prefix="/api/recognition")
    app.register_blueprint(detection_bp,   url_prefix="/api/detection")

    # ── 页面路由 ──────────────────────────────────────────────
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/recognition")
    def recognition_page():
        return render_template("recognition.html")

    @app.route("/detection")
    def detection_page():
        return render_template("detection.html")

    return app


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5001, help="监听端口（默认 5001）")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app = create_app()
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
