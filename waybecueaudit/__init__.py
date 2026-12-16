from pathlib import Path
import hashlib, json, time, os, sys, sqlite3, logging
from io import BytesIO
import psutil
from . import device

device.activate()
from .engine import run, title, accent, settings, preview, extensions


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*")
    p.add_argument("--options", type=json.loads, default={})
    p.add_argument("--api", action="store_true")
    a = p.parse_args()
    if a.api:
        from flask import Flask, request, send_file, abort

        app = Flask(title)
        app.config.update(MAX_CONTENT_LENGTH=64 * 1024**2, TRUSTED_HOSTS=["127.0.0.1"])

        @app.errorhandler(Exception)
        def handle(error):
            from werkzeug.exceptions import HTTPException

            if isinstance(error, HTTPException):
                return {"error": error.name}, error.code
            logging.exception("Conversion failed")
            return {
                "error": "Cannot process input or settings",
                "type": type(error).__name__,
            }, 422

        @app.post("/convert")
        def convert():
            if request.headers.get("X-Local") != "1":
                abort(403)
            f = request.files["file"]
            return send_file(
                BytesIO(
                    process(
                        f.filename,
                        f.read(),
                        json.loads(request.form.get("options", "{}")),
                    )
                ),
                download_name="results.zip",
                as_attachment=True,
            )

        app.run(host="127.0.0.1", threaded=False)
    elif a.files:
        for f in a.files:
            result = process(f, Path(f).read_bytes(), a.options)
            with Path(f + ".zip").open("xb") as target:
                target.write(result)
    else:
        from streamlit.web import cli

        sys.argv = [
            "streamlit",
            "run",
            str(Path(__file__).with_name("ui.py")),
            "--server.address=127.0.0.1",
            "--browser.gatherUsageStats=false",
            "--theme.base=dark",
        ]
        cli.main()


def process(name: str, data: bytes, opts: dict) -> bytes:
    import zipfile

    if len(data) > 64 * 1024**2 or Path(name).suffix.lower()[1:] not in extensions:
        raise ValueError("Unsupported extension or file exceeds 64 MiB")
    if not isinstance(opts, dict) or opts.get("device", "cpu") not in ("cpu", "cuda"):
        raise ValueError("Invalid options or device")
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in run(data, Path(name).suffix.lower(), opts).items():
            z.writestr(k, v)
    return out.getvalue()


def dashboard():
    import streamlit as st, zipfile

    st.set_page_config(title, layout="wide")
    st.markdown(
        f"<style>.stApp,section[data-testid=stSidebar]{{background:#101621;color:#ecf4ff}}h1,h2,h3,div[data-testid=stMetricValue]{{color:{accent}!important}}button{{border-color:{accent}!important}}</style>",
        unsafe_allow_html=True,
    )
    st.caption("WAYBE    /    LOCAL WORKSPACE")
    st.title(title)
    db = sqlite3.connect(title + ".sqlite")
    db.execute(
        "create table if not exists jobs(name,data,options,result,seconds,error)"
    )
    with st.sidebar:
        st.header("Configuration")
        opts = settings(st)
        st.metric(
            "RAM available", f"{psutil.virtual_memory().available / 2**30:.1f} GB"
        )
        st.download_button("Save preset", json.dumps(opts, indent=2), "preset.json")
        preset = st.file_uploader("Override with saved preset", ["json"])
        if preset:
            try:
                config = json.loads(preset.getvalue())
                if set(config) != set(opts) or any(
                    type(config[k]) is not type(v) for k, v in opts.items()
                ):
                    raise ValueError()
                opts = config
                st.json(opts)
            except Exception:
                st.error("Invalid preset")
                st.stop()
    files = st.file_uploader(
        "Drop files here · 64 MiB each", extensions, accept_multiple_files=True
    )
    if st.button("Add to queue", disabled=not files):
        for f in files:
            if f.size <= 64 * 1024**2:
                db.execute(
                    "insert into jobs(name,data,options) values(?,?,?)",
                    (f.name, f.getvalue(), json.dumps(opts)),
                )
        db.commit()
    jobs = dict(
        db.execute(
            "select rowid,name||case when error='Cancelled' then ' (cancelled)' when error is not null then ' · failed' when result is null then ' · queued' else printf(' · %.2f s',seconds) end from jobs order by rowid desc"
        )
    )
    if not jobs:
        return
    col, body = st.columns([1, 3])
    with col:
        st.subheader("Queue")
        i = st.radio(
            "Select a job", list(jobs), format_func=lambda i: f"{i}   {jobs[i]}"
        )
        from .batch_worker import controls

        controls(st, db, i)
        if st.button("Remove selected job"):
            db.execute("delete from jobs where rowid=?", (i,))
            db.commit()
            st.rerun()
    with body:
        name, data, o, r, _, err = db.execute(
            "select * from jobs where rowid=?", (i,)
        ).fetchone()
        if err:
            st.error(err)
        if r:
            st.download_button("Download original results", r, "results.zip")
            with zipfile.ZipFile(BytesIO(r)) as z:
                preview(
                    st,
                    data,
                    name,
                    z,
                    json.loads(o),
                    hashlib.sha256(data + o.encode() + str(i).encode()).hexdigest(),
                )
        with st.expander("Job settings"):
            st.json(o)
