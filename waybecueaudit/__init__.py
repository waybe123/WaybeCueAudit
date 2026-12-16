from pathlib import Path
import hashlib, json, time, os, sys, sqlite3, logging
from io import BytesIO
import psutil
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
            "select rowid,name||case when error is not null then ' · failed' when result is null then ' · queued' else printf(' · %.2f s',seconds) end from jobs order by rowid desc"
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
        if st.button("Run pending / retry failed"):
            for (j,) in db.execute(
                "select rowid from jobs where result is null order by rowid"
            ).fetchall():
                name, data, o = db.execute(
                    "select name,data,options from jobs where rowid=?", (j,)
                ).fetchone()
                start = time.perf_counter()
                try:
                    with st.spinner(name):
                        r = process(name, data, json.loads(o))
                    db.execute(
                        "update jobs set result=?,seconds=?,error=null where rowid=?",
                        (r, time.perf_counter() - start, j),
                    )
                except Exception as e:
                    logging.exception("Processing failed")
                    db.execute("update jobs set error=? where rowid=?", (str(e), j))
                db.commit()
            st.rerun()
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
                preview(st, data, name, z, json.loads(o), str(i))
        with st.expander("Job settings"):
            st.json(o)
