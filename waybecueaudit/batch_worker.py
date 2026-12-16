"""Single local worker. Only the parent writes queue state."""

import json, sqlite3, sys, subprocess, os, time
from pathlib import Path
from tempfile import TemporaryDirectory
from .engine import title


def worker(job: int, path: Path):
    from . import process

    with sqlite3.connect(title + ".sqlite") as db:
        name, data, opts = db.execute(
            "select name,data,options from jobs where rowid=?", (job,)
        ).fetchone()
    try:
        path.write_bytes(process(name, data, json.loads(opts)))
    except Exception as exc:
        path.with_suffix(".error").write_text(str(exc), encoding="utf8")
        raise


def controls(st, db, chosen):
    state = st.session_state

    def start(preferred=None):
        row = db.execute(
            "select rowid,name from jobs where result is null and error is null order by (rowid=?) desc,rowid limit 1",
            (preferred,),
        ).fetchone()
        if not row:
            return
        folder = TemporaryDirectory(prefix="waybe-")
        target = Path(folder.name) / "result.zip"
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                __package__ + ".batch_worker",
                str(row[0]),
                str(target),
            ],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        state.active = (row, folder, target, child, time.monotonic())

    if "active" not in state:
        if st.button("Run pending / retry failed"):
            db.execute(
                "update jobs set error=null where result is null and coalesce(error,'')!='Cancelled'"
            )
            db.commit()
            start()
            st.rerun()
        if st.button("Resume selected"):
            db.execute("update jobs set error=null where rowid=?", (chosen,))
            db.commit()
            start(chosen)
            st.rerun()
        return False
    (job, name), folder, target, child, t = state.active
    st.info(f"Processing {name}")
    pause = st.button("Pause batch")
    cancel = st.button("Cancel current")
    if pause or cancel:
        if child.poll() is None:
            child.terminate()
            child.wait()
        if cancel:
            db.execute("update jobs set error='Cancelled' where rowid=?", (job,))
    elif child.poll() is None:
        time.sleep(0.5)
        st.rerun()
    elif child.returncode == 0:
        db.execute(
            "update jobs set result=?,seconds=?,error=null where rowid=?",
            (target.read_bytes(), time.monotonic() - t, job),
        )
    else:
        err = target.with_suffix(".error")
        db.execute(
            "update jobs set error=? where rowid=?",
            (
                (err.read_text(encoding="utf8") if err.exists() else "Worker failed"),
                job,
            ),
        )
    db.commit()
    folder.cleanup()
    del state.active
    if not pause:
        start()
    st.rerun()


if __name__ == "__main__":
    worker(int(sys.argv[1]), Path(sys.argv[2]))
