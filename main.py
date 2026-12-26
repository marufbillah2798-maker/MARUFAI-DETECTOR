import asyncio, hashlib, hmac, json, os, secrets, sqlite3, tempfile, time, uuid
from fastapi import FastAPI, UploadFile, HTTPException, Depends, Header
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import analyzer

SECRET = os.environ["SECRET_KEY"].encode()
db = sqlite3.connect("data.db", check_same_thread=False)
db.executescript("""CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY, salt BLOB, hash BLOB);
CREATE TABLE IF NOT EXISTS scans(user TEXT, at INTEGER, file TEXT, result TEXT);""")
app = FastAPI(title="MARUF AI DETECTOR")
jobs, tasks = {}, set()
lock = asyncio.Lock()

class Login(BaseModel):
    name: str = Field(min_length=3, max_length=30)
    password: str = Field(min_length=8, max_length=100)

def sign(s): return hmac.new(SECRET, s.encode(), hashlib.sha256).hexdigest()
def pw(p, salt): return hashlib.pbkdf2_hmac("sha256", p.encode(), salt, 200_000)
def token(name):
    body = f"{name.encode().hex()}.{int(time.time()) + 86400}"
    return {"token": f"{body}.{sign(body)}"}

def user(authorization: str = Header("")):
    try:
        n, exp, sig = authorization.removeprefix("Bearer ").split(".")
        assert hmac.compare_digest(sig, sign(f"{n}.{exp}")) and int(exp) > time.time()
        return bytes.fromhex(n).decode()
    except Exception:
        raise HTTPException(401, "Please log in")

@app.post("/api/register")
def register(d: Login):
    salt = secrets.token_bytes(16)
    try:
        with db:
            db.execute("INSERT INTO users VALUES(?,?,?)", (d.name, salt, pw(d.password, salt)))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Name already used")
    return token(d.name)

@app.post("/api/login")
def login(d: Login):
    row = db.execute("SELECT salt,hash FROM users WHERE name=?", (d.name,)).fetchone()
    if not row or not hmac.compare_digest(row[1], pw(d.password, row[0])):
        raise HTTPException(401, "Wrong name or password")
    return token(d.name)

async def save(file, exts, mb):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in exts:
        raise HTTPException(415, "File type not allowed")
    size = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > mb << 20:
                os.unlink(f.name)
                raise HTTPException(413, f"Maximum {mb} MB")
            f.write(chunk)
    return f.name

async def run(fn, path, name, who):
    try:
        async with lock:
            r = await asyncio.to_thread(fn, path)
        r.update(file=name, model=analyzer.MODEL)
        with db:
            db.execute("INSERT INTO scans VALUES(?,?,?,?)", (who, int(time.time()), name, json.dumps(r)))
        return r
    finally:
        os.unlink(path)

@app.post("/api/analyze/photo")
async def photo(file: UploadFile, who: str = Depends(user)):
    path = await save(file, {".jpg", ".jpeg", ".png", ".webp"}, 15)
    try:
        return await run(analyzer.photo, path, file.filename, who)
    except Exception:
        raise HTTPException(422, "Could not analyze this image")

@app.post("/api/analyze/video")
async def video(file: UploadFile, who: str = Depends(user)):
    path = await save(file, {".mp4", ".mov", ".webm"}, 50)
    jid = uuid.uuid4().hex
    jobs[jid] = {"user": who, "status": "processing"}
    async def work():
        try:
            jobs[jid].update(status="done", result=await run(analyzer.video, path, file.filename, who))
        except Exception:
            jobs[jid]["status"] = "failed"
    t = asyncio.create_task(work())
    tasks.add(t)
    t.add_done_callback(tasks.discard)
    return {"job_id": jid}

@app.get("/api/jobs/{jid}")
def job(jid: str, who: str = Depends(user)):
    j = jobs.get(jid)
    if not j or j["user"] != who:
        raise HTTPException(404, "Job not found, upload again")
    return j

@app.get("/api/history")
def history(who: str = Depends(user)):
    rows = db.execute("SELECT at,result FROM scans WHERE user=? ORDER BY at DESC LIMIT 20", (who,))
    return [{"at": a, **json.loads(r)} for a, r in rows]

@app.get("/api/health")
def health():
    return {"status": "ok", "model": analyzer.MODEL}

app.mount("/", StaticFiles(directory="static", html=True))
