import subprocess
try:
    print("Starting uvicorn...")
    p = subprocess.Popen(['uv', 'run', 'uvicorn', 'app.fast_api_app:app', '--host', '127.0.0.1', '--port', '8080'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, _ = p.communicate(timeout=10)
        print("EXITED WITH:", p.returncode)
        print(out.decode('utf-8', errors='replace'))
    except subprocess.TimeoutExpired:
        print("TIMEOUT (Server is probably running fine!)")
        p.kill()
        out, _ = p.communicate()
        print(out.decode('utf-8', errors='replace'))
except Exception as e:
    print("ERROR:", e)
