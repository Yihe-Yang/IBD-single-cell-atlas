"""Check the staged Git file list and block obvious sensitive literals. Not a substitute for human review."""
from pathlib import Path
import subprocess, re
root=Path(__file__).resolve().parent
tracked=subprocess.check_output(["git","-C",str(root),"diff","--cached","--name-only","-z"]).decode().strip("\0").split("\0")
allowed={"README.md","CODE_SNAPSHOT.md",".gitignore","verify_code_only.py"}
for n in tracked:
    if not n: continue
    p=Path(n)
    if n not in allowed and not (len(p.parts)==2 and p.parts[0]=="scripts" and p.suffix in {".py",".R"}):
        raise SystemExit("STOP: unexpected staged file: "+n)
    text=subprocess.check_output(["git","-C",str(root),"show",":"+n]).decode("utf-8")
    if n!="verify_code_only.py" and re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{20,}",text):
        raise SystemExit("STOP: possible credential: "+n)
print("Allowed staged paths:",len([n for n in tracked if n]))
print("File allow-list and basic credential scan: PASS. Manually inspect git diff --cached before push.")
