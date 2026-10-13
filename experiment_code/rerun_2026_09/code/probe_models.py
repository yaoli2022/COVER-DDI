import json, os, sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import clients

out_dir = os.path.join(HERE, "..", "probes"); os.makedirs(out_dir, exist_ok=True)
ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
res = clients.probe()
path = os.path.join(out_dir, f"probe_{ts}.json")
json.dump({"probed_at_utc": ts, "temperature": clients.TEMPERATURE, "max_tokens": clients.MAX_TOKENS, "models": res},
          open(path, "w"), indent=2)
for k, v in res.items():
    print(f"{k:11s} {v['requested']:45s} -> {v.get('served')}  {'' if v['ok'] else 'ERROR ' + v.get('error','')}")
print("wrote", path)
