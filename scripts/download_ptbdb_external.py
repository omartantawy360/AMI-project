"""Download patient-balanced PTB Diagnostic (ptbdb) signals & build manifest CSV."""

from __future__ import annotations

import concurrent.futures
import csv
import pathlib
import urllib.request
from typing import Dict, List


BASE_URL = "https://physionet.org/files/ptbdb/1.0.0/"
OUT_DIR = pathlib.Path("data/external/ptbdb")


def parse_hea(hea_path: pathlib.Path) -> Dict[str, str]:
    text = hea_path.read_text(errors="ignore")
    reason = "unknown"
    for line in text.splitlines():
        if "Reason for admission:" in line:
            reason = line.split("Reason for admission:", 1)[1].strip()
            break
    patient = hea_path.parent.name
    rel = f"{patient}/{hea_path.stem}"
    return {"record": rel, "patient_id": patient, "reason": reason}


def select_balanced_records() -> List[Dict[str, str]]:
    hea_files = sorted(OUT_DIR.rglob("*.hea"))
    rows = [parse_hea(p) for p in hea_files]

    selected: List[Dict[str, str]] = []
    seen_mi_patients = set()
    for r in rows:
        reason = r["reason"]
        if reason in ("n/a", "unknown"):
            continue
        if reason == "Myocardial infarction":
            # Take 1 representative recording per MI patient for balanced external test + fast download
            if r["patient_id"] in seen_mi_patients:
                continue
            seen_mi_patients.add(r["patient_id"])
            r["label_binary"] = "1"
            r["group"] = "MI"
            selected.append(r)
        elif reason == "Healthy control":
            # Keep all healthy control recordings (only 80 across 52 controls)
            r["label_binary"] = "0"
            r["group"] = "NORM"
            selected.append(r)
        else:
            # Keep all non-MI cardiac confounders (BBB, Cardiomyopathy, Hypertrophy, etc.)
            r["label_binary"] = "0"
            r["group"] = "OTHER_CARDIAC"
            selected.append(r)
    return selected


def download_one(rec: str) -> str:
    import time
    dat_path = OUT_DIR / f"{rec}.dat"
    if dat_path.exists() and dat_path.stat().st_size > 0:
        return rec
    url = f"{BASE_URL}{rec}.dat"
    last_exc = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CardioGuard-Research/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            dat_path.write_bytes(data)
            return rec
        except Exception as exc:
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    raise last_exc


def main():
    selected = select_balanced_records()
    manifest_path = OUT_DIR / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["record", "patient_id", "reason", "label_binary", "group"])
        writer.writeheader()
        writer.writerows(selected)

    print(f"Selected {len(selected)} labeled records across ptbdb. Downloading .dat files...", flush=True)
    done = 0
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(download_one, r["record"]): r["record"] for r in selected}
        for fut in concurrent.futures.as_completed(futs):
            rec = futs[fut]
            try:
                fut.result()
                done += 1
            except Exception as exc:
                failed += 1
                print(f"  [WARN] Failed {rec}: {exc}", flush=True)
            if (done + failed) % 30 == 0 or (done + failed) == len(selected):
                print(f"  Progress: {done}/{len(selected)} downloaded ({failed} failed)", flush=True)

    print(f"[+] Manifest saved to {manifest_path}. Completed {done}/{len(selected)}.", flush=True)


if __name__ == "__main__":
    main()
