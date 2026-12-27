"""Resumable Kaggle GPU Runner for Ischa v4 Ultimate Suite.

Reuses all pre-computed v2/v3 teachers (`ecgfm_teacher_predictions.npz`, M1..M9,
and `ecgfounder_teacher_predictions.npz` if cached) found under /kaggle/working,
/kaggle/input, or /tmp. Extracts `PKUDigitalHealth/ECGFounder` (10M+ ECGs, 12L+1L)
automatically when missing, runs the complete Ischa v4 suite (ST fix, Multimodal,
Personal Baseline, Conformal Gate, Culprit Artery + VF/VT, Arrhythmia Co-Screen,
Virtual 12-Lead), and packages `/kaggle/working/ISCHA_ULTIMATE_V4.zip`.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

REPO_DIR = Path(__file__).resolve().parents[1]
ACS_DIR = Path("/tmp/acs_omi")
WORK_DIR = Path("/kaggle/working")
LOG_PATH = WORK_DIR / "run_v4.log"
V4_OUT = WORK_DIR / "v4_out"
EF_OUT = WORK_DIR / "v4_ecgfounder_out"
ECGFM_OUT = WORK_DIR / "v2_ecgfm_out"
TEACH_OUT = WORK_DIR / "v2_teachers_out"
ECGFM_CKPT = Path("/tmp/mimic_iv_ecg_finetuned.pt")

FIGSHARE_API = "https://api.figshare.com/v2/articles/29925314/files"
FIGSHARE_FALLBACK = {
    "CSV.zip": "https://ndownloader.figshare.com/files/62951134",
    "ECG_row_data.zip": "https://ndownloader.figshare.com/files/62951395",
}


def log(msg: str) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    line = msg if msg.endswith("\n") else msg + "\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def run_step(title: str, cmd: list[str], env: dict[str, str] | None = None, cwd: str | None = None) -> None:
    log("\n" + "=" * 72)
    log(f"  {title}")
    log("=" * 72)
    log("CMD: " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, cwd=cwd
    )
    assert proc.stdout is not None
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Step failed (rc={rc}): {title}")


def find_file(name: str, roots: list[str]) -> str:
    for root in roots:
        hits = glob.glob(f"{root}/**/{name}", recursive=True)
        if hits:
            return hits[0]
    return ""


def ensure_acs_omi() -> None:
    if (ACS_DIR / "CSV" / "train.csv").exists() and (ACS_DIR / "row_data").exists():
        log(f"[SKIP] ACS/OMI already extracted at {ACS_DIR}")
        return
    ACS_DIR.mkdir(parents=True, exist_ok=True)
    urls = dict(FIGSHARE_FALLBACK)
    try:
        req = urllib.request.Request(FIGSHARE_API, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            for entry in json.loads(resp.read().decode("utf-8")):
                if entry.get("name") in urls and entry.get("download_url"):
                    urls[entry["name"]] = entry["download_url"]
    except Exception as exc:
        log(f"[!] Figshare API fallback ({exc})")

    for fname in ("CSV.zip", "ECG_row_data.zip"):
        zpath = Path(f"/tmp/acs_{fname}")
        if shutil.which("wget") is not None:
            run_step(f"Download ACS/OMI {fname}", ["wget", "-q", "--tries=3", "--timeout=60", "-O", str(zpath), urls[fname]])
        else:
            run_step(f"Download ACS/OMI {fname}", ["curl", "-fSL", "--retry", "3", "-A", "Mozilla/5.0", urls[fname], "-o", str(zpath)])
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ACS_DIR)
        zpath.unlink(missing_ok=True)


def main() -> None:
    import torch

    log(f"[GPU] CUDA={torch.cuda.is_available()} | count={torch.cuda.device_count()}")
    run_step("STEP 1: Install Runtime Packages", [sys.executable, "-m", "pip", "install", "-q", "omegaconf", "huggingface_hub", "wfdb", "xgboost"])

    py_env = dict(os.environ)
    py_env["PYTHONPATH"] = f"{REPO_DIR / 'src'}:{REPO_DIR}"
    py_env["PYTHONWARNINGS"] = "ignore"

    ptb_hits = glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
    if not ptb_hits:
        raise FileNotFoundError("ptbxl_database.csv not found under /kaggle/input!")
    ptbxl_dir = str(Path(ptb_hits[0]).parent)
    chap_wfdb = glob.glob("/kaggle/input/**/WFDBRecords", recursive=True)
    chap_dir = str(Path(chap_wfdb[0]).parent) if chap_wfdb else ""
    chap_args = ["--chapman-dir", chap_dir] if chap_dir else []

    ensure_acs_omi()
    search_roots = ["/kaggle/working", "/kaggle/input", "/tmp"]

    # Auto-reuse or compute ECGFounder (10M+ ECGs, 12L + 1L)
    ef_npz = find_file("ecgfounder_teacher_predictions.npz", search_roots)
    if ef_npz:
        log(f"[REUSE] Found ECGFounder predictions: {ef_npz}")
    else:
        run_step(
            "STEP 2: Extract 10M-ECG PKUDigitalHealth/ECGFounder (12-Lead + 1-Lead) Teacher",
            [
                sys.executable, "-m", "scripts.extract_ecgfounder_teacher",
                "--ptbxl-dir", ptbxl_dir,
                "--acs-omi-dir", str(ACS_DIR),
                "--batch-size", "64",
                "--probe-epochs", "20",
                "--output-dir", str(EF_OUT),
            ],
            env=py_env, cwd=str(REPO_DIR),
        )
        ef_npz = str(EF_OUT / "ecgfounder_teacher_predictions.npz")

    # Auto-reuse or compute wanglab/ecg-fm
    ecgfm_npz = find_file("ecgfm_teacher_predictions.npz", search_roots)
    if ecgfm_npz:
        log(f"[REUSE] Found ECG-FM teacher predictions: {ecgfm_npz}")
    else:
        if not ECGFM_CKPT.exists() or ECGFM_CKPT.stat().st_size < 10_000_000:
            from huggingface_hub import hf_hub_download

            dl = hf_hub_download(repo_id="wanglab/ecg-fm", filename="mimic_iv_ecg_finetuned.pt", local_dir="/tmp")
            if Path(dl) != ECGFM_CKPT and Path(dl).exists():
                shutil.copy2(dl, ECGFM_CKPT)
        run_step(
            "STEP 2b: Extract 12-Lead wanglab/ecg-fm Teacher",
            [
                sys.executable, "-m", "scripts.extract_ecgfm_teacher",
                "--ptbxl-dir", ptbxl_dir, "--acs-omi-dir", str(ACS_DIR),
                "--ckpt-path", str(ECGFM_CKPT), "--batch-size", "48", "--probe-epochs", "20",
                "--output-dir", str(ECGFM_OUT),
            ],
            env=py_env, cwd=str(REPO_DIR),
        )
        ecgfm_npz = str(ECGFM_OUT / "ecgfm_teacher_predictions.npz")

    # Auto-reuse or train M7, M8, M9
    leads_12 = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
    for label, fname, arch, lds, eps, bs in [
        ("M7", "inception1d_multicohort_I_II_V2_V5_500hz_best.pt", "inception1d", "I,II,V2,V5", "14", "64"),
        ("M8", "xresnet1d101_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt", "xresnet1d101", leads_12, "12", "48"),
        ("M9", "code_resnet1d_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt", "code_resnet1d", leads_12, "12", "48"),
    ]:
        found = find_file(fname, search_roots)
        if found:
            log(f"[REUSE] {label} -> {found}")
        else:
            run_step(
                f"Train {label} ({arch})",
                [
                    sys.executable, "-m", "scripts.train_multi_cohort_acs_omi_gpu",
                    "--arch", arch, "--sampling-mode", "soft_balanced",
                    "--ptbxl-dir", ptbxl_dir, "--acs-omi-dir", str(ACS_DIR), *chap_args,
                    "--leads", lds, "--sampling-rate", "500",
                    "--epochs", eps, "--stage2-finetune-epochs", "4", "--batch-size", bs,
                    "--output-dir", str(TEACH_OUT),
                ],
                env=py_env, cwd=str(REPO_DIR),
            )

    ckpt_flags: list[str] = []
    for flag, fname in [
        ("--m1-ckpt", "siamese_delta_I_II_V2_100hz_best.pt"),
        ("--m2-ckpt", "siamese_delta_I_II_V2_V5_500hz_best.pt"),
        ("--m3-ckpt", "wearable_3lead_500hz_resnet_best.pt"),
        ("--m5-ckpt", "resnet_se_multicohort_I_II_V2_V5_500hz_best.pt"),
        ("--m7-ckpt", "inception1d_multicohort_I_II_V2_V5_500hz_best.pt"),
        ("--m8-ckpt", "xresnet1d101_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt"),
        ("--m9-ckpt", "code_resnet1d_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt"),
    ]:
        hit = find_file(fname, search_roots)
        if hit:
            ckpt_flags.extend([flag, hit])
            log(f"[TEACHER] {flag} -> {hit}")

    run_step(
        "STEP 3: Run Ischa v4 Ultimate Suite (10-Teacher + ST Fix + Conformal + Culprit + AFib + V12L)",
        [
            sys.executable, "-m", "scripts.train_ischa_v4_ultimate",
            "--ptbxl-dir", ptbxl_dir,
            "--acs-omi-dir", str(ACS_DIR),
            "--ecgfm-npz", ecgfm_npz,
            "--ecgfounder-npz", ef_npz,
            *ckpt_flags,
            "--include-clinical-xgb",
            "--student-leads", "I,II,V2,V5",
            "--student-base-channels", "32",
            "--distill-epochs", "30",
            "--delta-epochs", "20",
            "--multitask-epochs", "25",
            "--v12l-epochs", "12",
            "--conformal-alpha", "0.08",
            "--output-dir", str(V4_OUT),
        ],
        env=py_env, cwd=str(REPO_DIR),
    )

    zip_out = WORK_DIR / "ISCHA_ULTIMATE_V4.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if V4_OUT.exists():
            for p in V4_OUT.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(WORK_DIR)))
        ef_metrics = EF_OUT / "ecgfounder_teacher_metrics.json"
        if ef_metrics.exists():
            zf.write(ef_metrics, arcname=str(ef_metrics.relative_to(WORK_DIR)))
        if LOG_PATH.exists():
            zf.write(LOG_PATH, arcname=LOG_PATH.name)
    log(f"\nALL DONE! READY: {zip_out} ({zip_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
