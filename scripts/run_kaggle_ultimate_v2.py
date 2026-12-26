"""Ischa (CardioGuard) — Resumable Kaggle Ultimate v2 GPU Runner.

Runs end-to-end on Kaggle GPU (NvidiaTeslaT4):
  1. Installs lightweight runtime packages (omegaconf, huggingface_hub, wfdb, xgboost)
  2. Locates attached PTB-XL & Chapman datasets under /kaggle/input
  3. Downloads & extracts Figshare ACS/OMI via dynamic Figshare API v2 (article 29925314,
     fallback: CSV.zip=62951134, ECG_row_data.zip=62951395)
  4. Downloads wanglab/ecg-fm (mimic_iv_ecg_finetuned.pt) & extracts 12-Lead teacher
  5. Trains M7 (Inception1D 4L), M8 (XResNet1D101 12L), M9 (CODE-ResNet1D 12L)
  6. Runs Super-Ensemble v2 + Joint PTB-XL/ACS-OMI Cross-Lead Distillation (4L + 1L)
  7. Runs 6-Benchmark Hardware Readiness Stress Test
  8. Packages all outputs + run_v2.log into /kaggle/working/ISCHA_ULTIMATE_V2.zip

Streams stdout+stderr to both console and /kaggle/working/run_v2.log and skips
any step whose output artifact already exists so runs are safely resumable.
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
LOG_PATH = WORK_DIR / "run_v2.log"

ECGFM_OUT = WORK_DIR / "v2_ecgfm_out"
TEACH_OUT = WORK_DIR / "v2_teachers_out"
DISTILL_OUT = WORK_DIR / "v2_distill_out"
STRESS_OUT = WORK_DIR / "v2_stress_out"
ECGFM_CKPT = Path("/tmp/mimic_iv_ecg_finetuned.pt")

FIGSHARE_ARTICLE_API = "https://api.figshare.com/v2/articles/29925314/files"
FIGSHARE_FALLBACK_URLS = {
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


def run_step(
    title: str,
    cmd: list[str],
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 72)
    log(f"  {title}")
    log("=" * 72)
    log("CMD: " + " ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        cwd=cwd,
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
        raise RuntimeError(f"Step failed with exit code {rc}: {title}")


def find_file(name: str, roots: list[str]) -> str:
    for root in roots:
        hits = glob.glob(f"{root}/**/{name}", recursive=True)
        if hits:
            return hits[0]
    return ""


def resolve_figshare_urls() -> dict[str, str]:
    urls = dict(FIGSHARE_FALLBACK_URLS)
    try:
        req = urllib.request.Request(
            FIGSHARE_ARTICLE_API,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            files = json.loads(resp.read().decode("utf-8"))
        for entry in files:
            name = entry.get("name", "")
            dl = entry.get("download_url", "")
            if name in FIGSHARE_FALLBACK_URLS and dl:
                urls[name] = dl
        log(f"[DATA] Resolved Figshare API URLs: {urls}")
    except Exception as exc:
        log(f"[!] Figshare API lookup failed ({exc}); using verified fallback URLs: {urls}")
    return urls


def download_file(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("wget") is not None:
        try:
            run_step(
                f"{label} (wget)",
                ["wget", "-q", "--tries=3", "--timeout=60", "-O", str(dest), url],
            )
            if dest.exists() and dest.stat().st_size > 0:
                return
        except RuntimeError as exc:
            log(f"[!] wget failed ({exc}); falling back to curl...")
    run_step(
        f"{label} (curl)",
        ["curl", "-fSL", "--retry", "3", "-A", "Mozilla/5.0", url, "-o", str(dest)],
    )


def ensure_acs_omi() -> None:
    csv_train = ACS_DIR / "CSV" / "train.csv"
    row_dir = ACS_DIR / "row_data"
    if csv_train.exists() and row_dir.exists():
        log(f"[SKIP] ACS/OMI already extracted at {ACS_DIR}")
        return

    ACS_DIR.mkdir(parents=True, exist_ok=True)
    urls = resolve_figshare_urls()
    for fname in ("CSV.zip", "ECG_row_data.zip"):
        zpath = Path(f"/tmp/acs_{fname}")
        download_file(urls[fname], zpath, f"STEP 3: Download Figshare ACS/OMI {fname}")
        log(f"[DATA] Extracting {zpath} ({zpath.stat().st_size / 1e6:.1f} MB) -> {ACS_DIR}")
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ACS_DIR)
        zpath.unlink(missing_ok=True)

    assert csv_train.exists(), f"Expected {csv_train} after extraction!"
    assert row_dir.exists(), f"Expected {row_dir} after extraction!"
    log(f"[DATA] ACS/OMI verified ready at {ACS_DIR}")


def ensure_ecgfm_ckpt() -> None:
    if ECGFM_CKPT.exists() and ECGFM_CKPT.stat().st_size >= 10_000_000:
        log(f"[SKIP] ECG-FM checkpoint ready: {ECGFM_CKPT} ({ECGFM_CKPT.stat().st_size / 1e6:.1f} MB)")
        return

    log("[MODEL] Downloading wanglab/ecg-fm mimic_iv_ecg_finetuned.pt...")
    try:
        from huggingface_hub import hf_hub_download

        dl_path = hf_hub_download(
            repo_id="wanglab/ecg-fm",
            filename="mimic_iv_ecg_finetuned.pt",
            local_dir="/tmp",
        )
        if Path(dl_path) != ECGFM_CKPT and Path(dl_path).exists():
            shutil.copy2(dl_path, ECGFM_CKPT)
    except Exception as exc:
        log(f"[!] huggingface_hub fallback to urllib: {exc}")
        urllib.request.urlretrieve(
            "https://huggingface.co/wanglab/ecg-fm/resolve/main/mimic_iv_ecg_finetuned.pt",
            str(ECGFM_CKPT),
        )
    log(f"[MODEL] ECG-FM ready: {ECGFM_CKPT} ({ECGFM_CKPT.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    import torch

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    log("=" * 72)
    log("  ISCHA ULTIMATE v2 GPU RUNNER (RESUMABLE)")
    log(f"  REPO_DIR={REPO_DIR} | LOG_PATH={LOG_PATH}")
    log("=" * 72)
    log(f"[GPU] CUDA available={torch.cuda.is_available()} | count={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        log(f"[GPU] Device 0: {torch.cuda.get_device_name(0)}")

    # 1. Install lightweight runtime dependencies
    run_step(
        "STEP 1: Install Runtime Packages",
        [sys.executable, "-m", "pip", "install", "-q", "omegaconf", "huggingface_hub", "wfdb", "xgboost"],
    )

    py_env = dict(os.environ)
    py_env["PYTHONPATH"] = f"{REPO_DIR / 'src'}:{REPO_DIR}"
    py_env["PYTHONWARNINGS"] = "ignore"

    # 2. Locate attached PTB-XL & Chapman datasets
    ptb_hits = glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
    if not ptb_hits:
        raise FileNotFoundError("ptbxl_database.csv not found under /kaggle/input!")
    ptbxl_dir = str(Path(ptb_hits[0]).parent)
    log(f"[DATA] PTB-XL: {ptbxl_dir}")

    chap_dir = ""
    chap_wfdb = glob.glob("/kaggle/input/**/WFDBRecords", recursive=True)
    if chap_wfdb:
        chap_dir = str(Path(chap_wfdb[0]).parent)
    else:
        chap_hits = glob.glob("/kaggle/input/**/chapman*", recursive=True)
        if chap_hits and os.path.isdir(chap_hits[0]):
            chap_dir = chap_hits[0]
    log(f"[DATA] Chapman: {chap_dir or 'NOT FOUND (skipping)'}")

    # 3. Download & extract Figshare ACS/OMI via dynamic API v2
    ensure_acs_omi()

    # 4. Download wanglab/ecg-fm & extract 12-Lead teacher predictions
    ecgfm_npz = ECGFM_OUT / "ecgfm_teacher_predictions.npz"
    if ecgfm_npz.exists():
        log(f"[SKIP] STEP 4: ECG-FM teacher predictions already exist at {ecgfm_npz}")
    else:
        ensure_ecgfm_ckpt()
        run_step(
            "STEP 4: Extract 12-Lead wanglab/ecg-fm Teacher",
            [
                sys.executable, "-m", "scripts.extract_ecgfm_teacher",
                "--ptbxl-dir", ptbxl_dir,
                "--acs-omi-dir", str(ACS_DIR),
                "--ckpt-path", str(ECGFM_CKPT),
                "--batch-size", "48",
                "--probe-epochs", "20",
                "--output-dir", str(ECGFM_OUT),
            ],
            env=py_env,
            cwd=str(REPO_DIR),
        )

    # 5. Train M7 (Inception1D 4L), M8 (XResNet1D101 12L), M9 (CODE-ResNet1D 12L)
    chap_args = ["--chapman-dir", chap_dir] if chap_dir else []
    leads_12 = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
    teach_models_dir = TEACH_OUT / "models"

    teacher_jobs = [
        (
            "STEP 5A: Train M7 (Inception1D 4-Lead)",
            teach_models_dir / "inception1d_multicohort_I_II_V2_V5_500hz_best.pt",
            [
                sys.executable, "-m", "scripts.train_multi_cohort_acs_omi_gpu",
                "--arch", "inception1d", "--sampling-mode", "soft_balanced",
                "--ptbxl-dir", ptbxl_dir, "--acs-omi-dir", str(ACS_DIR), *chap_args,
                "--leads", "I,II,V2,V5", "--sampling-rate", "500",
                "--epochs", "14", "--stage2-finetune-epochs", "4", "--batch-size", "64",
                "--output-dir", str(TEACH_OUT),
            ],
        ),
        (
            "STEP 5B: Train M8 (XResNet1D101 12-Lead Privileged Teacher)",
            teach_models_dir / "xresnet1d101_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt",
            [
                sys.executable, "-m", "scripts.train_multi_cohort_acs_omi_gpu",
                "--arch", "xresnet1d101", "--sampling-mode", "soft_balanced",
                "--ptbxl-dir", ptbxl_dir, "--acs-omi-dir", str(ACS_DIR), *chap_args,
                "--leads", leads_12, "--sampling-rate", "500",
                "--epochs", "12", "--stage2-finetune-epochs", "4", "--batch-size", "48",
                "--output-dir", str(TEACH_OUT),
            ],
        ),
        (
            "STEP 5C: Train M9 (CODE-ResNet1D 12-Lead Privileged Teacher)",
            teach_models_dir / "code_resnet1d_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt",
            [
                sys.executable, "-m", "scripts.train_multi_cohort_acs_omi_gpu",
                "--arch", "code_resnet1d", "--sampling-mode", "soft_balanced",
                "--ptbxl-dir", ptbxl_dir, "--acs-omi-dir", str(ACS_DIR), *chap_args,
                "--leads", leads_12, "--sampling-rate", "500",
                "--epochs", "12", "--stage2-finetune-epochs", "4", "--batch-size", "48",
                "--output-dir", str(TEACH_OUT),
            ],
        ),
    ]
    for title, expected_ckpt, cmd in teacher_jobs:
        if expected_ckpt.exists():
            log(f"[SKIP] {title} — checkpoint exists: {expected_ckpt}")
        else:
            run_step(title, cmd, env=py_env, cwd=str(REPO_DIR))

    # 6. Super-Ensemble v2 -> Joint PTB-XL + ACS/OMI Distillation (4L Chest + 1L Wrist)
    stu_ckpt = DISTILL_OUT / "models" / "edge_student_distilled_I_II_V2_V5_500hz_best.pt"
    wrist_ckpt = DISTILL_OUT / "models" / "edge_student_distilled_I_500hz_best.pt"
    if stu_ckpt.exists() and wrist_ckpt.exists():
        log(f"[SKIP] STEP 6: Distilled student checkpoints already exist: {stu_ckpt}, {wrist_ckpt}")
    else:
        search_roots = ["/kaggle/input", str(TEACH_OUT)]
        ckpt_specs = [
            ("--m1-ckpt", "siamese_delta_I_II_V2_100hz_best.pt"),
            ("--m2-ckpt", "siamese_delta_I_II_V2_V5_500hz_best.pt"),
            ("--m3-ckpt", "wearable_3lead_500hz_resnet_best.pt"),
            ("--m5-ckpt", "resnet_se_multicohort_I_II_V2_V5_500hz_best.pt"),
            ("--m7-ckpt", "inception1d_multicohort_I_II_V2_V5_500hz_best.pt"),
            ("--m8-ckpt", "xresnet1d101_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt"),
            ("--m9-ckpt", "code_resnet1d_multicohort_I_II_III_aVR_aVL_aVF_V1_V2_V3_V4_V5_V6_500hz_best.pt"),
        ]
        model_flags: list[str] = []
        for flag, fname in ckpt_specs:
            found = find_file(fname, search_roots)
            if found:
                log(f"[TEACHER] {flag} -> {found}")
                model_flags.extend([flag, found])
            else:
                log(f"[!] Missing optional {flag}: {fname}")

        run_step(
            "STEP 6: Super-Ensemble v2 + Joint Cross-Lead Distillation",
            [
                sys.executable, "-m", "scripts.build_super_ensemble_and_distill",
                "--ptbxl-dir", ptbxl_dir,
                "--acs-omi-dir", str(ACS_DIR),
                "--ecgfm-npz", str(ecgfm_npz),
                *model_flags,
                "--include-clinical-xgb",
                "--distill-wrist",
                "--student-leads", "I,II,V2,V5",
                "--student-base-channels", "24",
                "--distill-epochs", "18",
                "--output-dir", str(DISTILL_OUT),
            ],
            env=py_env,
            cwd=str(REPO_DIR),
        )

    # 7. 6-Benchmark Hardware Readiness Stress Test on v2 Distilled Students
    stress_cmd = [
        sys.executable, "-m", "scripts.run_hardware_readiness_stress_test",
        "--ptbxl-dir", ptbxl_dir,
        "--acs-omi-dir", str(ACS_DIR),
        "--student-ckpt", str(stu_ckpt),
        "--output-dir", str(STRESS_OUT),
    ]
    if wrist_ckpt.exists():
        stress_cmd.extend(["--wrist-ckpt", str(wrist_ckpt)])
    run_step("STEP 7: 6-Benchmark Hardware Readiness Stress Test", stress_cmd, env=py_env, cwd=str(REPO_DIR))

    # 8. Package everything + run_v2.log into /kaggle/working/ISCHA_ULTIMATE_V2.zip
    zip_out = WORK_DIR / "ISCHA_ULTIMATE_V2.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in (ECGFM_OUT, TEACH_OUT, DISTILL_OUT, STRESS_OUT):
            if folder.exists():
                for p in folder.rglob("*"):
                    if p.is_file():
                        zf.write(p, arcname=str(p.relative_to(WORK_DIR)))
        if LOG_PATH.exists():
            zf.write(LOG_PATH, arcname=LOG_PATH.name)
    log(f"\nALL DONE! READY: {zip_out} ({zip_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
