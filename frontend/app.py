# frontend/app.py

import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import streamlit as st
import httpx
import pandas as pd
import time
import threading
import psutil

from json_parser import parse_uploaded_file
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
HTTP_TIMEOUT = 300

st.set_page_config(
    page_title="CVE Severity Classifier",
    layout="wide",
)

st.title("CVE Severity Classifier")
st.caption("Klasifikasi tingkat keparahan CVE — DistilBERT · ModernBERT · SecureBERT | Prodi TRI SV UGM")

# ── Helpers ───────────────────────────────────────────────────────────────────

SEVERITY_COLOR = {
    "CRITICAL": "#c0392b",
    "HIGH":     "#e67e22",
    "MEDIUM":   "#2980b9",
    "LOW":      "#27ae60",
    "ERROR":    "#7f8c8d",
}

def badge(sev: str) -> str:
    c = SEVERITY_COLOR.get(sev, "#7f8c8d")
    return (f'<span style="background:{c};color:#fff;padding:2px 12px;'
            f'border-radius:10px;font-size:12px;font-weight:500">{sev}</span>')

@st.cache_data(ttl=5)
def call_health() -> dict | None:
    try:
        r = httpx.get(f"{BACKEND_URL}/health", timeout=5)
        return r.json()
    except Exception:
        return None

def api_batch(items: list[dict], model_name: str) -> dict | None:
    try:
        r = httpx.post(
            f"{BACKEND_URL}/predict-batch",
            json={"items": items, "model_name": model_name},
            timeout=HTTP_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        detail = ""
        try:    detail = e.response.json().get("detail", str(e))
        except: detail = str(e)
        st.error(f"API error {e.response.status_code}: {detail}")
        return None
    except Exception as e:
        st.error(f"Koneksi gagal: {e}")
        return None

def df_to_items(df: pd.DataFrame) -> list[dict]:
    return [
        {"id": str(i), "description": str(row["description"])}
        for i, row in df.iterrows()
        if str(row.get("description", "")).strip()
    ]

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.subheader("Status API")
    health = call_health()
    if health:
        st.success("Server berjalan — CPU")
        for m in health.get("models_available", []):
            st.markdown(f"- {m}")
    else:
        st.error("Server tidak terhubung.")
        st.code("cd backend\nuvicorn main:app --port 8000", language="bash")
    st.divider()
    st.caption("Teknologi Rekayasa Internet\nSekolah Vokasi UGM")

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2 = st.tabs(["PREDIKSI CVE", "KOMPARASI BENCHMARK"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload dokumen + Prediksi + Komparasi
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Upload dokumen CVE")
    st.markdown(
        "Upload file format **CSV** atau **JSON**. Deskripsi diekstrak otomatis."
    )

    uploaded = st.file_uploader(
        "Pilih file CSV atau JSON",
        type=["csv", "json"],
        key="file_tab1",
    )

    # ── Parse file ────────────────────────────────────────────────────────────
    df_parsed = None
    if uploaded is not None:
        raw = uploaded.read()
        try:
            df_parsed, msg = parse_uploaded_file(raw, uploaded.name)
            st.success(msg)
            has_label = (
                "true_severity" in df_parsed.columns
                and df_parsed["true_severity"].str.strip().str.len().gt(0).any()
            )
            with st.expander(f"Preview data ({len(df_parsed)} baris)"):
                st.dataframe(df_parsed.head(5), use_container_width=True)
        except ValueError as e:
            st.error(str(e))

    # ── Tampilkan opsi hanya jika file berhasil di-parse ─────────────────────
    if df_parsed is not None:
        st.divider()

        # ── Pilihan mode: satu model atau komparasi ───────────────────────────
        mode = st.radio(
            "Prediksi Model",
            ["Satu model", "Komparasi 3 model (DistilBERT vs ModernBERT vs SecureBERT)"],
            horizontal=True,
            key="mode_tab1",
        )

        # ── Mode: satu model ─────────────────────────────────────────────────
        if mode == "Satu model":
            model_choice = st.selectbox(
                "Pilih model",
                ["SecureBERT", "DistilBERT", "ModernBERT"],
                key="model_single",
            )

            n_rows = len(df_parsed)
            if n_rows > 200:
                n_use = st.slider("Jumlah baris yang diproses", 10, min(500, n_rows), 100, 10)
                df_use = df_parsed.head(n_use).reset_index(drop=True)
            else:
                df_use = df_parsed
                st.info(f"Semua {n_rows} baris akan diproses.")

            if st.button(f"Jalankan prediksi dengan {model_choice}", key="btn_single"):
                items = df_to_items(df_use)
                with st.spinner(f"Memproses {len(items)} baris dengan {model_choice}..."):
                    result = api_batch(items, model_choice)

                if result:
                    df_res = pd.DataFrame(result["results"])

                    # Ringkasan waktu
                    st.success(
                        f"Selesai: **{result['total_items']}** prediksi dalam "
                        f"**{result['total_time_ms']:.0f} ms** · "
                        f"rata-rata **{result['avg_time_ms']:.1f} ms/item**"
                    )

                    # Count per severity
                    counts = df_res["severity"].value_counts()
                    c1, c2, c3, c4 = st.columns(4)
                    for col, sev in zip([c1, c2, c3, c4], ["CRITICAL", "HIGH", "MEDIUM", "LOW"]):
                        col.metric(sev, int(counts.get(sev, 0)))

                    # Akurasi jika ada label
                    if has_label and "true_severity" in df_use.columns:
                        valid = df_use["true_severity"].str.strip().str.len().gt(0)
                        if valid.any():
                            true = df_use.loc[valid, "true_severity"].str.upper().values
                            pred = df_res.loc[valid[valid].index, "severity"].values
                            acc  = (true == pred).mean() * 100
                            st.info(f"Akurasi vs label asli (CVSS): **{acc:.1f}%** dari {valid.sum()} sampel berlabel")

                    # Tabel hasil
                    st.markdown("#### Hasil prediksi")
                    disp = df_res[["id", "description", "severity", "confidence"]].copy()
                    disp["confidence"] = (disp["confidence"] * 100).round(1).astype(str) + "%"
                    if "cve_id" in df_use.columns:
                        disp.insert(0, "cve_id", df_use["cve_id"].values[:len(disp)])
                    st.dataframe(disp, use_container_width=True, hide_index=True)

                    st.download_button(
                        "Download hasil (.csv)",
                        data=df_res.to_csv(index=False),
                        file_name=f"prediksi_{model_choice}.csv",
                        mime="text/csv",
                    )

        # ── Mode: komparasi 3 model ───────────────────────────────────────────
        else:
            max_rows = min(200, len(df_parsed))
            if max_rows > 1:
                n_cmp = st.slider(
                    "Jumlah sampel untuk komparasi",
                    min_value=1,
                    max_value=max_rows,
                    value=min(50, max_rows),
                    step=5 if max_rows >= 5 else 1,
                    key="slider_cmp",
                )
            else:
                n_cmp = max_rows
                st.info(f"Data hanya memiliki {max_rows} baris, seluruh data akan digunakan.")
            df_cmp = df_parsed.head(n_cmp).reset_index(drop=True)
            has_lbl_cmp = (
                "true_severity" in df_cmp.columns
                and df_cmp["true_severity"].str.strip().str.len().gt(0).any()
            )

            st.info(
                f"**{n_cmp} sampel** akan dijalankan pada ketiga model. "
                + ("Label severity tersedia — akurasi akan dihitung." if has_lbl_cmp
                   else "Tidak ada label — hanya komparasi prediksi.")
            )

            if st.button("Bandingkan ketiga model", key="btn_cmp"):
                all_res: dict[str, pd.DataFrame] = {}
                for mname in ["DistilBERT", "ModernBERT", "SecureBERT"]:
                    with st.spinner(f"Memproses {mname}..."):
                        r = api_batch(df_to_items(df_cmp), mname)
                    if r:
                        all_res[mname] = pd.DataFrame(r["results"])
                    else:
                        st.warning(f"{mname} gagal.")

                if not all_res:
                    st.error("Semua model gagal dijalankan.")
                else:
                    # Gabungkan ke satu tabel
                    base = df_cmp[["description"]].copy()
                    if "cve_id" in df_cmp.columns:
                        base.insert(0, "cve_id", df_cmp["cve_id"])
                    if has_lbl_cmp:
                        base["true_severity"] = df_cmp["true_severity"]

                    for mname, df_m in all_res.items():
                        base[f"{mname}_pred"] = df_m["severity"].values
                        base[f"{mname}_conf"] = (df_m["confidence"] * 100).round(1)

                    # ── Ringkasan per model ────────────────────────────────────
                    st.markdown("#### Ringkasan per model")
                    summary = []
                    for mname in all_res:
                        dist = base[f"{mname}_pred"].value_counts().to_dict()
                        row  = {
                            "Model":              mname,
                            "Avg confidence (%)": round(base[f"{mname}_conf"].mean(), 1),
                            "CRITICAL":           dist.get("CRITICAL", 0),
                            "HIGH":               dist.get("HIGH",     0),
                            "MEDIUM":             dist.get("MEDIUM",   0),
                            "LOW":                dist.get("LOW",      0),
                        }
                        if has_lbl_cmp:
                            valid = base["true_severity"].str.strip().str.len().gt(0)
                            if valid.any():
                                correct = (
                                    base.loc[valid, f"{mname}_pred"] ==
                                    base.loc[valid, "true_severity"].str.upper()
                                ).sum()
                                row["Accuracy (%)"] = round(correct / valid.sum() * 100, 1)
                        summary.append(row)

                    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

                    # ── Agreement rate ─────────────────────────────────────────
                    mnames = list(all_res.keys())
                    if len(mnames) == 3:
                        agree = (
                            (base[f"{mnames[0]}_pred"] == base[f"{mnames[1]}_pred"]) &
                            (base[f"{mnames[1]}_pred"] == base[f"{mnames[2]}_pred"])
                        ).sum()
                        pct = agree / len(base) * 100
                        st.info(
                            f"Ketiga model sepakat pada **{agree} dari {len(base)} sampel** ({pct:.1f}%)"
                        )
                    elif len(mnames) == 2:
                        agree = (base[f"{mnames[0]}_pred"] == base[f"{mnames[1]}_pred"]).sum()
                        st.info(f"Kedua model sepakat pada {agree} dari {len(base)} sampel.")

                    # ── Distribusi prediksi ────────────────────────────────────
                    st.markdown("#### Distribusi prediksi per model")
                    dist_rows = []
                    for mname in all_res:
                        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
                            cnt = int((base[f"{mname}_pred"] == sev).sum())
                            dist_rows.append({
                                "Model":    mname,
                                "Severity": sev,
                                "Count":    cnt,
                                "Pct (%)":  round(cnt / len(base) * 100, 1),
                            })
                    st.dataframe(pd.DataFrame(dist_rows), use_container_width=True, hide_index=True)

                    # ── Tabel detail prediksi per baris ───────────────────────
                    st.markdown("#### Detail prediksi per baris (maks 50 ditampilkan)")
                    st.dataframe(base.head(50), use_container_width=True, hide_index=True)

                    st.download_button(
                        "Download hasil komparasi (.csv)",
                        data=base.to_csv(index=False),
                        file_name="komparasi_model.csv",
                        mime="text/csv",
                    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Benchmark Latency, Throughput & CPU Load
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Benchmark latency, throughput & CPU load")
    st.markdown(
        "Uji kecepatan dan beban CPU ketiga model dengan mengirim sejumlah request ke API "
        "secara berulang. Tiga metrik yang diukur:"
    )
    col_desc1, col_desc2, col_desc3 = st.columns(3)
    with col_desc1:
        st.info("**Latency**\nWaktu rata-rata model memproses satu prediksi (ms). Semakin kecil semakin cepat.")
    with col_desc2:
        st.info("**Throughput**\nJumlah prediksi yang dapat dilayani per detik (req/s). Semakin besar semakin efisien.")
    with col_desc3:
        st.info("**CPU Load**\nPersentase pemakaian CPU selama inferensi (%). Semakin kecil semakin ringan di server.")

    DEFAULT_BENCH = [
        "A buffer overflow in libpng allows remote attackers to execute arbitrary code via crafted PNG.",
        "Cross-site scripting vulnerability in login form allows injection of arbitrary scripts.",
        "Information disclosure in REST API endpoint leaks internal config to unauthenticated users.",
        "Critical unauthenticated RCE in Apache Log4j allows full system takeover via JNDI injection.",
        "SQL injection in search parameter allows database manipulation by low-privileged users.",
        "Memory corruption in PDF parser allows code execution when opening malicious documents.",
        "Path traversal vulnerability allows reading arbitrary files outside the web root directory.",
        "Denial of service via crafted HTTP request causes server to consume excessive memory.",
        "Privilege escalation in Windows service allows local users to gain SYSTEM-level privileges.",
        "Insecure deserialization in Java API allows remote code execution without authentication.",
    ]

    ca, cb, cc = st.columns(3)
    with ca:
        n_bench  = st.slider("Sampel per run", 5, 100, 10, 5, key="bench_n")
    with cb:
        n_repeat = st.number_input("Jumlah run", 1, 5, 3, key="bench_repeat")
    with cc:
        models_bench = st.multiselect(
            "Model yang diukur",
            ["DistilBERT", "ModernBERT", "SecureBERT"],
            default=["DistilBERT", "ModernBERT", "SecureBERT"],
            key="bench_models",
        )

    bench_items = [
        {"id": str(i), "description": DEFAULT_BENCH[i % len(DEFAULT_BENCH)]}
        for i in range(n_bench)
    ]

    # ── Helper: ukur CPU load paralel saat request berjalan ──────────────────
    def measure_cpu_during(fn):
        """
        Jalankan fn() sambil sampling CPU usage tiap 0.1 detik di thread terpisah.
        Return (hasil_fn, list_cpu_samples).
        """
        cpu_samples = []
        stop_flag   = threading.Event()

        def _sampler():
            while not stop_flag.is_set():
                cpu_samples.append(psutil.cpu_percent(interval=0.1))

        t = threading.Thread(target=_sampler, daemon=True)
        t.start()
        result = fn()
        stop_flag.set()
        t.join(timeout=2)
        return result, cpu_samples

    if st.button("Jalankan benchmark", key="btn_bench"):
        if not models_bench:
            st.warning("Pilih minimal satu model.")
        else:
            bench_data: dict[str, list] = {m: [] for m in models_bench}
            progress    = st.progress(0)
            total_steps = len(models_bench) * int(n_repeat)
            step = 0

            # Ukur CPU baseline saat idle sebelum benchmark dimulai
            cpu_baseline = psutil.cpu_percent(interval=0.5)

            for mname in models_bench:
                for run in range(int(n_repeat)):
                    with st.spinner(f"{mname} — run {run+1}/{int(n_repeat)}..."):
                        t0 = time.perf_counter()

                        # Request + CPU sampling berjalan bersamaan
                        res, cpu_samples = measure_cpu_during(
                            lambda m=mname: api_batch(bench_items, m)
                        )
                        wall_ms = (time.perf_counter() - t0) * 1000

                    if res:
                        times = [
                            r["inference_time_ms"]
                            for r in res["results"]
                            if r["severity"] != "ERROR"
                        ]
                        cpu_avg  = round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else 0.0
                        cpu_peak = round(max(cpu_samples), 1)                     if cpu_samples else 0.0

                        bench_data[mname].append({
                            "Run":                run + 1,
                            "N items":            len(times),
                            "Wall time (ms)":     round(wall_ms, 1),
                            "Avg latency (ms)":   round(sum(times) / len(times), 2) if times else 0,
                            "Min latency (ms)":   round(min(times), 2) if times else 0,
                            "Max latency (ms)":   round(max(times), 2) if times else 0,
                            "Throughput (req/s)": round(len(times) / (wall_ms / 1000), 2),
                            "CPU avg (%)":        cpu_avg,
                            "CPU peak (%)":       cpu_peak,
                        })
                    step += 1
                    progress.progress(step / total_steps)

            progress.empty()

            # ── Detail per model ───────────────────────────────────────────────
            summary_rows = []
            for mname in models_bench:
                runs = bench_data[mname]
                if not runs:
                    continue
                df_r = pd.DataFrame(runs)
                st.markdown(f"#### {mname} — detail per run")
                st.dataframe(df_r, use_container_width=True, hide_index=True)

                summary_rows.append({
                    "Model":                  mname,
                    "Avg latency (ms)":       round(df_r["Avg latency (ms)"].mean(), 2),
                    "Min latency (ms)":       df_r["Min latency (ms)"].min(),
                    "Max latency (ms)":       df_r["Max latency (ms)"].max(),
                    "Avg throughput (req/s)": round(df_r["Throughput (req/s)"].mean(), 2),
                    "Avg CPU load (%)":       round(df_r["CPU avg (%)"].mean(), 1),
                    "Peak CPU load (%)":      round(df_r["CPU peak (%)"].max(), 1),
                })

            # ── Ringkasan akhir ────────────────────────────────────────────────
            if summary_rows:
                st.markdown("#### Ringkasan perbandingan semua model")
                df_sum = pd.DataFrame(summary_rows)
                st.dataframe(df_sum, use_container_width=True, hide_index=True)

                fastest  = df_sum.loc[df_sum["Avg latency (ms)"].idxmin(),       "Model"]
                highthr  = df_sum.loc[df_sum["Avg throughput (req/s)"].idxmax(),  "Model"]
                lightest = df_sum.loc[df_sum["Avg CPU load (%)"].idxmin(),        "Model"]
                heaviest = df_sum.loc[df_sum["Avg CPU load (%)"].idxmax(),        "Model"]

                col_r1, col_r2 = st.columns(2)
                with col_r1:
                    st.success(f"Latency terendah: **{fastest}**")
                    st.success(f"Throughput tertinggi: **{highthr}**")
                with col_r2:
                    st.info(f"CPU load paling ringan: **{lightest}**")
                    st.warning(f"CPU load paling berat: **{heaviest}**")

                st.caption(
                    f"CPU baseline (idle sebelum benchmark): **{cpu_baseline:.1f}%** · "
                    "CPU load di atas adalah rata-rata beban selama inferensi aktif. "
                    "Model dengan CPU load rendah lebih efisien untuk deployment server/cloud "
                    "karena dapat melayani lebih banyak request secara bersamaan."
                )

                # Download tabel lengkap semua run
                df_full = pd.concat(
                    [pd.DataFrame(v).assign(Model=k) for k, v in bench_data.items() if v],
                    ignore_index=True,
                )
                st.download_button(
                    "Download hasil benchmark lengkap (.csv)",
                    data=df_full.to_csv(index=False),
                    file_name="benchmark_cpu_load.csv",
                    mime="text/csv",
                )
