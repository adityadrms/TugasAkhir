# frontend/json_parser.py
# Parser universal untuk berbagai format file CVE (NVD API v2, NVD CVE Record v5, flat CSV/JSON)

import json
import pandas as pd
import io
from typing import Optional


def _extract_description_from_cve_record(cve_obj: dict) -> Optional[str]:
    """
    Ekstrak deskripsi dari satu CVE object.
    Mendukung berbagai struktur NVD.
    """

    # ── Format NVD API v2: vulnerabilities[i].cve.descriptions ──
    # {"id": "CVE-...", "descriptions": [{"lang":"en","value":"..."}], ...}
    if "descriptions" in cve_obj:
        for d in cve_obj["descriptions"]:
            if isinstance(d, dict) and d.get("lang") == "en":
                return d.get("value", "").strip()
        # fallback: ambil elemen pertama apapun bahasanya
        first = cve_obj["descriptions"]
        if first and isinstance(first[0], dict):
            return first[0].get("value", "").strip()

    # ── Format NVD CVE Record v5: containers.cna.descriptions ──
    # {"dataType":"CVE_RECORD", "containers":{"cna":{"descriptions":[...]}}}
    if "containers" in cve_obj:
        containers = cve_obj["containers"]
        # cna block
        cna = containers.get("cna", {})
        for d in cna.get("descriptions", []):
            if isinstance(d, dict) and d.get("lang") == "en":
                return d.get("value", "").strip()
        # adp block (fallback)
        for adp in containers.get("adp", []):
            for d in adp.get("descriptions", []):
                if isinstance(d, dict) and d.get("lang") == "en":
                    return d.get("value", "").strip()

    # ── Kolom langsung ──
    for key in ("description", "desc", "summary", "detail", "text", "value"):
        if key in cve_obj and cve_obj[key]:
            return str(cve_obj[key]).strip()

    return None


def _extract_meta(cve_obj: dict) -> dict:
    """Ekstrak metadata tambahan: cve_id, severity, vendor, product."""
    meta = {}

    # CVE ID
    for key in ("id", "cveId", "CVE_data_meta", "cveMetadata"):
        if key in cve_obj:
            val = cve_obj[key]
            if isinstance(val, str):
                meta["cve_id"] = val
                break
            elif isinstance(val, dict):
                meta["cve_id"] = val.get("cveId", val.get("ID", ""))
                break

    if not meta.get("cve_id") and "cveMetadata" in cve_obj:
        meta["cve_id"] = cve_obj["cveMetadata"].get("cveId", "")

    # True severity (jika ada label CVSS)
    # NVD API v2
    metrics = cve_obj.get("metrics", {})
    for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        if key in metrics and metrics[key]:
            entry = metrics[key][0]
            sev = entry.get("cvssData", {}).get("baseSeverity") or entry.get("baseSeverity")
            if sev:
                meta["true_severity"] = sev.upper()
                break

    # NVD CVE Record v5
    if "true_severity" not in meta and "containers" in cve_obj:
        for block in list(cve_obj["containers"].get("cna", {}).get("metrics", [])):
            for k in ("cvssV3_1", "cvssV3_0", "cvssV4_0"):
                if k in block:
                    sev = block[k].get("baseSeverity", "")
                    if sev:
                        meta["true_severity"] = sev.upper()
                        break

    # Flat key
    if "true_severity" not in meta:
        for key in ("severity", "baseSeverity", "cvss_severity"):
            if key in cve_obj and cve_obj[key]:
                meta["true_severity"] = str(cve_obj[key]).upper()
                break

    return meta


def parse_uploaded_file(file_bytes: bytes, filename: str) -> tuple[pd.DataFrame, str]:
    """
    Parse file upload menjadi DataFrame dengan kolom minimal:
      - description (str)
      - cve_id      (str, opsional)
      - true_severity (str, opsional)

    Return: (DataFrame, pesan_status)
    """

    # ── CSV ──────────────────────────────────────────────────────────────────
    if filename.lower().endswith(".csv"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except Exception as e:
            raise ValueError(f"Gagal membaca CSV: {e}")

        # Cari kolom deskripsi (case-insensitive, beberapa alias)
        desc_col = None
        for candidate in ("description", "desc", "summary", "detail", "text", "value"):
            for col in df.columns:
                if col.strip().lower() == candidate:
                    desc_col = col
                    break
            if desc_col:
                break

        if desc_col is None:
            raise ValueError(
                f"Kolom deskripsi tidak ditemukan di CSV.\n"
                f"Kolom yang ada: {list(df.columns)}\n"
                f"Pastikan ada kolom bernama 'description', 'desc', atau 'summary'."
            )

        result = pd.DataFrame()
        result["description"] = df[desc_col].astype(str).str.strip()

        for key in ("cve_id", "CVE_ID", "id", "cveId"):
            if key in df.columns:
                result["cve_id"] = df[key].astype(str)
                break

        for key in ("severity", "true_severity", "baseSeverity"):
            if key in df.columns:
                result["true_severity"] = df[key].astype(str).str.upper()
                break

        result = result[result["description"].str.len() > 5].reset_index(drop=True)
        return result, f"CSV berhasil dibaca: {len(result)} baris valid."

    # ── JSON ─────────────────────────────────────────────────────────────────
    elif filename.lower().endswith(".json"):
        try:
            raw = json.loads(file_bytes)
        except Exception as e:
            raise ValueError(f"Gagal mem-parse JSON: {e}")

        records = []

        # ── Deteksi format ──

        # A) NVD API v2: {"vulnerabilities": [{"cve": {...}}, ...]}
        if isinstance(raw, dict) and "vulnerabilities" in raw:
            for vuln in raw["vulnerabilities"]:
                cve_obj = vuln.get("cve", vuln)
                desc = _extract_description_from_cve_record(cve_obj)
                if desc and len(desc) > 5:
                    meta = _extract_meta(cve_obj)
                    records.append({"description": desc, **meta})

        # B) NVD CVE Record v5 (single): {"dataType": "CVE_RECORD", "containers": {...}}
        elif isinstance(raw, dict) and raw.get("dataType") == "CVE_RECORD":
            desc = _extract_description_from_cve_record(raw)
            if desc and len(desc) > 5:
                # ambil CVE ID dari cveMetadata
                cve_id = raw.get("cveMetadata", {}).get("cveId", "")
                meta   = _extract_meta(raw)
                meta["cve_id"] = cve_id or meta.get("cve_id", "")
                records.append({"description": desc, **meta})

        # C) List of CVE records
        elif isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                desc = _extract_description_from_cve_record(item)
                if desc and len(desc) > 5:
                    meta = _extract_meta(item)
                    records.append({"description": desc, **meta})

        # D) Single CVE dict (flat atau bersarang)
        elif isinstance(raw, dict):
            # Coba rekursif satu level (cve block)
            if "cve" in raw:
                desc = _extract_description_from_cve_record(raw["cve"])
                if not desc:
                    desc = _extract_description_from_cve_record(raw)
            else:
                desc = _extract_description_from_cve_record(raw)

            if desc and len(desc) > 5:
                meta = _extract_meta(raw)
                records.append({"description": desc, **meta})

        if not records:
            raise ValueError(
                "Tidak ada deskripsi CVE yang dapat diekstrak dari file JSON ini.\n"
                "Format yang didukung:\n"
                "  • NVD API v2 (format: {vulnerabilities: [{cve: {...}}]})\n"
                "  • NVD CVE Record v5 (format: {dataType: 'CVE_RECORD', containers: {...}})\n"
                "  • List of CVE objects\n"
                "  • CSV dengan kolom 'description'"
            )

        df = pd.DataFrame(records)
        # Pastikan semua kolom standar ada
        for col in ("cve_id", "true_severity"):
            if col not in df.columns:
                df[col] = ""

        df = df[df["description"].str.strip().str.len() > 5].reset_index(drop=True)

        n = len(df)
        has_label = df["true_severity"].str.len().gt(0).any()
        msg = f"JSON berhasil dibaca. {n} CVE ditemukan!."
        if has_label:
            msg += " Label severity tersedia."
        return df, msg

    else:
        raise ValueError("Format file tidak didukung. Gunakan .csv atau .json")
