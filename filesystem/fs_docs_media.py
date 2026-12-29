"""Document/Media content extraction (PDF, Word, Excel, PowerPoint, OCR, FFprobe), Archives, Conversions & Backups."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.ports import active_processes
from filesystem.fs_core import FileSystemCore, FileSystemError, _human_size

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".ico"}
_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
_VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".gif"}


class FileDocsMediaService:
    """Content extraction/OCR, safe archives (Zip-Slip guarded), multi-format conversions, and verified backups."""

    def __init__(self, core: FileSystemCore, *, default_backups_dir: str = r"D:\Sidekick Backups") -> None:
        self._core = core
        self._policy = core.policy
        self._default_backups_dir = default_backups_dir
        self._ocr_engine: Any = None

    @staticmethod
    def _find_cli(name: str) -> str | None:
        found = shutil.which(name)
        if found:
            return found
        if os.name == "nt":
            # Check WinGet Links & standard install folders
            winget_link = Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links")) / f"{name}.exe"
            if winget_link.is_file():
                return str(winget_link)
            if name == "7z":
                for p in (r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
                    if Path(p).is_file():
                        return p
        return None

    # --- 9. Content Preview, Extraction, OCR & Media Inspection ---

    def extract_content(self, raw_path: str, *, max_chars: int = 12000, run_ocr: bool = True) -> dict[str, Any]:
        """Extract readable text, tables, schema, OCR text, or media metadata from any supported file."""
        target, _ = self._core._require("preview", self._core.resolve_path(raw_path))
        if not target.is_file():
            raise FileSystemError(f"File not found: `{target}`.")

        ext = target.suffix.lower()
        size = target.stat().st_size

        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(target))
            pages_txt = [p.extract_text() or "" for p in reader.pages[:40]]
            text = "\n\n".join(pages_txt).strip()
            return {
                "path": str(target),
                "kind": "pdf",
                "pages": len(reader.pages),
                "size_human": _human_size(size),
                "text": text[:max_chars],
                "truncated": len(text) > max_chars,
            }

        if ext == ".docx":
            from docx import Document

            doc = Document(str(target))
            paras = [p.text for p in doc.paragraphs if p.text.strip()]
            tables: list[list[list[str]]] = []
            for tbl in doc.tables[:8]:
                rows = [[c.text.strip() for c in r.cells] for r in tbl.rows[:30]]
                tables.append(rows)
            body = "\n".join(paras)
            if tables:
                body += "\n\n[Extracted Tables]\n" + "\n".join(
                    " | ".join(r) for tbl in tables for r in tbl[:15]
                )
            return {
                "path": str(target),
                "kind": "docx",
                "paragraphs": len(paras),
                "table_count": len(doc.tables),
                "tables": tables,
                "size_human": _human_size(size),
                "text": body[:max_chars],
                "truncated": len(body) > max_chars,
            }

        if ext == ".xlsx":
            from openpyxl import load_workbook

            wb = load_workbook(str(target), read_only=True, data_only=True)
            sheets_summary: list[str] = []
            lines: list[str] = []
            for ws in wb.worksheets[:6]:
                sheets_summary.append(ws.title)
                lines.append(f"=== Sheet: {ws.title} ===")
                for idx, row in enumerate(ws.iter_rows(max_row=60, values_only=True), start=1):
                    vals = [str(c) if c is not None else "" for c in row[:15]]
                    if any(vals):
                        lines.append(f"R{idx}: " + " | ".join(vals))
            wb.close()
            text = "\n".join(lines)
            return {
                "path": str(target),
                "kind": "xlsx",
                "sheets": sheets_summary,
                "size_human": _human_size(size),
                "text": text[:max_chars],
                "truncated": len(text) > max_chars,
            }

        if ext == ".pptx":
            from pptx import Presentation

            prs = Presentation(str(target))
            slide_texts: list[str] = []
            for i, slide in enumerate(prs.slides, start=1):
                bits = [sh.text.strip() for sh in slide.shapes if hasattr(sh, "text") and sh.text.strip()]
                slide_texts.append(f"Slide {i}: " + " / ".join(bits))
            text = "\n".join(slide_texts)
            return {
                "path": str(target),
                "kind": "pptx",
                "slides": len(prs.slides),
                "size_human": _human_size(size),
                "text": text[:max_chars],
                "truncated": len(text) > max_chars,
            }

        if ext in _IMAGE_EXTS:
            from PIL import Image

            with Image.open(target) as img:
                w, h = img.size
                fmt = img.format or ext.lstrip(".").upper()
                mode = img.mode
            ocr_text = ""
            if run_ocr:
                ocr_text = self._run_ocr(target)
            return {
                "path": str(target),
                "kind": "image",
                "width": w,
                "height": h,
                "format": fmt,
                "mode": mode,
                "size_human": _human_size(size),
                "text": ocr_text[:max_chars],
                "truncated": len(ocr_text) > max_chars,
            }

        if ext in _AUDIO_EXTS or ext in _VIDEO_EXTS:
            meta = self._probe_media(target)
            return {
                "path": str(target),
                "kind": "audio" if ext in _AUDIO_EXTS else "video",
                "size_human": _human_size(size),
                "media_info": meta,
                "text": json.dumps(meta, indent=2),
                "truncated": False,
            }

        if ext == ".json":
            raw = target.read_text(encoding="utf-8", errors="replace")
            schema_note = ""
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    schema_note = f"JSON object with {len(parsed)} top-level key(s): {', '.join(list(parsed.keys())[:15])}"
                elif isinstance(parsed, list):
                    schema_note = f"JSON array with {len(parsed)} item(s)"
            except json.JSONDecodeError as exc:
                schema_note = f"Invalid JSON ({exc})"
            return {
                "path": str(target),
                "kind": "json",
                "schema_summary": schema_note,
                "size_human": _human_size(size),
                "text": raw[:max_chars],
                "truncated": len(raw) > max_chars,
            }

        if ext == ".csv":
            raw = target.read_text(encoding="utf-8", errors="replace")
            rows = list(csv.reader(raw.splitlines()[:100]))
            headers = rows[0] if rows else []
            return {
                "path": str(target),
                "kind": "csv",
                "headers": headers,
                "preview_rows": len(rows),
                "size_human": _human_size(size),
                "text": raw[:max_chars],
                "truncated": len(raw) > max_chars,
            }

        # Fallback plain text / source code
        data = self._core.read_file_text(str(target), max_bytes=max_chars)
        return {
            "path": str(target),
            "kind": "text",
            "size_human": _human_size(size),
            "text": data["content"],
            "truncated": data["truncated"],
        }

    def _run_ocr(self, img_path: Path) -> str:
        try:
            if self._ocr_engine is None:
                from rapidocr_onnxruntime import RapidOCR

                self._ocr_engine = RapidOCR()
            res, _ = self._ocr_engine(str(img_path))
            if not res:
                return ""
            return "\n".join(str(item[1]) for item in res if len(item) >= 2 and item[1])
        except Exception:
            return ""

    def _probe_media(self, media_path: Path) -> dict[str, Any]:
        ffprobe = self._find_cli("ffprobe")
        if not ffprobe:
            return {"note": "ffprobe not available on PATH"}
        try:
            proc = active_processes.run_managed(
                [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(media_path)],
                timeout=15.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                fmt = data.get("format") or {}
                streams = data.get("streams") or []
                return {
                    "format": fmt.get("format_long_name") or fmt.get("format_name"),
                    "duration_sec": round(float(fmt.get("duration") or 0.0), 2),
                    "bit_rate": fmt.get("bit_rate"),
                    "streams": [
                        {
                            "type": s.get("codec_type"),
                            "codec": s.get("codec_name"),
                            "width": s.get("width"),
                            "height": s.get("height"),
                            "sample_rate": s.get("sample_rate"),
                        }
                        for s in streams[:4]
                    ],
                }
        except Exception as exc:
            return {"error": str(exc)}
        return {}

    # --- 11. Archives & Compression (ZIP, TAR.GZ, 7Z/RAR fallback, Zip-Slip Protection) ---

    def browse_archive(self, raw_archive: str, *, limit: int = 80) -> dict[str, Any]:
        target, _ = self._core._require("archive_browse", self._core.resolve_path(raw_archive))
        if not target.is_file():
            raise FileSystemError(f"Archive not found: `{target}`.")

        ext = target.suffix.lower()
        entries: list[dict[str, Any]] = []
        total_uncompressed = 0
        total_compressed = target.stat().st_size

        if ext == ".zip":
            try:
                with zipfile.ZipFile(target, "r") as zf:
                    for info in zf.infolist():
                        total_uncompressed += info.file_size
                        entries.append(
                            {
                                "name": info.filename,
                                "size": info.file_size,
                                "compressed_size": info.compress_size,
                                "is_dir": info.is_dir(),
                            }
                        )
            except zipfile.BadZipFile as exc:
                raise FileSystemError(f"Corrupted ZIP archive `{target.name}`: {exc}") from exc
        elif target.name.lower().endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2")):
            with tarfile.open(target, "r:*") as tf:
                for m in tf.getmembers():
                    total_uncompressed += m.size
                    entries.append({"name": m.name, "size": m.size, "is_dir": m.isdir()})
        elif ext in {".7z", ".rar"}:
            sevenz = self._find_cli("7z")
            if not sevenz:
                raise FileSystemError(
                    f"Inspecting `{ext}` archives requires 7-Zip (`7z.exe`) installed on this PC. ZIP and TAR.GZ work natively."
                )
            try:
                proc = active_processes.run_managed(
                    [sevenz, "l", "-slt", str(target)],
                    timeout=20.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except InterruptedError as exc:
                raise FileSystemError("Archive inspection stopped by Emergency Stop.") from exc
            if proc.returncode != 0:
                raise FileSystemError(proc.stderr.strip() or f"7z failed to list `{target.name}`.")
            for ln in proc.stdout.splitlines():
                if ln.startswith("Path = "):
                    name = ln.split(" = ", 1)[1].strip()
                    if name and name != str(target):
                        entries.append({"name": name, "size": 0, "is_dir": False})
        else:
            raise FileSystemError(f"Unsupported archive format `{ext}`.")

        ratio = round((1.0 - (total_compressed / total_uncompressed)) * 100.0, 1) if total_uncompressed > 0 else 0.0
        return {
            "path": str(target),
            "entry_count": len(entries),
            "compressed_human": _human_size(total_compressed),
            "uncompressed_human": _human_size(total_uncompressed),
            "compression_ratio_pct": ratio,
            "entries": entries[:limit],
        }

    def verify_archive(self, raw_archive: str) -> dict[str, Any]:
        target, _ = self._core._require("archive_verify", self._core.resolve_path(raw_archive))
        if not target.is_file():
            raise FileSystemError(f"Archive not found: `{target}`.")
        if target.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(target, "r") as zf:
                    bad = zf.testzip()
                return {"ok": bad is None, "path": str(target), "corrupted_member": bad}
            except zipfile.BadZipFile as exc:
                return {"ok": False, "path": str(target), "corrupted_member": str(exc)}
        sevenz = self._find_cli("7z")
        if sevenz:
            try:
                proc = active_processes.run_managed(
                    [sevenz, "t", str(target)],
                    timeout=30.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except InterruptedError as exc:
                raise FileSystemError("Archive verification stopped by Emergency Stop.") from exc
            return {"ok": proc.returncode == 0, "path": str(target), "corrupted_member": None if proc.returncode == 0 else proc.stderr.strip()}
        raise FileSystemError(f"Integrity verification for `{target.suffix}` requires 7-Zip; `.zip` is verified natively.")

    def create_archive(self, raw_sources: list[str], raw_dest: str, *, fmt: str = "zip") -> dict[str, Any]:
        dest_str = self._core.resolve_path(raw_dest)
        if fmt == "zip" and not dest_str.lower().endswith(".zip"):
            dest_str += ".zip"
        dest, _ = self._core._require("archive_create", dest_str, is_bulk=len(raw_sources) > 1)
        dest.parent.mkdir(parents=True, exist_ok=True)

        srcs: list[Path] = []
        for rs in raw_sources:
            sp, _ = self._core._require("read", self._core.resolve_path(rs))
            if not sp.exists():
                raise FileSystemError(f"Source not found: `{sp}`.")
            srcs.append(sp)

        files_added = 0
        uncompressed_total = 0
        if fmt == "zip":
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for sp in srcs:
                    if sp.is_file():
                        zf.write(sp, arcname=sp.name)
                        files_added += 1
                        uncompressed_total += sp.stat().st_size
                    elif sp.is_dir():
                        for root, dirs, files in os.walk(sp):
                            dirs[:] = [
                                d for d in dirs
                                if d.lower() not in {".git", ".venv", "__pycache__", "node_modules"}
                                and not self._policy.is_path_blocked(str(Path(root) / d))
                            ]
                            for fn in files:
                                fp = Path(root) / fn
                                if self._policy.is_path_blocked(str(fp)) or fp.resolve() == dest.resolve():
                                    continue
                                rel = Path(sp.name) / fp.relative_to(sp)
                                zf.write(fp, arcname=str(rel))
                                files_added += 1
                                uncompressed_total += fp.stat().st_size
        else:
            sevenz = self._find_cli("7z")
            if not sevenz:
                raise FileSystemError("Creating `.7z` archives requires 7-Zip (`7z.exe`). Use `.zip` natively.")
            try:
                proc = active_processes.run_managed(
                    [sevenz, "a", str(dest), *[str(s) for s in srcs]],
                    timeout=90.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except InterruptedError as exc:
                raise FileSystemError("Archive creation stopped by Emergency Stop.") from exc
            if proc.returncode != 0:
                raise FileSystemError(proc.stderr.strip() or "7z archive creation failed.")
            files_added = len(srcs)

        comp_size = dest.stat().st_size
        ratio = round((1.0 - (comp_size / uncompressed_total)) * 100.0, 1) if uncompressed_total > 0 else 0.0
        self._core.state.push_undo("archive_create", f"Created archive `{dest.name}`", [{"action": "delete_created", "path": str(dest)}])
        return {
            "ok": True,
            "archive": str(dest),
            "files_added": files_added,
            "compressed_human": _human_size(comp_size),
            "uncompressed_human": _human_size(uncompressed_total),
            "compression_ratio_pct": ratio,
        }

    def extract_archive(self, raw_archive: str, raw_dest_dir: str | None = None, *, members: list[str] | None = None) -> dict[str, Any]:
        """Safely extract ZIP / TAR.GZ / 7Z archives with strict Zip-Slip path traversal protection."""
        src, _ = self._core._require("read", self._core.resolve_path(raw_archive))
        if not src.is_file():
            raise FileSystemError(f"Archive not found: `{src}`.")
        dest_str = self._core.resolve_path(raw_dest_dir) if raw_dest_dir else str(src.parent / src.stem)
        dest_dir, _ = self._core._require("archive_extract", dest_str, is_bulk=True)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()

        extracted_count = 0
        ext = src.suffix.lower()
        if ext == ".zip":
            try:
                with zipfile.ZipFile(src, "r") as zf:
                    chosen = members or zf.namelist()
                    for member in chosen:
                        out_target = (dest_resolved / member).resolve()
                        if not out_target.is_relative_to(dest_resolved):
                            raise FileSystemError(f"Blocked Zip-Slip path traversal entry `{member}` inside archive `{src.name}`.")
                        if self._policy.is_path_blocked(str(out_target)):
                            raise FileSystemError(f"Archive member `{member}` targets a Level 3 restricted path.")
                    for member in chosen:
                        zf.extract(member, path=dest_resolved)
                        extracted_count += 1
            except zipfile.BadZipFile as exc:
                raise FileSystemError(f"Corrupted ZIP archive `{src.name}`: {exc}") from exc
        elif src.name.lower().endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2")):
            with tarfile.open(src, "r:*") as tf:
                mem_objs = [m for m in tf.getmembers() if not members or m.name in members]
                for m in mem_objs:
                    out_target = (dest_resolved / m.name).resolve()
                    if not out_target.is_relative_to(dest_resolved):
                        raise FileSystemError(f"Blocked Tar-Slip traversal entry `{m.name}`.")
                tf.extractall(path=dest_resolved, members=mem_objs, filter="data")
                extracted_count = len(mem_objs)
        elif ext in {".7z", ".rar"}:
            sevenz = self._find_cli("7z")
            if not sevenz:
                raise FileSystemError(f"Extracting `{ext}` archives requires 7-Zip (`7z.exe`).")
            try:
                proc = active_processes.run_managed(
                    [sevenz, "x", f"-o{dest_resolved}", "-y", str(src)],
                    timeout=90.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except InterruptedError as exc:
                raise FileSystemError("Archive extraction stopped by Emergency Stop.") from exc
            if proc.returncode != 0:
                raise FileSystemError(proc.stderr.strip() or f"7z failed to extract `{src.name}`.")
            extracted_count = sum(1 for _ in dest_resolved.rglob("*"))
        else:
            raise FileSystemError(f"Unsupported archive format `{ext}`.")

        return {"ok": True, "archive": str(src), "dest_dir": str(dest_resolved), "extracted_count": extracted_count}

    # --- 12. File Format Conversions (Originals Always Preserved!) ---

    def convert_file(self, raw_src: str, target_ext: str, *, dest_dir: str | None = None) -> dict[str, Any]:
        """Convert between supported image, document, spreadsheet, Markdown, audio, and video formats."""
        src, _ = self._core._require("read", self._core.resolve_path(raw_src))
        if not src.is_file():
            raise FileSystemError(f"Source file not found: `{src}`.")

        tgt_ext = target_ext.strip().lower()
        if not tgt_ext.startswith("."):
            tgt_ext = f".{tgt_ext}"
        src_ext = src.suffix.lower()
        if src_ext == tgt_ext:
            raise FileSystemError(f"`{src.name}` is already a `{tgt_ext}` file.")

        out_dir = Path(self._core.resolve_path(dest_dir)) if dest_dir else src.parent
        out_path_raw = out_dir / f"{src.stem}{tgt_ext}"
        out_path, _ = self._core._require("convert", str(out_path_raw))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            out_path = self._core._unique_dest(out_path)

        # 1. Image -> Image or Image -> PDF (Pillow)
        if src_ext in _IMAGE_EXTS and (tgt_ext in _IMAGE_EXTS or tgt_ext == ".pdf"):
            from PIL import Image

            with Image.open(src) as img:
                if tgt_ext in {".jpg", ".jpeg", ".pdf"} and img.mode in {"RGBA", "P", "LA"}:
                    img = img.convert("RGB")
                img.save(out_path)
            return {"ok": True, "src": str(src), "dst": str(out_path), "size_human": _human_size(out_path.stat().st_size)}

        # 2. CSV <-> XLSX
        if src_ext == ".csv" and tgt_ext == ".xlsx":
            from openpyxl import Workbook

            wb = Workbook()
            ws = wb.active
            with open(src, "r", encoding="utf-8", errors="replace", newline="") as fh:
                for row in csv.reader(fh):
                    ws.append(row)
            wb.save(str(out_path))
            return {"ok": True, "src": str(src), "dst": str(out_path), "size_human": _human_size(out_path.stat().st_size)}

        if src_ext == ".xlsx" and tgt_ext == ".csv":
            from openpyxl import load_workbook

            wb = load_workbook(str(src), read_only=True, data_only=True)
            ws = wb.active
            with open(out_path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                for row in ws.iter_rows(values_only=True):
                    writer.writerow(["" if c is None else c for c in row])
            wb.close()
            return {"ok": True, "src": str(src), "dst": str(out_path), "size_human": _human_size(out_path.stat().st_size)}

        # 3. Markdown / TXT / DOCX -> HTML or PDF
        if src_ext in {".md", ".txt", ".docx"} and tgt_ext in {".html", ".pdf"}:
            if src_ext == ".docx":
                extracted = self.extract_content(str(src), max_chars=250000)["text"]
            else:
                extracted = src.read_text(encoding="utf-8", errors="replace")
            if tgt_ext == ".html":
                html_doc = self._markdown_or_text_to_html(src.stem, extracted, is_md=(src_ext == ".md"))
                out_path.write_text(html_doc, encoding="utf-8")
            else:
                self._core._write_text_pdf(out_path, src.stem, extracted)
            return {"ok": True, "src": str(src), "dst": str(out_path), "size_human": _human_size(out_path.stat().st_size)}

        # 4. PDF -> TXT or DOCX
        if src_ext == ".pdf" and tgt_ext in {".txt", ".docx"}:
            extracted = self.extract_content(str(src), max_chars=250000)["text"]
            if tgt_ext == ".txt":
                out_path.write_text(extracted, encoding="utf-8")
            else:
                from docx import Document

                doc = Document()
                doc.add_heading(src.stem, level=1)
                for ln in extracted.splitlines():
                    doc.add_paragraph(ln)
                doc.save(str(out_path))
            return {"ok": True, "src": str(src), "dst": str(out_path), "size_human": _human_size(out_path.stat().st_size)}

        # 5. Audio / Video conversion (FFmpeg)
        if (src_ext in _AUDIO_EXTS or src_ext in _VIDEO_EXTS) and (tgt_ext in _AUDIO_EXTS or tgt_ext in _VIDEO_EXTS):
            ffmpeg = self._find_cli("ffmpeg")
            if not ffmpeg:
                raise FileSystemError("FFmpeg (`ffmpeg.exe`) was not found on PATH for media conversion.")
            cmd = [ffmpeg, "-y", "-i", str(src)]
            if src_ext in _VIDEO_EXTS and tgt_ext in _AUDIO_EXTS:
                cmd.append("-vn")
            cmd.append(str(out_path))
            try:
                proc = active_processes.run_managed(
                    cmd,
                    timeout=120.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except InterruptedError as exc:
                raise FileSystemError("Media conversion stopped by Emergency Stop.") from exc
            if proc.returncode != 0:
                raise FileSystemError(f"FFmpeg conversion failed: {(proc.stderr or '')[-300:]}")
            return {"ok": True, "src": str(src), "dst": str(out_path), "size_human": _human_size(out_path.stat().st_size)}

        raise FileSystemError(f"Unsupported conversion: `{src_ext}` → `{tgt_ext}`.")

    @staticmethod
    def _markdown_or_text_to_html(title: str, text: str, *, is_md: bool) -> str:
        import html as _html
        import re as _re

        lines_out: list[str] = []
        in_list = False
        for raw_ln in text.splitlines():
            ln = raw_ln.rstrip()
            if is_md and ln.startswith("### "):
                if in_list:
                    lines_out.append("</ul>")
                    in_list = False
                lines_out.append(f"<h3>{_html.escape(ln[4:])}</h3>")
            elif is_md and ln.startswith("## "):
                if in_list:
                    lines_out.append("</ul>")
                    in_list = False
                lines_out.append(f"<h2>{_html.escape(ln[3:])}</h2>")
            elif is_md and ln.startswith("# "):
                if in_list:
                    lines_out.append("</ul>")
                    in_list = False
                lines_out.append(f"<h1>{_html.escape(ln[2:])}</h1>")
            elif is_md and _re.match(r"^\s*[-*]\s+", ln):
                if not in_list:
                    lines_out.append("<ul>")
                    in_list = True
                item = _re.sub(r"^\s*[-*]\s+", "", ln)
                lines_out.append(f"<li>{_html.escape(item)}</li>")
            else:
                if in_list:
                    lines_out.append("</ul>")
                    in_list = False
                if ln.strip():
                    lines_out.append(f"<p>{_html.escape(ln)}</p>")
        if in_list:
            lines_out.append("</ul>")
        body = "\n".join(lines_out)
        return (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            f"<meta charset=\"UTF-8\"><title>{_html.escape(title)}</title>\n"
            "<style>body{font-family:Segoe UI,sans-serif;max-width:800px;margin:32px auto;line-height:1.5;}</style>\n"
            f"</head>\n<body>\n{body}\n</body>\n</html>\n"
        )

    # --- 13. Verified Backups & Integrity Comparison ---

    def create_backup(
        self,
        raw_source: str,
        *,
        backup_root: str | None = None,
        compress: bool = True,
        label: str = "",
    ) -> dict[str, Any]:
        """Create a timestamped compressed or directory backup with SHA-256 verification manifest."""
        src, _ = self._core._require("read", self._core.resolve_path(raw_source))
        if not src.exists():
            raise FileSystemError(f"Source to back up not found: `{src}`.")

        broot_str = self._core.resolve_path(backup_root) if backup_root else self._default_backups_dir
        broot, _ = self._core._require("backup_create", broot_str)
        broot.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"_{label.strip()}" if label.strip() else ""
        base_name = f"{src.stem}{tag}_backup_{stamp}"

        manifest: dict[str, Any] = {
            "source": str(src),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "compressed": compress,
            "files": {},
        }

        if compress:
            zip_path = broot / f"{base_name}.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                if src.is_file():
                    h = self._core.file_hashes(src)["sha256"]
                    zf.write(src, arcname=src.name)
                    manifest["files"][src.name] = {"sha256": h, "size": src.stat().st_size}
                else:
                    for root, dirs, files in os.walk(src):
                        dirs[:] = [
                            d for d in dirs
                            if d.lower() not in {".git", ".venv", "__pycache__", "node_modules"}
                            and not self._policy.is_path_blocked(str(Path(root) / d))
                        ]
                        for fn in files:
                            fp = Path(root) / fn
                            if self._policy.is_path_blocked(str(fp)):
                                continue
                            rel = str(fp.relative_to(src)).replace("\\", "/")
                            h = self._core.file_hashes(fp)["sha256"]
                            zf.write(fp, arcname=rel)
                            manifest["files"][rel] = {"sha256": h, "size": fp.stat().st_size}
                zf.writestr("sidekick_backup_manifest.json", json.dumps(manifest, indent=2))
            backup_path = zip_path
            size_human = _human_size(zip_path.stat().st_size)
        else:
            dest_dir = broot / base_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            if src.is_file():
                dst = dest_dir / src.name
                shutil.copy2(src, dst)
                manifest["files"][src.name] = {"sha256": self._core.file_hashes(dst)["sha256"], "size": dst.stat().st_size}
            else:
                for root, dirs, files in os.walk(src):
                    dirs[:] = [
                        d for d in dirs
                        if d.lower() not in {".git", ".venv", "__pycache__", "node_modules"}
                        and not self._policy.is_path_blocked(str(Path(root) / d))
                    ]
                    for fn in files:
                        fp = Path(root) / fn
                        if self._policy.is_path_blocked(str(fp)):
                            continue
                        rel = fp.relative_to(src)
                        dst = dest_dir / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(fp, dst)
                        manifest["files"][str(rel).replace("\\", "/")] = {
                            "sha256": self._core.file_hashes(dst)["sha256"],
                            "size": dst.stat().st_size,
                        }
            (dest_dir / "sidekick_backup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            backup_path = dest_dir
            size_human = _human_size(sum(v["size"] for v in manifest["files"].values()))

        record = {
            "backup_path": str(backup_path),
            "source": str(src),
            "file_count": len(manifest["files"]),
            "size_human": size_human,
            "compressed": compress,
            "timestamp": manifest["created_at"],
        }
        self._core.state.record_backup(record)
        return {"ok": True, **record}

    def verify_backup(self, raw_backup: str) -> dict[str, Any]:
        """Verify SHA-256 hashes of every file inside a Sidekick backup archive or folder."""
        bp, _ = self._core._require("backup_verify", self._core.resolve_path(raw_backup))
        if not bp.exists():
            raise FileSystemError(f"Backup not found: `{bp}`.")

        import hashlib

        missing: list[str] = []
        corrupted: list[str] = []
        verified = 0

        if bp.is_file() and bp.suffix.lower() == ".zip":
            with zipfile.ZipFile(bp, "r") as zf:
                if "sidekick_backup_manifest.json" not in zf.namelist():
                    bad = zf.testzip()
                    return {"ok": bad is None, "backup_path": str(bp), "verified_files": len(zf.namelist()), "missing": [], "corrupted": [bad] if bad else []}
                manifest = json.loads(zf.read("sidekick_backup_manifest.json").decode("utf-8"))
                for rel, meta in (manifest.get("files") or {}).items():
                    if rel not in zf.namelist():
                        missing.append(rel)
                        continue
                    digest = hashlib.sha256(zf.read(rel)).hexdigest()
                    if digest != meta.get("sha256"):
                        corrupted.append(rel)
                    else:
                        verified += 1
        elif bp.is_dir():
            mpath = bp / "sidekick_backup_manifest.json"
            if not mpath.is_file():
                raise FileSystemError("Backup directory does not contain `sidekick_backup_manifest.json`.")
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            for rel, meta in (manifest.get("files") or {}).items():
                fp = bp / rel
                if not fp.is_file():
                    missing.append(rel)
                    continue
                if self._core.file_hashes(fp)["sha256"] != meta.get("sha256"):
                    corrupted.append(rel)
                else:
                    verified += 1
        else:
            raise FileSystemError(f"Unsupported backup format: `{bp}`.")

        return {
            "ok": not missing and not corrupted,
            "backup_path": str(bp),
            "verified_files": verified,
            "missing": missing,
            "corrupted": corrupted,
        }
