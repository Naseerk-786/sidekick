"""Embedded LanceDB hybrid image+text Visual Knowledge Base with lazy CPU embeddings."""

from __future__ import annotations

import json
import logging
import math
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from agents.semantic_intent_router import LexicalCPUEmbedder
from core.ports import BaseMemoryStore

logger = logging.getLogger(__name__)

VISUAL_DIMS = 128
TEXT_DIMS = 256
HYBRID_DIMS = VISUAL_DIMS + TEXT_DIMS  # 384-d combined vector


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    return [float(v / norm) for v in vec]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


class VisualKBEntry(BaseModel):
    """Typed multimodal knowledge record persisted inside LanceDB Visual KB."""

    entry_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    title: str = "Visual Note"
    kind: Literal["solved_error", "clipboard_snip", "plot_note", "screen_capture", "research_note"] = "solved_error"
    image_path: str = ""
    ocr_text: str = ""
    summary: str = ""
    solution: str = ""
    notebook_path: str = ""
    tags: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class HybridCPUMultimodalEmbedder:
    """Zero-VRAM CPU embedder producing spatial visual + semantic text vectors (optional SigLIP upgrade)."""

    def __init__(
        self,
        *,
        use_siglip: bool = False,
        siglip_model: str = "google/siglip-base-patch16-384",
    ) -> None:
        self._text_embedder = LexicalCPUEmbedder(dims=TEXT_DIMS)
        self._use_siglip = use_siglip
        self._siglip_model_name = siglip_model
        self._siglip_ready: bool | None = None
        self._siglip_model: Any = None
        self._siglip_processor: Any = None

    @property
    def embedder_id(self) -> str:
        if self._siglip_ready:
            return f"siglip-cpu:{self._siglip_model_name}"
        return "hybrid-visual-cpu-v1"

    def _try_load_siglip(self) -> bool:
        if not self._use_siglip:
            return False
        if self._siglip_ready is not None:
            return self._siglip_ready
        try:
            import torch
            from transformers import AutoModel, AutoProcessor

            self._siglip_processor = AutoProcessor.from_pretrained(self._siglip_model_name)
            self._siglip_model = AutoModel.from_pretrained(self._siglip_model_name)
            self._siglip_model.to("cpu")
            self._siglip_model.eval()
            self._siglip_ready = True
            return True
        except Exception as exc:
            logger.info("SigLIP unavailable (%s); using fast CPU hybrid visual+text embedder.", exc)
            self._siglip_ready = False
            return False

    def embed_text(self, text: str) -> list[float]:
        """Encode query or document text into a 256-d normalized CPU vector."""
        cleaned = (text or "").strip()
        if not cleaned:
            return [0.0] * TEXT_DIMS
        if self._try_load_siglip():
            try:
                import torch

                inputs = self._siglip_processor(text=[cleaned], padding="max_length", truncation=True, return_tensors="pt")
                with torch.no_grad():
                    feats = self._siglip_model.get_text_features(**inputs)[0].tolist()
                folded = [0.0] * TEXT_DIMS
                for idx, val in enumerate(feats):
                    folded[idx % TEXT_DIMS] += float(val)
                return _l2_normalize(folded)
            except Exception:
                pass
        return self._text_embedder.embed_texts([cleaned])[0]

    def embed_image(self, image_path: str | Path | None) -> list[float]:
        """Encode an image into a 128-d spatial color + edge layout vector (0 VRAM)."""
        if not image_path:
            return [0.0] * VISUAL_DIMS
        p = Path(image_path)
        if not p.is_file():
            return [0.0] * VISUAL_DIMS

        if self._try_load_siglip():
            try:
                import torch
                from PIL import Image

                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                inputs = self._siglip_processor(images=rgb, return_tensors="pt")
                with torch.no_grad():
                    feats = self._siglip_model.get_image_features(**inputs)[0].tolist()
                folded = [0.0] * VISUAL_DIMS
                for idx, val in enumerate(feats):
                    folded[idx % VISUAL_DIMS] += float(val)
                return _l2_normalize(folded)
            except Exception:
                pass

        try:
            import numpy as np
            from PIL import Image

            with Image.open(p) as im:
                rgb = im.convert("RGB").resize((32, 32))
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
        except Exception:
            return [0.0] * VISUAL_DIMS

        # 4x4 grid (each tile 8x8): RGB means (48) + RGB stds (48) + horizontal/vertical edge energy (32) = 128 dims
        feats_list: list[float] = []
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))

        for gy_idx in range(4):
            r0, r1 = gy_idx * 8, (gy_idx + 1) * 8
            for gx_idx in range(4):
                c0, c1 = gx_idx * 8, (gx_idx + 1) * 8
                tile = arr[r0:r1, c0:c1, :]
                for ch in range(3):
                    ch_vals = tile[:, :, ch]
                    feats_list.append(float(ch_vals.mean()))
                    feats_list.append(float(ch_vals.std()))
                feats_list.append(float(gx[r0:r1, c0:c1].mean()))
                feats_list.append(float(gy[r0:r1, c0:c1].mean()))

        return _l2_normalize(feats_list[:VISUAL_DIMS])

    def embed_hybrid(
        self,
        *,
        text: str = "",
        image_path: str | Path | None = None,
        visual_weight: float = 0.45,
        text_weight: float = 0.55,
    ) -> tuple[list[float], list[float], list[float]]:
        """Return (visual_128d, text_256d, hybrid_384d) L2-normalized vectors."""
        v_vec = self.embed_image(image_path)
        t_vec = self.embed_text(text)
        has_v = any(abs(x) > 1e-9 for x in v_vec)
        has_t = any(abs(x) > 1e-9 for x in t_vec)

        vw = visual_weight if has_v else 0.0
        tw = text_weight if has_t else 0.0
        if vw == 0.0 and tw == 0.0:
            return v_vec, t_vec, [0.0] * HYBRID_DIMS
        if vw == 0.0:
            tw = 1.0
        elif tw == 0.0:
            vw = 1.0

        combined = [x * vw for x in v_vec] + [x * tw for x in t_vec]
        return v_vec, t_vec, _l2_normalize(combined)


class VisualKnowledgeBase(BaseMemoryStore):
    """Embedded LanceDB multimodal store implementing BaseMemoryStore with JSONL resilience."""

    TABLE_NAME = "visual_kb"

    def __init__(
        self,
        storage_dir: str | Path = "data/visual_kb",
        *,
        use_siglip: bool = False,
        siglip_model: str = "google/siglip-base-patch16-384",
        embedder: HybridCPUMultimodalEmbedder | None = None,
    ) -> None:
        self._root = Path(storage_dir)
        self._db_dir = self._root / "lancedb"
        self._images_dir = self._root / "images"
        self._fallback_jsonl = self._root / "visual_kb_fallback.jsonl"
        self._embedder = embedder or HybridCPUMultimodalEmbedder(
            use_siglip=use_siglip, siglip_model=siglip_model
        )
        self._lock = threading.RLock()
        self._db: Any = None
        self._table: Any = None
        self._backend: Literal["uninitialized", "lancedb", "jsonl_fallback"] = "uninitialized"

    @property
    def storage_dir(self) -> Path:
        return self._root

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def embedder(self) -> HybridCPUMultimodalEmbedder:
        return self._embedder

    def _ensure_backend(self) -> str:
        with self._lock:
            if self._backend != "uninitialized":
                return self._backend
            self._root.mkdir(parents=True, exist_ok=True)
            self._images_dir.mkdir(parents=True, exist_ok=True)
            try:
                import lancedb

                self._db_dir.mkdir(parents=True, exist_ok=True)
                self._db = lancedb.connect(str(self._db_dir))
                existing_tables = list(self._db.list_tables().tables) if hasattr(self._db, "list_tables") else list(self._db.table_names())
                if self.TABLE_NAME in existing_tables:
                    self._table = self._db.open_table(self.TABLE_NAME)
                self._backend = "lancedb"
            except Exception as exc:
                logger.warning("LanceDB unavailable (%s); falling back to local JSONL vector store.", exc)
                self._backend = "jsonl_fallback"
            return self._backend

    def _persist_image_copy(self, raw_image_path: str, entry_id: str) -> str:
        if not raw_image_path:
            return ""
        src = Path(raw_image_path)
        if not src.is_file():
            return raw_image_path
        try:
            self._images_dir.mkdir(parents=True, exist_ok=True)
            resolved_src = src.resolve()
            resolved_imgs = self._images_dir.resolve()
            if resolved_src.is_relative_to(resolved_imgs):
                return str(resolved_src)
            ext = src.suffix.lower() if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} else ".png"
            dst = self._images_dir / f"{entry_id}{ext}"
            shutil.copy2(str(resolved_src), str(dst))
            return str(dst)
        except OSError:
            return raw_image_path

    @staticmethod
    def _build_searchable_text(entry: VisualKBEntry) -> str:
        parts = [
            entry.title,
            entry.summary,
            entry.solution,
            entry.ocr_text,
            " ".join(entry.tags),
            Path(entry.notebook_path).name if entry.notebook_path else "",
        ]
        return "\n".join(p.strip() for p in parts if p and p.strip())

    def save(self, record: dict[str, Any]) -> str:
        """Persist a visual + text knowledge record into LanceDB and return its entry_id."""
        raw = dict(record)
        if isinstance(raw.get("tags"), str):
            raw["tags"] = [t.strip() for t in raw["tags"].split(",") if t.strip()]
        entry = VisualKBEntry.model_validate(raw)

        backend = self._ensure_backend()
        persisted_img = self._persist_image_copy(entry.image_path, entry.entry_id)
        entry = entry.model_copy(update={"image_path": persisted_img})

        full_text = self._build_searchable_text(entry)
        v_vec, t_vec, h_vec = self._embedder.embed_hybrid(
            text=full_text, image_path=entry.image_path or None
        )

        row: dict[str, Any] = {
            "entry_id": entry.entry_id,
            "title": entry.title,
            "kind": entry.kind,
            "image_path": entry.image_path,
            "ocr_text": entry.ocr_text[:4000],
            "summary": entry.summary[:2000],
            "solution": entry.solution[:3000],
            "notebook_path": entry.notebook_path,
            "tags_json": json.dumps(entry.tags, ensure_ascii=False),
            "timestamp": entry.timestamp,
            "visual_vector": v_vec,
            "text_vector": t_vec,
            "vector": h_vec,
        }

        with self._lock:
            if backend == "lancedb":
                if self._table is None:
                    self._table = self._db.create_table(self.TABLE_NAME, data=[row])
                else:
                    self._table.add([row])
            else:
                self._fallback_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with self._fallback_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        return entry.entry_id

    @staticmethod
    def _row_to_public_dict(row: dict[str, Any], score: float) -> dict[str, Any]:
        tags: list[str] = []
        raw_tags = row.get("tags_json")
        if isinstance(raw_tags, str) and raw_tags.strip():
            try:
                parsed = json.loads(raw_tags)
                if isinstance(parsed, list):
                    tags = [str(t) for t in parsed]
            except json.JSONDecodeError:
                tags = []
        elif isinstance(row.get("tags"), list):
            tags = [str(t) for t in row["tags"]]

        return {
            "entry_id": str(row.get("entry_id", "")),
            "title": str(row.get("title", "")),
            "kind": str(row.get("kind", "solved_error")),
            "image_path": str(row.get("image_path", "")),
            "ocr_text": str(row.get("ocr_text", "")),
            "summary": str(row.get("summary", "")),
            "solution": str(row.get("solution", "")),
            "notebook_path": str(row.get("notebook_path", "")),
            "tags": tags,
            "timestamp": str(row.get("timestamp", "")),
            "score": round(max(0.0, min(1.0, float(score))), 4),
        }

    def _load_fallback_rows(self) -> list[dict[str, Any]]:
        if not self._fallback_jsonl.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            for line in self._fallback_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except json.JSONDecodeError:
                    continue
        except OSError:
            return []
        return rows

    def search(
        self, query: str, image_path: str | None = None, k: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve top-k hybrid visual+text records matching query and/or image_path."""
        limit = max(1, int(k))
        backend = self._ensure_backend()

        clean_q = (query or "").strip()
        has_img = bool(image_path and Path(image_path).is_file())
        if not clean_q and not has_img:
            return self.list_recent(limit=limit)

        v_vec, t_vec, h_vec = self._embedder.embed_hybrid(
            text=clean_q, image_path=image_path if has_img else None
        )

        if has_img and clean_q:
            col_name = "vector"
            q_vec = h_vec
        elif has_img:
            col_name = "visual_vector"
            q_vec = v_vec
        else:
            col_name = "text_vector"
            q_vec = t_vec

        with self._lock:
            if backend == "lancedb":
                if self._table is None:
                    return []
                try:
                    raw_rows = (
                        self._table.search(q_vec, vector_column_name=col_name)
                        .metric("cosine")
                        .limit(limit)
                        .to_list()
                    )
                except Exception as exc:
                    logger.warning("LanceDB search error: %s", exc)
                    return []

                results: list[dict[str, Any]] = []
                for row in raw_rows:
                    dist = float(row.get("_distance", 1.0))
                    sim = max(0.0, min(1.0, 1.0 - dist))
                    # Small lexical boost if exact keywords appear in title/summary/solution/ocr
                    if clean_q:
                        hay = f"{row.get('title', '')} {row.get('summary', '')} {row.get('solution', '')} {row.get('ocr_text', '')}".lower()
                        q_toks = [t for t in clean_q.lower().split() if len(t) >= 3]
                        if q_toks:
                            overlap = sum(1 for t in q_toks if t in hay) / len(q_toks)
                            sim = min(1.0, sim + 0.15 * overlap)
                    results.append(self._row_to_public_dict(row, sim))
                results.sort(key=lambda r: r["score"], reverse=True)
                return results[:limit]

            # JSONL fallback vector search
            rows = self._load_fallback_rows()
            scored: list[tuple[float, dict[str, Any]]] = []
            for row in rows:
                target_vec = row.get(col_name) or []
                sim = _cosine_sim(q_vec, target_vec)
                scored.append((sim, row))
            scored.sort(key=lambda item: item[0], reverse=True)
            return [self._row_to_public_dict(row, sc) for sc, row in scored[:limit]]

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recently saved Visual KB entries."""
        backend = self._ensure_backend()
        with self._lock:
            if backend == "lancedb":
                if self._table is None:
                    return []
                try:
                    raw_rows = self._table.to_arrow().to_pylist()
                except Exception:
                    return []
            else:
                raw_rows = self._load_fallback_rows()

        raw_rows.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
        return [self._row_to_public_dict(r, 1.0) for r in raw_rows[: max(1, limit)]]

    def count(self) -> int:
        """Return total number of saved entries in the Visual Knowledge Base."""
        backend = self._ensure_backend()
        with self._lock:
            if backend == "lancedb":
                if self._table is None:
                    return 0
                try:
                    return int(self._table.count_rows())
                except Exception:
                    return 0
            return len(self._load_fallback_rows())
