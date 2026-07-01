# NLP Pipeline Specification

## Classical Chinese Event Extraction for Dynastic Cycle Analysis

---

## 1. Data Acquisition

### 1.1 CTEXT API Integration

The Chinese Text Project (ctext.org) provides a REST API for accessing the full 24 Histories. The API returns structured XML/TEI with chapter, paragraph, and sentence boundaries pre-marked.

```python
# ctext_api.py
from __future__ import annotations
import httpx
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
import time
import json
import re

CTEXT_BASE = "https://api.ctext.org"
CTEXT_URN_PREFIX = "ctp:wb"

# URNs for MVP dynasties
CORPUS_URNS: dict[str, str] = {
    "han": "ctp:han-shu",          # 漢書
    "tang-old": "ctp:jiu-tang-shu", # 舊唐書
    "tang-new": "ctp:xin-tang-shu", # 新唐書
}

@dataclass(frozen=True)
class CorpusDocument:
    """A single chapter/section from the 24 Histories."""
    source: str             # "漢書" | "舊唐書" | "新唐書"
    category: str           # "本紀" | "列傳" | "志" | "表"
    chapter_num: int
    chapter_title: str
    reign_period: str       # "漢武帝" | "唐太宗" etc.
    year_range: tuple[int, int]  # Gregorian: (start, end), negative for BCE
    paragraphs: list[str]   # Pre-segmented paragraphs
    ctext_urn: str          # Full CTEXT URN for provenance


class CTEXTClient:
    """Rate-limited CTEXT API client with local caching."""

    def __init__(
        self,
        cache_dir: Path = Path("data/raw/ctext_cache"),
        rate_limit_delay: float = 0.5,
        timeout: float = 30.0,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._last_request: float = 0.0

    def _rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)

    def fetch_text(self, urn: str) -> str:
        """Fetch full text for a CTEXT URN. Uses local cache."""
        cache_path = self.cache_dir / f"{urn.replace(':', '_')}.xml"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")

        self._rate_limit()
        resp = self._client.get(f"{CTEXT_BASE}/gettext", params={"urn": urn})
        resp.raise_for_status()
        text = resp.text
        cache_path.write_text(text, encoding="utf-8")
        self._last_request = time.monotonic()
        return text

    def fetch_toc(self, urn: str) -> list[dict[str, str]]:
        """Fetch table of contents for a work. Returns list of {title, urn}."""
        self._rate_limit()
        resp = self._client.get(f"{CTEXT_BASE}/gettext", params={"urn": urn})
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        chapters: list[dict[str, str]] = []
        for node in root.iter("node"):
            title = node.get("title", "")
            child_urn = node.get("urn", "")
            if child_urn:
                chapters.append({"title": title, "urn": child_urn})
        self._last_request = time.monotonic()
        return chapters


# Reign-period mapping (漢書 example)
# Source: Academia Sinica 兩千年中西曆轉換
HAN_REIGN_PERIODS: list[tuple[str, int, int]] = [
    ("漢高祖", -206, -195), ("漢惠帝", -194, -188), ("呂后", -187, -180),
    ("漢文帝", -179, -157), ("漢景帝", -156, -141), ("漢武帝", -140, -87),
    ("漢昭帝", -86, -74),   ("漢宣帝", -73, -49),   ("漢元帝", -48, -33),
    ("漢成帝", -32, -7),    ("漢哀帝", -6, -1),     ("漢平帝", 1, 5),
    # ... Wang Mang interregnum, Eastern Han
]

TANG_REIGN_PERIODS: list[tuple[str, int, int]] = [
    ("唐高祖", 618, 626), ("唐太宗", 627, 649), ("唐高宗", 650, 683),
    ("武則天", 684, 704), ("唐中宗", 705, 710), ("唐玄宗", 712, 756),
    ("唐肅宗", 756, 762), ("唐代宗", 762, 779), ("唐德宗", 780, 805),
    ("唐憲宗", 806, 820), ("唐穆宗", 821, 824), ("唐敬宗", 825, 827),
    ("唐文宗", 827, 840), ("唐武宗", 841, 846), ("唐宣宗", 847, 859),
    ("唐懿宗", 860, 874), ("唐僖宗", 874, 888), ("唐昭宗", 889, 904), ("唐哀帝", 904, 907),
]
```

### 1.2 Corpus Segmentation

Text is segmented by reign-period (年号) rather than arbitrary character windows, because historical cycles operate at the reign-period scale and event statistics per reign-period are the natural unit of analysis.

```python
def segment_by_reign(
    raw_text: str, 
    reign_periods: list[tuple[str, int, int]]
) -> list[dict[str, object]]:
    """Segment raw text into reign-period chunks using year-name markers."""
    segments: list[dict[str, object]] = []
    # Build regex from era names
    patterns = [(name, re.compile(re.escape(name))) for name, _, _ in reign_periods]
    # Find all era-name occurrences and slice text between them
    matches: list[tuple[int, str, int, int]] = []
    for i, (name, start_year, end_year) in enumerate(reign_periods):
        for m in patterns[i][1].finditer(raw_text):
            matches.append((m.start(), name, start_year, end_year))
    matches.sort()
    for i, (pos, name, sy, ey) in enumerate(matches):
        next_pos = matches[i+1][0] if i+1 < len(matches) else len(raw_text)
        segments.append({
            "reign_period": name,
            "year_range": (sy, ey),
            "text": raw_text[pos:next_pos],
            "char_offset_start": pos,
            "char_offset_end": next_pos,
        })
    return segments
```

---

## 2. Preprocessing

### 2.1 Classical Chinese Sentence Boundary Detection

Classical Chinese (文言文) has no punctuation in its original form, but CTEXT editions include modern punctuation (。，！？). We use punctuation-based splitting with additional heuristics for partial sentences at page breaks:

```python
import re

# Classical Chinese sentence boundary regex
# Handles: 。！？； plus CTEXT-specific markup artifacts
SENTENCE_BOUNDARY_RE = re.compile(r"[。！？；](?=\s|$)")

# Also split on explicit line breaks that CTEXT uses for parallel prose
PARAGRAPH_BREAK_RE = re.compile(r"\n{2,}")

def split_sentences(text: str) -> list[str]:
    """Split classical Chinese text into sentences."""
    # Normalize whitespace
    text = re.sub(r"\s+", "", text)
    # Remove CTEXT metadata markers
    text = re.sub(r"〈[^〉]*〉", "", text)
    text = re.sub(r"《[^》]*》", "", text)  # Keep book titles but remove brackets
    
    sentences: list[str] = []
    last_end = 0
    for m in SENTENCE_BOUNDARY_RE.finditer(text):
        sent = text[last_end:m.end()].strip()
        if sent:
            sentences.append(sent)
        last_end = m.end()
    # Don't forget any remaining text
    if last_end < len(text):
        remaining = text[last_end:].strip()
        if remaining:
            sentences.append(remaining)
    return sentences
```

### 2.2 Tokenization for SikuBERT

SikuBERT uses **character-level tokenization** (单字分词) — each Chinese character is a separate token. This avoids the need for word segmentation, which is error-prone for classical Chinese.

```python
from transformers import AutoTokenizer

# SikuBERT tokenizer
# Model: SIKU-Bert/sikuroberta (HuggingFace) or local
TOKENIZER_NAME = "SIKU-Bert/sikuroberta"  # Check exact model name

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

# Character-level: each 漢字 → one token
# Max sequence length for SikuBERT: 512 (standard BERT limit)
# For long texts, use sliding window with stride
MAX_SEQ_LEN = 510  # Reserve 2 for [CLS] and [SEP]
WINDOW_STRIDE = 256

def tokenize_windows(
    text: str,
    max_len: int = MAX_SEQ_LEN,
    stride: int = WINDOW_STRIDE,
) -> list[dict[str, object]]:
    """Sliding-window tokenization for long classical Chinese texts."""
    chars = list(text)
    windows: list[dict[str, object]] = []
    
    start = 0
    while start < len(chars):
        end = min(start + max_len, len(chars))
        window_text = "".join(chars[start:end])
        
        encoded = tokenizer(
            window_text,
            truncation=True,
            max_length=max_len + 2,  # +2 for special tokens
            padding="max_length",
            return_tensors="pt",
        )
        
        windows.append({
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "char_start": start,
            "char_end": end,
        })
        
        if end >= len(chars):
            break
        start += stride
    
    return windows
```

---

## 3. Named Entity Recognition

### 3.1 CHisIEC Entity Types

| Type | Label | Examples |
|------|-------|----------|
| Person | `PER` | 劉邦, 韓信, 張良 |
| Location | `LOC` | 長安, 洛陽, 函谷關 |
| Official Title | `OFI` | 丞相, 太尉, 御史大夫 |
| Book/Text | `BOOK` | 史記, 尚書, 春秋 |

### 3.2 Model Architecture

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Literal

EntityType = Literal["PER", "LOC", "OFI", "BOOK"]
ENTITY_TYPES: list[EntityType] = ["PER", "LOC", "OFI", "BOOK"]
NUM_ENTITY_TYPES = len(ENTITY_TYPES)

# BIO tagging: B-PER, I-PER, B-LOC, I-LOC, ..., O
ID2LABEL: dict[int, str] = {}
LABEL2ID: dict[str, int] = {"O": 0}
for i, et in enumerate(ENTITY_TYPES):
    LABEL2ID[f"B-{et}"] = 1 + i * 2
    LABEL2ID[f"I-{et}"] = 2 + i * 2
    ID2LABEL[1 + i * 2] = f"B-{et}"
    ID2LABEL[2 + i * 2] = f"I-{et}"
ID2LABEL[0] = "O"

NUM_LABELS = len(LABEL2ID)


class SikuBERTNER(nn.Module):
    """NER model: SikuBERT backbone + token-level linear classifier."""

    def __init__(self, model_name: str = TOKENIZER_NAME, dropout: float = 0.1) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, config=config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, NUM_LABELS)
        # Loss: ignore padding tokens (label = -100)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        input_ids: torch.Tensor,       # (B, L)
        attention_mask: torch.Tensor,  # (B, L)
        labels: torch.Tensor | None = None,  # (B, L)
    ) -> dict[str, torch.Tensor]:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # (B, L, H)
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)  # (B, L, N_LABELS)
        
        loss: torch.Tensor | None = None
        if labels is not None:
            loss = self.loss_fn(logits.view(-1, NUM_LABELS), labels.view(-1))
        
        return {"loss": loss, "logits": logits}
```

### 3.3 Training Pipeline

```python
from transformers import TrainingArguments, Trainer
from torch.utils.data import Dataset
import json

class CHisIECDataset(Dataset):
    """Load CHisIEC NER data (JSON format expected)."""
    
    def __init__(self, data_path: Path) -> None:
        with open(data_path, encoding="utf-8") as f:
            self.data: list[dict] = json.load(f)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.data[idx]
        encoded = tokenizer(
            item["text"],
            truncation=True,
            max_length=MAX_SEQ_LEN,
            padding="max_length",
            return_tensors="pt",
        )
        # Convert entity spans to BIO labels
        labels = self._spans_to_bio(item["text"], item.get("entities", []))
        # Pad/truncate to match tokenized length
        labels = labels[:MAX_SEQ_LEN] + [-100] * max(0, MAX_SEQ_LEN - len(labels))
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    
    @staticmethod
    def _spans_to_bio(text: str, entities: list[dict]) -> list[int]:
        labels = [0] * len(text)  # All "O"
        for ent in entities:
            et = ent["type"]
            if et not in ENTITY_TYPES:
                continue
            start, end = ent["start"], ent["end"]
            labels[start] = LABEL2ID[f"B-{et}"]
            for i in range(start + 1, end):
                labels[i] = LABEL2ID[f"I-{et}"]
        return labels


def train_ner(
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    batch_size: int = 16,
    epochs: int = 5,
    lr: float = 2e-5,
) -> None:
    """Fine-tune SikuBERT for NER on CHisIEC."""
    model = SikuBERTNER()
    train_dataset = CHisIECDataset(train_path)
    val_dataset = CHisIECDataset(val_path)
    
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=True,  # Use mixed precision
        dataloader_num_workers=4,
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    trainer.train()
    model.bert.save_pretrained(output_dir / "best_model")
    tokenizer.save_pretrained(output_dir / "best_model")
```

### 3.4 Inference with Sliding Window

```python
@dataclass(frozen=True)
class EntityMention:
    mention_id: str       # UUID
    entity_text: str
    entity_type: EntityType
    char_start: int       # Character offset in source text
    char_end: int
    confidence: float
    source_doc: str       # e.g., "漢書.武帝本紀"
    year: int             # Gregorian year (negative for BCE)

def extract_entities(
    model: SikuBERTNER,
    text: str,
    source_doc: str,
    year: int,
    confidence_threshold: float = 0.7,
) -> list[EntityMention]:
    """Extract entities from a long text using sliding windows."""
    model.eval()
    mentions: list[EntityMention] = []
    seen_spans: set[tuple[int, int, str]] = set()
    
    windows = tokenize_windows(text)
    
    with torch.no_grad():
        for window in windows:
            logits = model(
                input_ids=window["input_ids"],
                attention_mask=window["attention_mask"],
            )["logits"]  # (1, L, N_LABELS)
            
            probs = torch.softmax(logits, dim=-1).squeeze(0)  # (L, N_LABELS)
            preds = torch.argmax(logits, dim=-1).squeeze(0)    # (L,)
            
            # Decode BIO to spans
            i = 0
            while i < len(preds):
                label_id = preds[i].item()
                if label_id == 0:  # "O"
                    i += 1
                    continue
                
                label_str = ID2LABEL.get(label_id, "O")
                if label_str.startswith("B-"):
                    et = label_str[2:]  # Extract entity type after "B-"
                    start = i
                    i += 1
                    while i < len(preds) and ID2LABEL.get(preds[i].item(), "").startswith("I-"):
                        i += 1
                    end = i
                    
                    # Map token position back to character position
                    char_start = window["char_start"] + start
                    char_end = window["char_start"] + end
                    span_key = (char_start, char_end, et)
                    
                    if span_key in seen_spans:
                        continue
                    seen_spans.add(span_key)
                    
                    conf = float(probs[start:end, :].max(dim=-1).values.mean())
                    if conf >= confidence_threshold:
                        mentions.append(EntityMention(
                            mention_id=f"{source_doc}_{char_start}_{char_end}",
                            entity_text=text[char_start:char_end],
                            entity_type=et,
                            char_start=char_start,
                            char_end=char_end,
                            confidence=conf,
                            source_doc=source_doc,
                            year=year,
                        ))
                else:
                    i += 1
    
    return mentions
```

---

## 4. Relation Extraction

### 4.1 CHisIEC Relation Types

| Relation | Subject Type | Object Type | Example |
|----------|-------------|-------------|---------|
| `HOLDS_OFFICE` | PER | OFI | 蕭何 → 丞相 |
| `PARTICIPATES_IN` | PER | Event | 韓信 → 垓下之戰 |
| `LOCATED_AT` | Event/LOC | LOC | 長安 → 關中 |

### 4.2 Model Architecture (Entity Pair Classification)

```python
class SikuBERTRelationExtractor(nn.Module):
    """Relation extraction: (entity1, entity2) → relation type classifier."""

    def __init__(
        self,
        model_name: str = TOKENIZER_NAME,
        num_relations: int = 3,  # HOLDS_OFFICE, PARTICIPATES_IN, LOCATED_AT
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, config=config)
        self.dropout = nn.Dropout(dropout)
        # Classifier: concat([CLS], entity1_mean, entity2_mean)
        self.classifier = nn.Linear(config.hidden_size * 3, num_relations + 1)  # +1 for "no_relation"
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        e1_start: torch.Tensor,  # (B,) entity1 token position
        e1_end: torch.Tensor,
        e2_start: torch.Tensor,
        e2_end: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (B, L, H)
        
        # Get [CLS] and entity span mean representations
        cls_repr = hidden[:, 0, :]  # (B, H)
        
        batch_size = hidden.size(0)
        e1_repr = torch.stack([
            hidden[b, e1_start[b]:e1_end[b], :].mean(dim=0)
            for b in range(batch_size)
        ])  # (B, H)
        e2_repr = torch.stack([
            hidden[b, e2_start[b]:e2_end[b], :].mean(dim=0)
            for b in range(batch_size)
        ])  # (B, H)
        
        combined = torch.cat([cls_repr, e1_repr, e2_repr], dim=-1)
        combined = self.dropout(combined)
        logits = self.classifier(combined)
        
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)
        
        return {"loss": loss, "logits": logits}
```

---

## 5. Event Detection

### 5.1 Event Type Taxonomy

```python
from enum import StrEnum

class EventCategory(StrEnum):
    POLITICAL = "政治"
    ECONOMIC = "经济"
    IDEOLOGICAL = "意识形态"
    EXTERNAL = "外部"
    REPAIR = "修复"
    SOCIAL = "社会"

# CHED 72 types + 15 custom types
THEORY_EVENT_TYPES: dict[str, EventCategory] = {
    # CHED existing types (subset relevant to theory)
    "rebellion": EventCategory.SOCIAL,
    "war": EventCategory.EXTERNAL,
    "famine": EventCategory.ECONOMIC,
    "appointment": EventCategory.POLITICAL,
    "death": EventCategory.POLITICAL,
    "enthronement": EventCategory.POLITICAL,
    
    # Custom theory-specific types
    "corruption_event": EventCategory.POLITICAL,
    "purge_event": EventCategory.POLITICAL,
    "factional_strife": EventCategory.POLITICAL,
    "succession_crisis": EventCategory.POLITICAL,
    "land_concentration": EventCategory.ECONOMIC,
    "famine_event": EventCategory.ECONOMIC,
    "tax_revolt": EventCategory.ECONOMIC,
    "corvée_abuse": EventCategory.ECONOMIC,
    "heterodoxy_event": EventCategory.IDEOLOGICAL,
    "ideological_deviation": EventCategory.IDEOLOGICAL,
    "border_war": EventCategory.EXTERNAL,
    "nomadic_invasion": EventCategory.EXTERNAL,
    "reform_event": EventCategory.REPAIR,
    "restoration_event": EventCategory.REPAIR,
    "new_dynasty_founding": EventCategory.REPAIR,
}

ALL_EVENT_TYPES = list(THEORY_EVENT_TYPES.keys())
NUM_EVENT_TYPES = len(ALL_EVENT_TYPES)
```

### 5.2 Multi-Label Event Classifier

```python
class SikuBERTEventClassifier(nn.Module):
    """Multi-label event detection: one sentence → multiple event types."""

    def __init__(
        self,
        model_name: str = TOKENIZER_NAME,
        num_event_types: int = NUM_EVENT_TYPES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, config=config)
        self.dropout = nn.Dropout(dropout)
        # [CLS] token → multi-label logits
        self.classifier = nn.Linear(config.hidden_size, num_event_types)
        # Multi-label binary cross-entropy
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,  # (B, NUM_EVENT_TYPES) binary
    ) -> dict[str, torch.Tensor]:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # (B, H)
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)  # (B, NUM_EVENT_TYPES)
        
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
        
        return {"loss": loss, "logits": logits}

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        threshold: float = 0.5,
    ) -> list[list[str]]:
        """Predict event types for each sentence."""
        self.eval()
        with torch.no_grad():
            logits = self(input_ids=input_ids, attention_mask=attention_mask)["logits"]
            probs = torch.sigmoid(logits)
            preds: list[list[str]] = []
            for i in range(probs.size(0)):
                event_types = [
                    ALL_EVENT_TYPES[j]
                    for j in range(NUM_EVENT_TYPES)
                    if probs[i, j] > threshold
                ]
                preds.append(event_types)
        return preds
```

### 5.3 Active Learning Loop

```python
import numpy as np
from scipy.stats import entropy

class ActiveLearningLoop:
    """Uncertainty sampling for event annotation."""

    def __init__(
        self,
        model: SikuBERTEventClassifier,
        unlabeled_pool: list[dict[str, object]],
        annotation_budget: int = 200,
        batch_size: int = 32,
    ) -> None:
        self.model = model
        self.unlabeled = unlabeled_pool
        self.budget = annotation_budget
        self.batch_size = batch_size

    def uncertainty_scores(self) -> np.ndarray:
        """Compute per-sample uncertainty via prediction entropy."""
        self.model.eval()
        scores: list[float] = []
        
        for i in range(0, len(self.unlabeled), self.batch_size):
            batch = self.unlabeled[i:i + self.batch_size]
            input_ids = torch.stack([b["input_ids"] for b in batch])
            attention_mask = torch.stack([b["attention_mask"] for b in batch])
            
            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)["logits"]
                probs = torch.sigmoid(logits).cpu().numpy()
            
            # Multi-label entropy: average entropy across event types
            for p in probs:
                ent = entropy([p, 1 - p], axis=0).mean()
                scores.append(float(ent))
        
        return np.array(scores)

    def select_samples(self, n: int | None = None) -> list[int]:
        """Select top-n most uncertain samples by entropy."""
        if n is None:
            n = min(self.budget, len(self.unlabeled))
        scores = self.uncertainty_scores()
        indices = np.argsort(scores)[-n:]  # Highest uncertainty last
        return indices.tolist()
```

---

## 6. Temporal Normalization

```python
# Year normalization: 年号 → Gregorian year
# Based on Academia Sinica 兩千年中西曆轉換 database

import sqlite3
from pathlib import Path

class CalendarConverter:
    """Convert Chinese era names to Gregorian year ranges."""
    
    def __init__(self, db_path: Path = Path("data/calendar.db")) -> None:
        self.conn = sqlite3.connect(str(db_path))
        self._ensure_schema()
    
    def _ensure_schema(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS era_mapping (
                era_name TEXT NOT NULL,
                dynasty TEXT NOT NULL,
                start_year INTEGER NOT NULL,
                end_year INTEGER NOT NULL,
                PRIMARY KEY (era_name, dynasty)
            )
        """)
    
    def lookup(self, era_name: str, dynasty: str) -> tuple[int, int] | None:
        """Get (start_year, end_year) for an era name. Returns None if unknown."""
        row = self.conn.execute(
            "SELECT start_year, end_year FROM era_mapping WHERE era_name = ? AND dynasty = ?",
            (era_name, dynasty)
        ).fetchone()
        return (row[0], row[1]) if row else None

    def resolve_year(self, text: str, dynasty: str) -> int | None:
        """Resolve a year reference in text to Gregorian year."""
        # Pattern: "元光元年", "元光二年", etc.
        # Or: "武帝元光元年"
        import re
        # Match era name + year number pattern
        match = re.search(r"(\S{2,4})元?年", text)
        if not match:
            # Try "元年" pattern
            match = re.search(r"(\S{2,4})元年", text)
        if not match:
            return None
        
        era_name = match.group(1)
        year_range = self.lookup(era_name, dynasty)
        if year_range is None:
            return None
        
        start, _ = year_range
        # Try to extract specific year within era
        year_match = re.search(rf"{era_name}(\S?)年", text)
        if year_match:
            year_str = year_match.group(1)
            if year_str and year_str not in ("元",):
                try:
                    year_num = _chinese_num_to_int(year_str)
                    return start + year_num - 1
                except ValueError:
                    pass
        
        return start

def _chinese_num_to_int(s: str) -> int:
    """Convert Chinese numeral to integer: 一→1, 二十→20, etc."""
    mapping = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
               "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if s in mapping:
        return mapping[s]
    if s.endswith("十"):
        return mapping.get(s[:-1], 1) * 10
    if "十" in s:
        parts = s.split("十")
        tens = mapping.get(parts[0], 1) * 10
        ones = mapping.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
        return tens + ones
    raise ValueError(f"Cannot parse Chinese numeral: {s}")
```

---

## 7. Diachronic Evaluation

```python
# Split test sets by historical period
EARLY_DYNASTIES: list[str] = ["漢書", "後漢書", "三國志", "晉書"]       # ~200 BC – 420 AD
MIDDLE_DYNASTIES: list[str] = ["舊唐書", "新唐書", "宋史"]               # 600 – 1300 AD
LATE_DYNASTIES: list[str] = ["元史", "明史"]                            # 1300 – 1900 AD

def evaluate_per_stratum(
    model: SikuBERTNER,
    test_sets: dict[str, Path],  # {"early": path, "middle": path, "late": path}
) -> dict[str, float]:
    """Report per-stratum F1 scores for diachronic robustness check."""
    from seqeval.metrics import f1_score as seq_f1
    
    results: dict[str, float] = {}
    for stratum, path in test_sets.items():
        # Run inference and compute sequence-level F1
        # ... (implementation omitted for brevity)
        results[stratum] = 0.0  # Replace with actual computation
    return results

# If per-stratum F1 < 0.60, train period-specific adapter layers:
class PeriodAdapter(nn.Module):
    """Lightweight adapter for period-specific fine-tuning."""
    def __init__(self, hidden_size: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck)
        self.up = nn.Linear(bottleneck, hidden_size)
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(x)))  # Residual connection
```

---

## 8. Output Specification

### 8.1 JSON-Lines Schema

```json
{
  "event_id": "han_wudi_141BC_0012",
  "event_type": "border_war",
  "event_category": "外部",
  "trigger_span": "匈奴入上谷",
  "trigger_char_start": 1234,
  "trigger_char_end": 1240,
  "arguments": {
    "agent": {"text": "匈奴", "entity_id": "ent_0432", "type": "PER"},
    "location": {"text": "上谷", "entity_id": "ent_0188", "type": "LOC"}
  },
  "time": {
    "era_name": "元光六年",
    "gregorian_year": -129,
    "reign_period": "漢武帝",
    "dynasty": "西漢"
  },
  "confidence": 0.87,
  "provenance": {
    "source": "漢書",
    "chapter": "武帝紀",
    "ctext_urn": "ctp:han-shu/wu-di-ji",
    "sentence_index": 42
  }
}
```

### 8.2 Real Historical Event Example

From 漢書·武帝紀, year 元光六年 (-129 BC):

```json
{
  "event_id": "han_wudi_-129_border_war_001",
  "event_type": "border_war",
  "event_category": "外部",
  "trigger_span": "匈奴入上谷殺略吏民",
  "trigger_char_start": 2456,
  "trigger_char_end": 2467,
  "arguments": {
    "agent": {"text": "匈奴", "entity_id": "han_per_xiongnu", "type": "PER"},
    "location": {"text": "上谷", "entity_id": "han_loc_shanggu", "type": "LOC"},
    "patient": {"text": "吏民", "entity_id": null, "type": null}
  },
  "time": {
    "era_name": "元光六年",
    "gregorian_year": -129,
    "reign_period": "漢武帝",
    "dynasty": "西漢"
  },
  "confidence": 0.92,
  "provenance": {
    "source": "漢書",
    "chapter": "武帝紀",
    "ctext_urn": "ctp:han-shu/wu-di-ji",
    "sentence_index": 67
  }
}
```

---

## 9. Performance Benchmarks

| Metric | Value | Notes |
|--------|-------|-------|
| Throughput (NER inference) | ~5,000 chars/sec | A100 40GB, batch_size=32 |
| Throughput (event detection) | ~8,000 chars/sec | Simpler model (single [CLS] prediction) |
| GPU memory (training) | ~12GB | SikuBERT-base (~110M params), fp16 |
| GPU memory (inference) | ~4GB | No gradients, no optimizer states |
| Total corpus (24 Histories) | ~40M chars | ~2 hours for full extraction on A100 |
| MVP corpus (Han + Tang) | ~8M chars | ~25 minutes |
| Recommended batch size (train) | 16–32 | Depends on GPU memory |
| Recommended batch size (infer) | 64–128 | Memory-efficient |

---

## 10. Training Hyperparameters

```yaml
# configs/nlp_training.yaml
ner:
  model: "SIKU-Bert/sikuroberta"
  epochs: 5
  batch_size: 16
  learning_rate: 2.0e-5
  warmup_ratio: 0.1
  weight_decay: 0.01
  max_seq_len: 510
  fp16: true

event_detection:
  model: "SIKU-Bert/sikuroberta"
  epochs: 8
  batch_size: 32
  learning_rate: 3.0e-5
  warmup_ratio: 0.1
  weight_decay: 0.01
  max_seq_len: 510
  fp16: true
  # Multi-label specific
  pos_weight: null  # Auto-computed from class imbalance
  threshold: 0.5

relation_extraction:
  model: "SIKU-Bert/sikuroberta"
  epochs: 5
  batch_size: 16
  learning_rate: 2.0e-5
  warmup_ratio: 0.1
  weight_decay: 0.01
  max_seq_len: 510
  fp16: true
```

---

## 11. Data Flow Summary

```
CTEXT API ──► CorpusDocuments (JSON)
                 │
                 ▼
           Sentence Splitter
                 │
                 ▼
           ┌─────────────────┐
           │  SikuBERT NER   │ ──► EntityMentions (JSON-Lines)
           └─────────────────┘
                 │
                 ▼
           ┌─────────────────┐
           │  SikuBERT RE    │ ──► RelationMentions (JSON-Lines)
           └─────────────────┘
                 │
                 ▼
           ┌─────────────────┐
           │ Event Classifier│ ──► EventMentions (JSON-Lines)
           └─────────────────┘
                 │
                 ▼
           Calendar Normalizer (年号→Gregorian)
                 │
                 ▼
           Final: timestamped events + entities + relations
                 │
                 ▼
           Feed into Knowledge Graph / Time Series pipeline
```
