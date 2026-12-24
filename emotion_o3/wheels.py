#!/usr/bin/env python3
"""Emotion-wheel label matching adapted from AffectGPT's evaluation code."""

# The seven mapping files in emotion_o3/emotion_wheel/ retain their original terms.
# Source: https://github.com/BeierLab/OPPO/tree/f25bac02bf1971b9a5e5a07d235ab3dada6506ab/affect_r1/emotion_wheel
from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List

WHEEL_NAMES = tuple(f"wheel{i}" for i in range(1, 6))
METRIC_NAMES = tuple(f"case3_wheel{i}_level1" for i in range(1, 6))
XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _xlsx_rows(path: Path) -> List[Dict[str, str]]:
    """Read the first XLSX worksheet with the standard library."""
    with zipfile.ZipFile(path) as archive:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", XLSX_NS):
                shared.append(
                    "".join(node.text or "" for node in item.findall(".//m:t", XLSX_NS))
                )

        sheet_name = next(
            name
            for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        root = ET.fromstring(archive.read(sheet_name))
        matrix: List[Dict[int, str]] = []
        for row in root.findall(".//m:sheetData/m:row", XLSX_NS):
            values: Dict[int, str] = {}
            for cell in row.findall("m:c", XLSX_NS):
                ref = cell.attrib.get("r", "A1")
                letters = re.match(r"[A-Z]+", ref)
                if not letters:
                    continue
                column = 0
                for letter in letters.group(0):
                    column = column * 26 + ord(letter) - ord("A") + 1
                column -= 1
                if cell.attrib.get("t") == "inlineStr":
                    value = "".join(
                        node.text or "" for node in cell.findall(".//m:t", XLSX_NS)
                    )
                else:
                    node = cell.find("m:v", XLSX_NS)
                    value = (
                        node.text if node is not None and node.text is not None else ""
                    )
                    if cell.attrib.get("t") == "s" and value:
                        value = shared[int(value)]
                values[column] = value
            matrix.append(values)

    if not matrix:
        return []
    headers = {column: value.strip() for column, value in matrix[0].items()}
    return [
        {header: row.get(column, "") for column, header in headers.items()}
        for row in matrix[1:]
    ]


def string_to_list(value: object) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    if not isinstance(value, str):
        return []
    value = value.strip()
    if not value or value.lower() == "nan":
        return []
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return [
        item.strip().lower()
        for item in re.split(r"['\",]", value)
        if item.strip() and item.strip() != ","
    ]


def load_gt_openset(csv_path: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = str(row.get("name", "")).strip()
            if name:
                result[name] = str(row.get("openset", ""))
    return result


class EmotionWheelMatcher:
    """Match open-set labels under any of AffectGPT's five level-1 wheels."""

    def __init__(self, root=None) -> None:
        self.root = Path(root) if root else Path(__file__).with_name("emotion_wheel")
        required = ["format.csv", "synonym.xlsx"] + [
            f"{name}.xlsx" for name in WHEEL_NAMES
        ]
        missing = [name for name in required if not (self.root / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing emotion-wheel files under {self.root}: {', '.join(missing)}"
            )
        self.format_to_raw = self._read_format_to_raw()
        self.synonym_to_raw = self._read_synonyms()
        self.wheel_maps = {
            (name, level): self._read_wheel(name, level)
            for name in WHEEL_NAMES
            for level in ("level1", "level2")
        }

    @staticmethod
    def _merge_dicts(
        left: Dict[str, List[str]], right: Dict[str, List[str]]
    ) -> Dict[str, List[str]]:
        merged: Dict[str, List[str]] = {}
        for key in set(left) | set(right):
            merged[key] = sorted(set(left.get(key, []) + right.get(key, [])))
        return merged

    def _read_format_to_raw(self) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = {}
        with (self.root / "format.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            for row in csv.DictReader(handle):
                raw = str(row.get("name", "")).strip().lower()
                if not raw:
                    continue
                for formatted in string_to_list(row.get("format", "")) + [raw]:
                    result.setdefault(formatted, []).append(raw)
        return result

    def _read_synonyms(self) -> Dict[str, List[str]]:
        rows = _xlsx_rows(self.root / "synonym.xlsx")
        merged: Dict[str, List[str]] = {}
        for run in (f"run{i}" for i in range(1, 9)):
            current: Dict[str, List[str]] = {}
            word_col = f"word_{run}"
            synonym_col = f"synonym_{run}"
            for row in rows:
                if not row.get(word_col):
                    continue
                raw = str(row[word_col]).strip().lower()
                current.setdefault(raw, []).append(raw)
                if row.get(synonym_col):
                    for synonym in string_to_list(str(row[synonym_col])):
                        current.setdefault(synonym, []).append(raw)
            merged = self._merge_dicts(merged, current)
        return merged

    def _read_wheel(self, wheel_name: str, target_level: str) -> Dict[str, str]:
        rows = _xlsx_rows(self.root / f"{wheel_name}.xlsx")
        hierarchy: Dict[str, Dict[str, List[str]]] = {}
        level1 = level2 = level3 = ""
        for row in rows:
            if row.get("level1"):
                level1 = str(row["level1"]).strip().lower()
            if row.get("level2"):
                level2 = str(row["level2"]).strip().lower()
            if row.get("level3"):
                level3 = str(row["level3"]).strip().lower()
            if not level1:
                continue
            hierarchy.setdefault(level1, {}).setdefault(level2, []).append(level3)

        result: Dict[str, str] = {}
        for level1, level2_items in hierarchy.items():
            if target_level == "level1":
                result[level1] = level1
                for level2, level3_items in level2_items.items():
                    result[level2] = level1
                    for level3 in level3_items:
                        result[level3] = level1
            else:
                result[level1] = sorted(level2_items)[0]
                for level2, level3_items in level2_items.items():
                    result[level2] = level2
                    for level3 in level3_items:
                        result[level3] = level2
        return result

    def map_labels(self, labels: Iterable[str], metric: str) -> List[str]:
        wheel_map: Dict[str, str] = {}
        if metric.startswith("case3"):
            _, wheel_name, level = metric.split("_")
            wheel_map = self.wheel_maps[(wheel_name, level)]
        result: List[str] = []
        for label in labels:
            label = label.strip().lower()
            mapped = ""
            if label not in self.format_to_raw:
                continue
            if metric == "case1":
                mapped = sorted(self.format_to_raw[label])[0]
            elif metric == "case2":
                stage1 = sorted(self.format_to_raw[label])[0]
                mapped = sorted(self.synonym_to_raw[stage1])[0]
            else:
                candidates = [
                    raw
                    for formatted in self.format_to_raw[label]
                    for raw in self.synonym_to_raw[formatted]
                ]
                for candidate in sorted(candidates):
                    if candidate in wheel_map:
                        mapped = wheel_map[candidate]
                        break
            if mapped:
                result.append(mapped)
        return result

    def calculate_metrics(
        self,
        ground_truth: Dict[str, object],
        predictions: Dict[str, object],
    ) -> Dict[str, Dict[str, float]]:
        """Reproduce OV-MER's macro precision/recall followed by harmonic F1."""
        results: Dict[str, Dict[str, float]] = {}
        for metric in METRIC_NAMES:
            sample_precision: List[float] = []
            sample_recall: List[float] = []
            for name, gt_value in ground_truth.items():
                gt = set(self.map_labels(string_to_list(gt_value), metric))
                pred = set(
                    self.map_labels(string_to_list(predictions.get(name, [])), metric)
                )
                if not gt:
                    continue
                if not pred:
                    sample_precision.append(0.0)
                    sample_recall.append(0.0)
                else:
                    overlap = len(gt & pred)
                    sample_precision.append(overlap / len(pred))
                    sample_recall.append(overlap / len(gt))

            precision = (
                sum(sample_precision) / len(sample_precision)
                if sample_precision
                else float("nan")
            )
            recall = (
                sum(sample_recall) / len(sample_recall)
                if sample_recall
                else float("nan")
            )
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            results[metric] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "samples": len(sample_precision),
            }
        return results

    def calculate_affectgpt_score(
        self,
        ground_truth: Dict[str, object],
        predictions: Dict[str, object],
    ) -> Dict[str, object]:
        """Reproduce AffectGPT's mean over five level-1 emotion wheels."""
        per_wheel = self.calculate_metrics(ground_truth, predictions)
        return {
            "f1": sum(values["f1"] for values in per_wheel.values()) / len(per_wheel),
            "precision": sum(values["precision"] for values in per_wheel.values())
            / len(per_wheel),
            "recall": sum(values["recall"] for values in per_wheel.values())
            / len(per_wheel),
            "per_wheel": per_wheel,
        }
