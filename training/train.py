# 비명 감지 분류기 학습과 평가
#
# 하는 일
#   1. 1초 구간마다 YAMNet 특징값(1024개)을 뽑아 저장한다 (한 번만 뽑고 다시 쓴다)
#   2. 학습 데이터로 분류기 두 종류를 학습하고, 검증 데이터에서 더 나은 것을 고른다
#   3. 검증 데이터로 기준값을 정하고, 평가 데이터로 감지율과 오탐을 잰다
#   4. 분류기를 ONNX로 저장한다
#
# 사용법
#   python training/train.py --data-root D:\aihub-solux
import argparse
import csv
import hashlib
import json
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

SAMPLE_RATE = 16000
WINDOW = SAMPLE_RATE
DEV_FALSE_ALARM = 0.01   # 검증 데이터의 비명 아닌 구간 중 이 비율까지만 비명으로 잘못 잡는 기준값을 고른다


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def extract(processed, model_path, rows):
    # 구간 목록이 그대로면 저장해 둔 특징값을 다시 쓴다
    key = hashlib.sha256("|".join(f"{r['path']}:{r['start']}" for r in rows).encode("utf-8")).hexdigest()
    cache = processed / f"embeddings_{key[:12]}.npy"
    if cache.exists():
        return np.load(cache)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    features = np.zeros((len(rows), 1024), dtype=np.float32)
    current, audio = None, None
    for i, row in enumerate(rows):
        if row["path"] != current:
            current, audio = row["path"], read_wav(processed / row["path"])
        start = int(row["start"])
        window = audio[start:start + WINDOW]
        window = np.pad(window, (0, WINDOW - len(window)))
        features[i] = session.run(None, {input_name: window})[1][0]
        if (i + 1) % 20000 == 0:
            print(f"  특징 추출 {i + 1}/{len(rows)}", flush=True)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, features)
    tmp.replace(cache)
    return features


def has_event(hits, need):
    # 연속 need개 구간이 비명이면 이벤트. 구간이 need개보다 적은 짧은 파일은 모두 비명이어야 한다
    need = min(need, len(hits))
    run = 0
    for hit in hits:
        run = run + 1 if hit else 0
        if run >= need:
            return True
    return False


def count_events(hits, need):
    events, run = 0, 0
    for hit in hits:
        run = run + 1 if hit else 0
        if run == need:
            events += 1
    return events


def main():
    parser = argparse.ArgumentParser(description="비명 감지 분류기 학습")
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    processed = args.data_root / "processed"
    yamnet = args.data_root / "models" / "yamnet" / "yamnet.onnx"
    out = args.data_root / "models" / "classifier"
    out.mkdir(parents=True, exist_ok=True)

    with open(processed / "manifest_v2.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (r["path"], int(r["start"])))
    features = extract(processed, yamnet, rows)
    labels = np.array([int(r["label"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    train, dev = split == "train", split == "dev"

    candidates = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3,
                                                             early_stopping=True, max_iter=100,
                                                             random_state=42)),
    }
    # 비명 구간이 훨씬 적으므로 두 분류의 비중을 맞춘다
    weight = compute_sample_weight("balanced", labels[train])
    best_name, best_model, best_score = None, None, -1.0
    for name, model in candidates.items():
        step = model.steps[-1][0]
        model.fit(features[train], labels[train], **{f"{step}__sample_weight": weight})
        score = average_precision_score(labels[dev], model.predict_proba(features[dev])[:, 1])
        print(f"{name}: 검증 평균 정밀도 {score:.4f}", flush=True)
        if score > best_score:
            best_name, best_model, best_score = name, model, score

    scores = best_model.predict_proba(features)[:, 1]
    threshold = float(np.quantile(scores[dev & (labels == 0)], 1 - DEV_FALSE_ALARM))
    recall = float((scores[dev & (labels == 1)] > threshold).mean())
    print(f"\n선택: {best_name}, 기준값 {threshold:.3f}")
    print(f"검증: 비명 구간의 {recall:.1%}를 감지 (비명 아닌 구간 오탐 {DEV_FALSE_ALARM:.0%} 기준)")

    files = defaultdict(list)   # (용도, 파일) -> 시간 순서의 구간별 감지 여부
    for row, score in zip(rows, scores):
        files[(row["split"], row["path"], row["source"])].append((score > threshold, int(row["label"])))

    report = {"model": best_name, "threshold": threshold, "dev_recall": recall}
    for need in (1, 2):
        print(f"\n[연속 {need}구간이면 감지]")
        for name in ("eval_a", "eval_b"):
            found = [has_event([h for h, _ in v], need) for (s, _, _), v in files.items()
                     if s == name and v[0][1] == 1]
            report[f"{name}_detect_{need}"] = float(np.mean(found))
            print(f"  {name}: 비명 파일 {len(found)}개 중 {np.mean(found):.1%} 감지")
        events, seconds = 0, 0.0
        for (s, path, _), v in files.items():
            if s != "eval_outdoor":
                continue
            events += count_events([h for h, _ in v], need)
            with wave.open(str(processed / path), "rb") as w:
                seconds += w.getnframes() / SAMPLE_RATE
        report[f"outdoor_alarms_per_hour_{need}"] = events / (seconds / 3600)
        print(f"  실외 소리 {seconds / 3600:.1f}시간: 오탐 {events}번 (1시간에 {events / (seconds / 3600):.1f}번)")

    onnx_model = to_onnx(best_model, features[:1], options={"zipmap": False})
    target = out / "scream_classifier.onnx"
    target.write_bytes(onnx_model.SerializeToString())
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    converted = session.run(None, {session.get_inputs()[0].name: features[:2000]})[1][:, 1]
    print(f"\nONNX 변환 확인: 원본과 최대 차이 {np.abs(converted - scores[:2000]).max():.5f}")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"저장: {target}")


if __name__ == "__main__":
    main()
