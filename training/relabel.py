# 비명 파일의 1초 구간을 다시 나눈다
#
# AI 허브의 "비명 소리" 라벨은 파일 전체에 붙어 있는데, 파일은 대개 "비명 뒤에 말"로 되어 있다.
# 그대로 학습하면 말소리도 비명으로 배우므로, 학습과 검증 데이터는 구간마다 라벨을 다시 정한다.
#   비명(1): 비명 점수가 높거나, 파일 맨 앞에서 말이 아닌 소리
#   비명 아님(0): 말 점수가 높고 비명 점수가 거의 없는 구간 (파일 맨 앞은 제외)
#   제외: 둘 중 어느 쪽인지 애매한 구간, 비명 구간을 하나도 못 찾은 파일 전체
# 평가 데이터(eval_*)는 "파일 안에서 한 번이라도 잡았는가"로 채점하므로 바꾸지 않는다.
#
# 사용법
#   python training/relabel.py --data-root D:\aihub-solux
import argparse
import csv
import random
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
WINDOW = SAMPLE_RATE

SCREAM_HIGH = 0.1     # 이 이상이면 비명으로 본다
SCREAM_NONE = 0.01    # 이보다 낮아야 말 구간으로 본다
SPEECH_HIGH = 0.7     # 이 이상이면 말로 본다
SPEECH_MIXED = 0.5    # 이 이상이면 비명 구간으로 쓰지 않는다
SILENCE_RMS = 0.01    # 이보다 작은 소리는 비명 구간으로 쓰지 않는다

REVIEW_COUNT = 10     # 직접 들어볼 샘플 개수 (분류마다)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def cut(audio, start):
    # 1초 구간을 잘라내고, 모자라면 0으로 채운다
    window = audio[start:start + WINDOW]
    return np.pad(window, (0, WINDOW - len(window)))


def decide(start, scream, speech, rms):
    if scream >= SCREAM_HIGH and speech < SPEECH_MIXED:
        return 1
    # 파일 맨 앞은 비명이 있는 자리라서, 말처럼 들려도 비명 아님으로 쓰지 않는다
    if start > 0 and speech >= SPEECH_HIGH and scream < SCREAM_NONE:
        return 0
    if start == 0 and speech < SPEECH_MIXED and rms >= SILENCE_RMS:
        return 1
    return None


def save_wav(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description="비명 파일의 구간 라벨 다시 나누기")
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    processed = args.data_root / "processed"
    model_dir = args.data_root / "models" / "yamnet"

    session = ort.InferenceSession(str(model_dir / "yamnet.onnx"), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    with open(model_dir / "yamnet_class_map.csv", encoding="utf-8") as f:
        names = [r["display_name"] for r in csv.DictReader(f)]
    scream_index, speech_index = names.index("Screaming"), names.index("Speech")

    with open(processed / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    targets = defaultdict(list)   # 다시 나눌 파일 -> 구간 목록
    result = []
    for row in rows:
        if row["split"] in ("train", "dev") and row["label"] == "1":
            targets[row["path"]].append(row)
        else:
            result.append(row)

    decided = defaultdict(list)   # 라벨(1, 0, None) -> 샘플 후보
    lost = 0                      # 비명 구간을 못 찾은 파일 수
    for i, (path, windows) in enumerate(targets.items(), 1):
        audio = read_wav(processed / path)
        labeled = []
        for row in windows:
            start = int(row["start"])
            window = cut(audio, start)
            scores = session.run(None, {input_name: window})[0][0]
            label = decide(start, scores[scream_index], scores[speech_index],
                           float(np.sqrt(np.mean(window ** 2))))
            labeled.append((row, start, label))
        # 비명을 못 찾은 파일은 어느 구간이 말인지 믿기 어려우므로 통째로 뺀다
        if not any(label == 1 for _, _, label in labeled):
            labeled = [(row, start, None) for row, start, _ in labeled]
            lost += 1
        for row, start, label in labeled:
            decided[label].append((path, start))
            if label is not None:
                result.append({**row, "label": label})
        if i % 2000 == 0:
            print(f"  {i}/{len(targets)}", flush=True)

    with open(processed / "manifest_v2.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(result)

    # 직접 들어보고 확인할 샘플
    review = processed / "review"
    review.mkdir(exist_ok=True)
    for old in review.glob("*.wav"):   # 이전 실행의 샘플은 지운다
        old.unlink()
    for label, name in ((1, "scream"), (0, "speech"), (None, "dropped")):
        picked = random.Random(42).sample(decided[label], min(REVIEW_COUNT, len(decided[label])))
        for n, (path, start) in enumerate(picked, 1):
            stem = Path(path).stem.split("_")[-1]
            save_wav(review / f"{name}_{n:02d}_{stem}.wav", cut(read_wav(processed / path), start))

    print(f"\n비명 파일 {len(targets)}개의 구간: 비명 {len(decided[1])}, 말 {len(decided[0])}, 제외 {len(decided[None])}")
    print(f"비명 구간이 하나도 없는 파일: {lost}개")
    print("\n[전체 1초 구간 수] 용도 / 라벨(1=비명)")
    for (split, label), n in sorted(Counter((r["split"], str(r["label"])) for r in result).items()):
        print(f"  {split:13s} {label}: {n}")


if __name__ == "__main__":
    main()
