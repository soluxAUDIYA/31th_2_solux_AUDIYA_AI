# 비명 감지 학습용 전처리
#
# 하는 일
#   1. WAV를 16kHz, 모노, 16bit로 바꿔서 저장한다
#   2. 파일마다 라벨(비명 1, 비명 아님 0)과 용도(학습, 검증, 평가)를 정한다
#   3. 1초 구간 목록(manifest.csv)을 만든다
#
# 사용법
#   python training/preprocess.py --data-root D:\aihub-solux
#   python training/preprocess.py --data-root D:\aihub-solux --limit 20   (시험 실행)
import argparse
import csv
import json
import os
import random
import sys
import wave
import zipfile
from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
WINDOW = SAMPLE_RATE          # 1초
HOP = SAMPLE_RATE // 2        # 0.5초씩 옮긴다
LABEL_DIR = "088.위급상황_음성-음향_데이터/01.데이터/{split}/라벨링데이터_수정/{category}.zip"
RAW_DIR = "raw/{split}/{category}_1"

# (AI 허브 폴더, 분류, 데이터 이름)
SOURCES = [
    ("1.Training", "1.강제추행(성범죄)", "train_harassment"),
    ("2.Validation", "1.강제추행(성범죄)", "eval_a_harassment"),
    ("2.Validation", "3.절도범죄", "eval_b_theft"),
    ("2.Validation", "16.실외", "outdoor"),
]

# 학습 데이터에서 검증용으로 떼어 두는 비율 (임계값을 고를 때 쓴다)
DEV_RATIO = 0.1
# 실외 소리 중 평가용 비율 (파일 단위로 나눠 학습에 쓴 소리가 평가에 들어가지 않게 한다)
OUTDOOR_EVAL_RATIO = 0.3
# 실외 소리는 파일이 길어서, 학습에는 파일마다 이 개수까지만 구간을 뽑는다
OUTDOOR_TRAIN_WINDOWS = 10


def read_labels(zip_path):
    # 파일 이름 -> 비명이면 1, 아니면 0
    labels = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".json"):
                continue
            data = json.loads(zf.read(name).decode("utf-8-sig"))
            is_scream = any("비명" in a.get("categories", {}).get("category_03", "")
                            for a in data.get("annotations", []))
            labels[Path(name).stem] = int(is_scream)
    return labels


def load_audio(path):
    # WAV를 읽어 16kHz 모노 float32(-1~1)로 바꾼다
    with wave.open(str(path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError(f"지원하지 않는 비트 수: {width * 8}")
    audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        g = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g)
    return audio.astype(np.float32)


def save_audio(path, audio):
    # 중간에 끊겨도 반쪽 파일이 남지 않게 임시 파일에 쓴 뒤 이름을 바꾼다
    pcm = (np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2")
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def window_starts(length):
    # 1초보다 짧으면 구간 1개(학습할 때 0으로 채운다), 길면 0.5초씩 옮기고 마지막 구간은 끝에 맞춘다
    if length <= WINDOW:
        return [0]
    starts = list(range(0, length - WINDOW + 1, HOP))
    if starts[-1] != length - WINDOW:
        starts.append(length - WINDOW)
    return starts


def assign_split(source, stem, seed):
    # 파일 이름과 seed로 정해서, 다시 실행해도 같은 결과가 나온다
    if source == "eval_a_harassment":
        return "eval_a"
    if source == "eval_b_theft":
        return "eval_b"
    r = random.Random(f"{seed}:{stem}").random()
    if source == "outdoor":
        return "eval_outdoor" if r < OUTDOOR_EVAL_RATIO else "train"
    return "dev" if r < DEV_RATIO else "train"


def main():
    parser = argparse.ArgumentParser(description="비명 감지 학습용 전처리")
    parser.add_argument("--data-root", required=True, type=Path, help="raw 폴더와 라벨이 있는 폴더")
    parser.add_argument("--out", type=Path, help="결과 폴더 (기본: <data-root>/processed)")
    parser.add_argument("--limit", type=int, help="분류마다 이 개수만 처리 (시험용)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = args.out or args.data_root / "processed"

    rows, failed = [], []
    for split_dir, category, source in SOURCES:
        labels = read_labels(args.data_root / LABEL_DIR.format(split=split_dir, category=category))
        raw_dir = args.data_root / RAW_DIR.format(split=split_dir, category=category)
        wavs = sorted(raw_dir.rglob("*.wav"))
        if not wavs:
            sys.exit(f"WAV가 없습니다: {raw_dir}")
        if args.limit:
            wavs = random.Random(args.seed).sample(wavs, min(args.limit, len(wavs)))
        wav_out = out / "wav" / source
        wav_out.mkdir(parents=True, exist_ok=True)

        for i, path in enumerate(wavs, 1):
            stem = path.stem.removesuffix("_label")
            if stem not in labels:
                failed.append((path, "라벨 없음"))
                continue
            target = wav_out / f"{stem}.wav"
            try:
                if target.exists():   # 이미 만든 파일은 다시 만들지 않는다
                    with wave.open(str(target), "rb") as w:
                        length = w.getnframes()
                else:
                    audio = load_audio(path)
                    length = len(audio)
                    if length:
                        save_audio(target, audio)
            except (wave.Error, ValueError, EOFError, OSError) as e:
                failed.append((path, str(e)))
                continue
            if not length:
                failed.append((path, "빈 파일"))
                continue

            split = assign_split(source, stem, args.seed)
            starts = window_starts(length)
            if source == "outdoor" and split == "train" and len(starts) > OUTDOOR_TRAIN_WINDOWS:
                starts = sorted(random.Random(f"{args.seed}:{stem}:w").sample(starts, OUTDOOR_TRAIN_WINDOWS))
            for start in starts:
                rows.append({"path": target.relative_to(out).as_posix(), "start": start,
                             "label": labels[stem], "split": split, "source": source})
            if i % 2000 == 0:
                print(f"  {source} {i}/{len(wavs)}", flush=True)
        print(f"{source}: {len(wavs)}개 처리", flush=True)

    if not rows:
        sys.exit("만든 구간이 없습니다.")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n[1초 구간 수] 용도 / 라벨(1=비명)")
    for (split, label), n in sorted(Counter((r["split"], r["label"]) for r in rows).items()):
        print(f"  {split:13s} {label}: {n}")
    print(f"\n저장: {out / 'manifest.csv'}")
    if failed:
        print(f"\n처리하지 못한 파일 {len(failed)}개")
        for path, reason in failed[:10]:
            print(f"  {path.name}: {reason}")


if __name__ == "__main__":
    main()
