import os
import json
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np


def make_black_mask(out_path: str, size: int, overwrite: bool):
    if (not overwrite) and os.path.exists(out_path):
        return ("skip_exists", out_path)

    mask = np.zeros((size, size), dtype=np.uint8)  # all black
    ok = cv2.imwrite(out_path, mask)
    if not ok:
        return ("write_fail", out_path)

    return ("ok", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="mismatch.json 경로")
    parser.add_argument("--out", required=True, help="검은색 hair 마스크 저장 폴더")
    parser.add_argument("--size", type=int, default=512, help="마스크 크기 (기본 512)")
    parser.add_argument("--workers", type=int, default=8, help="병렬 프로세스 수 (기본 8)")
    parser.add_argument("--overwrite", action="store_true", help="이미 존재해도 덮어쓰기")
    parser.add_argument("--key", default="missing_hair_mask_for_images",
                        help="json에서 사용할 리스트 키 (기본: missing_hair_mask_for_images)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    with open(args.json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.key not in data:
        raise KeyError(f"JSON에 '{args.key}' 키가 없습니다. 사용 가능한 키: {list(data.keys())}")

    ids = data[args.key]
    if not isinstance(ids, list):
        raise ValueError(f"'{args.key}' 값이 list가 아닙니다.")

    total = len(ids)
    print(f"대상 ID 개수: {total}")
    if total == 0:
        print("생성할 마스크가 없습니다.")
        return

    tasks = []
    for s in ids:
        # 보통 '00064' 같은 문자열. 안전하게 문자열화
        sid = str(s)
        out_name = f"{sid}_hair.png"
        out_path = os.path.join(args.out, out_name)
        tasks.append(out_path)

    done = 0
    ok_cnt = 0
    skip_cnt = 0
    fail_cnt = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(make_black_mask, p, args.size, args.overwrite) for p in tasks]

        for fut in as_completed(futures):
            status, out_path = fut.result()
            done += 1

            if status == "ok":
                ok_cnt += 1
            elif status.startswith("skip"):
                skip_cnt += 1
            else:
                fail_cnt += 1
                print(f"[FAIL] {status} | out={out_path}")

            if done == 1 or done % 200 == 0 or done == total:
                print(f"진행: {done}/{total} | ok={ok_cnt} skip={skip_cnt} fail={fail_cnt}")

    print("완료!")
    print(f"최종: ok={ok_cnt}, skip={skip_cnt}, fail={fail_cnt}, total={total}")


if __name__ == "__main__":
    main()
