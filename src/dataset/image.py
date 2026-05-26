import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def find_images_recursive(root_dir: str):
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.lower().endswith(IMG_EXTS):
                paths.append(os.path.join(dirpath, fn))
    return paths


def parse_numeric_stem(path: str):
    """Return integer if filename stem is numeric, else None."""
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    try:
        return int(stem)
    except ValueError:
        return None


def process_one(in_path: str, out_dir: str, size: int):
    num = parse_numeric_stem(in_path)
    if num is None:
        return ("skip_non_numeric", in_path, None, "filename stem is not an int")

    out_name = f"{num:05d}.png"
    out_path = os.path.join(out_dir, out_name)

    img = cv2.imread(in_path, cv2.IMREAD_COLOR)
    if img is None:
        return ("read_fail", in_path, out_path, "cv2.imread returned None")

    # Resize image (bilinear)
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)

    ok = cv2.imwrite(out_path, resized)
    if not ok:
        return ("write_fail", in_path, out_path, "cv2.imwrite failed")

    return ("ok", in_path, out_path, "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="원본 이미지 폴더 (재귀 탐색)")
    parser.add_argument("--out", required=True, help="출력 폴더")
    parser.add_argument("--size", type=int, default=512, help="리사이즈 크기 (기본 512)")
    parser.add_argument("--workers", type=int, default=4, help="병렬 프로세스 수 (기본 4)")
    parser.add_argument("--overwrite", action="store_true", help="이미 존재해도 덮어쓰기")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    all_imgs = find_images_recursive(args.input)
    # 숫자 파일만 대상으로 삼되, 미리 거르면 작업 수 줄어듦
    tasks = []
    for p in all_imgs:
        num = parse_numeric_stem(p)
        if num is None:
            continue
        out_name = f"{num:05d}.png"
        out_path = os.path.join(args.out, out_name)
        if (not args.overwrite) and os.path.exists(out_path):
            continue
        tasks.append(p)

    total = len(tasks)
    print(f"입력에서 이미지 파일 {len(all_imgs)}개 발견")
    print(f"처리 대상(숫자 파일, overwrite 조건 반영): {total}개")
    if total == 0:
        print("처리할 파일이 없습니다.")
        return

    done = 0
    ok_cnt = 0
    skip_cnt = 0
    fail_cnt = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_one, p, args.out, args.size) for p in tasks]

        for fut in as_completed(futures):
            status, in_path, out_path, msg = fut.result()
            done += 1

            if status == "ok":
                ok_cnt += 1
            elif status.startswith("skip"):
                skip_cnt += 1
            else:
                fail_cnt += 1
                print(f"[FAIL] {status} | in={in_path} | out={out_path} | {msg}")

            if done == 1 or done % 200 == 0 or done == total:
                print(f"진행: {done}/{total} | ok={ok_cnt} skip={skip_cnt} fail={fail_cnt}")

    print("완료!")
    print(f"최종: ok={ok_cnt}, skip={skip_cnt}, fail={fail_cnt}, total={total}")


if __name__ == "__main__":
    main()
