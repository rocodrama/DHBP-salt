import os
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def find_files_recursive(root_dir: str):
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.lower().endswith(IMG_EXTS):
                paths.append(os.path.join(dirpath, fn))
    return paths


def classify_mask(path: str):
    """
    Returns: ("hair"|"skin"|None, base_filename)
    We match filenames like: 00000_hair.png, 00000_skin.png
    """
    base = os.path.basename(path)
    stem, ext = os.path.splitext(base)
    low = stem.lower()

    # strict suffix match to avoid accidental matches
    if low.endswith("_hair"):
        return "hair", base
    if low.endswith("_skin"):
        return "skin", base
    return None, base


def move_one(in_path: str, out_hair: str, out_skin: str, overwrite: bool):
    kind, base = classify_mask(in_path)
    if kind is None:
        return ("skip", in_path, None, "not _hair/_skin")

    out_dir = out_hair if kind == "hair" else out_skin
    out_path = os.path.join(out_dir, base)

    if (not overwrite) and os.path.exists(out_path):
        return ("skip_exists", in_path, out_path, "already exists")

    os.makedirs(out_dir, exist_ok=True)

    # If cross-device move fails, shutil.move handles it (copy+remove)
    try:
        shutil.move(in_path, out_path)
    except Exception as e:
        return ("fail", in_path, out_path, str(e))

    return ("ok", in_path, out_path, "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="입력 루트 폴더(재귀 탐색)")
    parser.add_argument("--out_hair", required=True, help="hair 마스크 모을 폴더")
    parser.add_argument("--out_skin", required=True, help="skin 마스크 모을 폴더")
    parser.add_argument("--workers", type=int, default=8, help="병렬 프로세스 수 (기본 8)")
    parser.add_argument("--overwrite", action="store_true", help="이미 존재해도 덮어쓰기")
    parser.add_argument("--dry_run", action="store_true", help="실제 이동 없이 로그만 출력")
    args = parser.parse_args()

    os.makedirs(args.out_hair, exist_ok=True)
    os.makedirs(args.out_skin, exist_ok=True)

    all_files = find_files_recursive(args.input)

    # pre-filter tasks (_hair/_skin only) to reduce overhead
    tasks = []
    for p in all_files:
        kind, _ = classify_mask(p)
        if kind is not None:
            tasks.append(p)

    total = len(tasks)
    print(f"발견한 이미지 파일: {len(all_files)}개")
    print(f"이동 대상(_hair/_skin): {total}개")
    if total == 0:
        print("처리할 파일이 없습니다.")
        return

    done = 0
    ok_cnt = 0
    skip_cnt = 0
    fail_cnt = 0

    if args.dry_run:
        # no parallel needed, but keep behavior consistent
        for p in tasks:
            kind, base = classify_mask(p)
            out_dir = args.out_hair if kind == "hair" else args.out_skin
            out_path = os.path.join(out_dir, base)
            print(f"[DRY] {p} -> {out_path}")
        print("DRY RUN 완료")
        return

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(move_one, p, args.out_hair, args.out_skin, args.overwrite) for p in tasks]

        for fut in as_completed(futures):
            status, in_path, out_path, msg = fut.result()
            done += 1

            if status == "ok":
                ok_cnt += 1
            elif status.startswith("skip"):
                skip_cnt += 1
            else:
                fail_cnt += 1
                print(f"[FAIL] {in_path} -> {out_path} | {msg}")

            if done == 1 or done % 500 == 0 or done == total:
                print(f"진행: {done}/{total} | ok={ok_cnt} skip={skip_cnt} fail={fail_cnt}")

    print("완료!")
    print(f"최종: ok={ok_cnt}, skip={skip_cnt}, fail={fail_cnt}, total={total}")


if __name__ == "__main__":
    main()
