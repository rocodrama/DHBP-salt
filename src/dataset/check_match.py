import os
import argparse
import json

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def find_images_recursive(root_dir):
    files = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.lower().endswith(IMG_EXTS):
                stem = os.path.splitext(fn)[0]
                files[stem] = os.path.join(dirpath, fn)
    return files


def find_hair_masks_recursive(root_dir):
    files = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.lower().endswith(IMG_EXTS) and fn.lower().endswith("_hair.png"):
                stem = os.path.splitext(fn)[0]  # e.g., 00000_hair
                img_stem = stem.replace("_hair", "")
                files[img_stem] = os.path.join(dirpath, fn)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_images", required=True, help="원본 이미지 루트 폴더")
    parser.add_argument("--mask_hair", required=True, help="hair 마스크 루트 폴더")
    parser.add_argument("--out_json", default="mismatch.json", help="출력 json 파일")
    args = parser.parse_args()

    print("이미지 파일 스캔 중...")
    image_dict = find_images_recursive(args.input_images)
    print(f"이미지 개수: {len(image_dict)}")

    print("hair 마스크 스캔 중...")
    hair_dict = find_hair_masks_recursive(args.mask_hair)
    print(f"hair 마스크 개수: {len(hair_dict)}")

    image_keys = set(image_dict.keys())
    hair_keys = set(hair_dict.keys())

    missing_hair = sorted(list(image_keys - hair_keys))
    missing_image = sorted(list(hair_keys - image_keys))

    result = {
        "summary": {
            "total_images": len(image_keys),
            "total_hair_masks": len(hair_keys),
            "missing_hair_mask_count": len(missing_hair),
            "missing_image_count": len(missing_image),
        },
        "missing_hair_mask_for_images": missing_hair,
        "missing_image_for_hair_masks": missing_image,
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print("==== 검사 완료 ====")
    print(f"hair 없는 이미지 수: {len(missing_hair)}")
    print(f"이미지 없는 hair 마스크 수: {len(missing_image)}")
    print(f"결과 저장: {args.out_json}")


if __name__ == "__main__":
    main()
