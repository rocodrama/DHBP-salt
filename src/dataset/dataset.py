import os
import argparse
import random
import shutil

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def list_images(folder):
    files = []
    for f in os.listdir(folder):
        if f.lower().endswith(IMG_EXTS):
            files.append(f)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask_hair", required=True)
    parser.add_argument("--mask_skin", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    images = list_images(args.image)

    valid_samples = []
    missing = 0

    # 정합 체크
    for img_name in images:
        stem = os.path.splitext(img_name)[0]
        hair_path = os.path.join(args.mask_hair, f"{stem}_hair.png")
        skin_path = os.path.join(args.mask_skin, f"{stem}_skin.png")

        if os.path.exists(hair_path) and os.path.exists(skin_path):
            valid_samples.append(stem)
        else:
            missing += 1

    print(f"총 이미지: {len(images)}")
    print(f"정합 샘플: {len(valid_samples)}")
    print(f"마스크 누락: {missing}")

    random.shuffle(valid_samples)

    split_idx = int(len(valid_samples) * 0.9)
    train_ids = valid_samples[:split_idx]
    val_ids = valid_samples[split_idx:]

    print(f"Train: {len(train_ids)}")
    print(f"Val: {len(val_ids)}")

    # 폴더 생성
    for split in ["train", "val"]:
        for sub in ["images", "mask_hair", "mask_skin"]:
            os.makedirs(os.path.join(args.out, split, sub), exist_ok=True)

    def copy_files(id_list, split):
        for idx, stem in enumerate(id_list):
            img_src = os.path.join(args.image, f"{stem}.png")
            hair_src = os.path.join(args.mask_hair, f"{stem}_hair.png")
            skin_src = os.path.join(args.mask_skin, f"{stem}_skin.png")

            img_dst = os.path.join(args.out, split, "images", f"{stem}.png")
            hair_dst = os.path.join(args.out, split, "mask_hair", f"{stem}_hair.png")
            skin_dst = os.path.join(args.out, split, "mask_skin", f"{stem}_skin.png")

            shutil.copy2(img_src, img_dst)
            shutil.copy2(hair_src, hair_dst)
            shutil.copy2(skin_src, skin_dst)

            if idx % 500 == 0 or idx == len(id_list) - 1:
                print(f"{split}: {idx+1}/{len(id_list)}")

    copy_files(train_ids, "train")
    copy_files(val_ids, "val")

    print("데이터 분할 완료")


if __name__ == "__main__":
    main()
