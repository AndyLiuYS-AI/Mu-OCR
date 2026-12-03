"""Parse document page images with Mu-OCR."""
import argparse
from pathlib import Path
from PIL import Image
from mu_ocr import MuOCRParser, save_renderable_markdown_with_visual_regions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--model", default="AndyLiuys/Mu-OCR")
    p.add_argument("--output", type=Path, default=Path("output"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--keep-visual-regions", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    if len({x.stem for x in args.images}) != len(args.images):
        p.error("Image stems must be unique to avoid overwriting outputs")
    args.output.mkdir(parents=True, exist_ok=True)
    parser = MuOCRParser(args.model)
    for start in range(0, len(args.images), args.batch_size):
        paths = args.images[start:start + args.batch_size]
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        texts = parser.parse(images, filter_imgtags=not args.keep_visual_regions)
        if len(texts) != len(paths):
            raise RuntimeError("Unexpected output count")
        for path, image, text in zip(paths, images, texts):
            if args.keep_visual_regions:
                dest = args.output / path.stem
                save_renderable_markdown_with_visual_regions(text, image, str(dest))
            else:
                dest = args.output / (path.stem + ".md")
                dest.write_text(text, encoding="utf-8")
            print(dest)


if __name__ == "__main__":
    main()
