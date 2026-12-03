import os
import json
from pathlib import Path
from PIL import Image
from mu_ocr import MuOCRParser


def main():
    DATA = Path("/workspace/data")
    MODEL = Path("/workspace/model")
    OUT = Path("/workspace/run/predictions")
    OUT.mkdir(parents=True, exist_ok=True)

    BATCH = 8

    rows = json.loads((DATA/"OmniDocBench.json").read_text())
    assert len(rows) == 1651

    samples = []

    for row in rows:
        name = row["page_info"]["image_path"]
        image = DATA/"images"/name
        dest = OUT/(Path(name).stem + ".md")
        assert image.is_file(), image
        samples.append((image, dest))

    assert len({d.name for _, d in samples}) == 1651

    pending = [(i, d) for i, d in samples if not d.exists()]

    print("Total pages:", len(samples), flush=True)
    print("Already done:", len(samples)-len(pending), flush=True)
    print("Pending:", len(pending), flush=True)

    if not pending:
        raise SystemExit(0)

    parser = MuOCRParser(str(MODEL))

    def save(dest, text):
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(dest)


    def infer(items):
        images = []
        for path, _ in items:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))

        texts = parser.parse(images, filter_imgtags=True)
        assert len(texts) == len(items)
        return texts


    completed = len(samples)-len(pending)

    for start in range(0, len(pending), BATCH):
        batch = pending[start:start+BATCH]

        try:
            texts = infer(batch)
        except Exception as e:
            print("Batch retry:", repr(e), flush=True)
            texts = [None]*len(batch)

        for item, text in zip(batch, texts):
            image, dest = item

            if text is None or not text.strip():
                for retry in range(3):
                    try:
                        text = infer([item])[0]
                        if text.strip():
                            break
                    except Exception as e:
                        print("Retry failed:", image.name, repr(e),
                              flush=True)

            if text is None or not text.strip():
                text = ""
                print("[EMPTY/FAILED]", image.name, flush=True)

            save(dest, text)
            completed += 1

            print(
                f"[{completed}/1651] {image.name} chars={len(text)}",
                flush=True
            )

    files = list(OUT.glob("*.md"))
    assert len(files) == 1651

    print("Completed:", len(files))
    print("Empty:", sum(not p.read_text().strip() for p in files))
    print("FULL OMNIDOCBENCH INFERENCE FINISHED")


if __name__ == "__main__":
    main()
