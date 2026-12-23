"""Find figures in page coordinates and render what the reader sees."""
from collections import Counter
import hashlib
import re

import pymupdf as fitz

CAPTION = re.compile(r"^(?:fig(?:ure)?|chart|diagram|plate|photo|illustration|graph)\.?\s*\d+(?:[.-]\d+)*[a-z]?\s*[:.–—-]?", re.I)


def terms(text):
    skip = set("the for and are can you how why who was has not use used any fig see get want find what which when where does have about from with that this some show explain figure diagram image picture chart page give tell describe please into there their these they were would could should".split())
    return {w.rstrip("s") for w in re.findall(r"[^\W\d_]{3,}", text.lower())
            if w not in skip and len(w.rstrip("s")) >= 3}


def area(box):
    return box.width * box.height


def nearby(box, blocks):
    def distance(pair):
        b = pair[0]
        gap = max(0, b.y0-box.y1, box.y0-b.y1)
        return gap + (0 if b.x0 < box.x1 and box.x0 < b.x1 else 150)

    return " ".join(text for b, text in sorted(blocks, key=distance)[:2]
                    if distance((b, text)) < 130)[:450]


def regions(page, blocks, repeated, scanned):
    bounds = page.rect * page.derotation_matrix
    pictures = []
    for item in page.get_image_info(hashes=True):
        if item.get("digest") in repeated and not scanned:
            continue
        box = fitz.Rect(item["bbox"]) & bounds
        if min(box.width, box.height) >= 28 and area(box) < .85 * area(bounds):
            pictures.append(box)
    paths = [d["rect"] for d in page.get_cdrawings() if "rect" in d]
    used = []
    for b, caption in blocks:
        match = CAPTION.match(caption)
        if not match or len(caption) > 420:
            continue
        prefix = match.group()
        caption = prefix + caption[len(prefix):].replace(prefix, "")
        # Prefer a nearby embedded image, including figures captioned above.
        candidates = [r for r in pictures if b.x0 < r.x1 and b.x1 > r.x0
                      and min(abs(b.y0-r.y1), abs(r.y0-b.y1)) < 36]
        if candidates:
            clip = min(candidates, key=lambda r: min(abs(b.y0-r.y1), abs(r.y0-b.y1)))
        else:
            # Vector illustrations can consist of thousands of separate strokes.
            # Bound the illustration by its column and the preceding paragraph.
            mid = bounds.width / 2
            left, right = bounds.x0, bounds.x1
            if b.x0 >= mid:
                left = mid
            elif b.x1 <= mid:
                right = mid
            top = max([bounds.y0, b.y0-340] + [
                r.y1 for r, t in blocks if r.y1 <= b.y0 and r.x0 < right and r.x1 > left
                and (len(t) > 35 or CAPTION.match(t))])
            clip = fitz.Rect(left, top+1, right, b.y0-1)
            if clip.height < 30:
                continue
            if not scanned and not any(clip.intersects(fitz.Rect(r)+(-1,-1,1,1)) for r in paths):
                continue
        used.append(clip)
        yield clip, " ".join(caption.split()), True

    # Ignore full-page backgrounds and images already inside captioned figures.
    for box in pictures:
        if any(area(box & r) > .35 * min(area(box), area(r)) for r in used):
            continue
        used.append(box)
        yield box, nearby(box, blocks), False

    if not used and not scanned and 0 < len(paths) < 1500:
        for box in page.cluster_drawings():
            if min(box.width, box.height) < 45 or area(box) > .40*area(bounds):
                continue
            if any(area(r & box) > .6*area(r) and len(t) > 80 for r,t in blocks):
                continue
            yield box, nearby(box, blocks), False


def collect(page, raw_blocks, found, repeated=(), scanned=False):
    blocks = [(fitz.Rect(b[:4]), " ".join(b[4].split())) for b in raw_blocks if b[4].strip()]
    if len(found) >= 180:
        return
    for box, text, captioned in regions(page, blocks, repeated, scanned):
        if not text or len(found) >= 180:
            continue
        clip = ((box + (-2,-2,2,2)) * page.rotation_matrix) & page.rect
        if clip.is_empty:
            continue
        zoom = min(2.5, 1050 / max(clip.width, clip.height))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, annots=False)
        if pix.is_unicolor:
            continue
        png = pix.tobytes("png")
        if sum(len(entry[2]) for entry in found) + len(png) > 64 * 1024**2:
            return
        title = text if captioned else f"Image on page {page.number+1}"
        found.append((dict(page=page.number+1, title=title, description=text,
                           captioned=captioned, keywords=sorted(terms(text))),
                      hashlib.sha256(png).digest(), png))


def unique(found):
    counts = Counter(digest for _, digest, _ in found)
    seen = set()
    for item, digest, png in found:
        if digest in seen or (counts[digest] > 1 and not item["captioned"]):
            continue
        seen.add(digest)
        yield item, png


def choose(items, vectors, query, question, answer, sources, chunks):
    if not items:
        return None
    words = terms(question)
    # A term that appears nearly everywhere is weak evidence for a particular figure.
    if len(chunks) >= 4:
        counts = Counter(w for c in chunks for w in terms(c["text"]))
        words = {w for w in words if counts[w] < .75*len(chunks)}
    if not words:
        return None
    pages = {s["page"] for s in sources}
    best, winner = 0, None
    for item, similarity in zip(items, vectors @ query):
        keys = set(item["keywords"])
        common = keys & words
        if not common and similarity < .84:
            continue
        if not item["captioned"] and (item["page"] not in pages or not common):
            continue
        score = float(similarity) + .17*len(common)/max(1,len(words))
        if keys & terms(answer):
            score += .04
        if item["page"] in pages:
            score += .04
        if score > best and score >= (.74 if item["captioned"] else .81):
            best, winner = score, item
    return winner
