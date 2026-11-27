import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WIDTH = 640
HEIGHT = 480
FPS = 15
MIN_COVERAGE = 0.1


def load_font(size):
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def make_detector():
    return cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8)


def keypoints_and_descriptors(detector, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return keypoints, descriptors


def good_matches(reference_descriptors, frame_descriptors):
    if reference_descriptors is None or frame_descriptors is None:
        return []
    if len(reference_descriptors) < 2 or len(frame_descriptors) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(reference_descriptors, frame_descriptors, k=2)
    selected = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < 0.75 * second.distance:
            selected.append(best)
    return selected


def quad_is_usable(quad, width, height):
    points = quad.reshape(-1, 2).astype(np.float32)
    if points.shape != (4, 2):
        return False
    contour = points.reshape(-1, 1, 2).astype(np.int32)
    if not cv2.isContourConvex(contour):
        return False
    area = abs(cv2.contourArea(points))
    if area < 0.015 * width * height or area > 0.98 * width * height:
        return False
    inside = np.any(
        (points[:, 0] >= 0)
        & (points[:, 0] < width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < height)
    )
    return bool(inside)


def inlier_coverage(points, width, height):
    hull = cv2.convexHull(points.reshape(-1, 1, 2).astype(np.float32))
    return abs(cv2.contourArea(hull)) / float(width * height)


def locate_object(detector, reference_keypoints, reference_descriptors, reference_shape, frame):
    frame_keypoints, frame_descriptors = keypoints_and_descriptors(detector, frame)
    matches = good_matches(reference_descriptors, frame_descriptors)
    if len(matches) < 12:
        return None, len(matches), 0
    source = np.float32([reference_keypoints[match.queryIdx].pt for match in matches]).reshape(-1, 1, 2)
    destination = np.float32([frame_keypoints[match.trainIdx].pt for match in matches]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(source, destination, cv2.RANSAC, 4.0)
    if homography is None or mask is None:
        return None, len(matches), 0
    inliers = int(mask.ravel().sum())
    if inliers < 12:
        return None, len(matches), inliers
    height, width = reference_shape[:2]
    if inlier_coverage(source[mask.ravel() > 0], width, height) < MIN_COVERAGE:
        return None, len(matches), inliers
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, homography)
    frame_height, frame_width = frame.shape[:2]
    if not quad_is_usable(projected, frame_width, frame_height):
        return None, len(matches), inliers
    return projected, len(matches), inliers


def draw_detection(frame, quad, label):
    output = frame.copy()
    points = quad.reshape(-1, 2).astype(np.int32)
    cv2.polylines(output, [points], True, (40, 220, 40), 3, cv2.LINE_AA)
    image = Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = load_font(26)
    left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
    text_width = right - left
    text_height = bottom - top
    anchor_x = int(np.clip(points[:, 0].min(), 0, max(0, frame.shape[1] - text_width - 8)))
    anchor_y = int(points[:, 1].min()) - text_height - 12
    if anchor_y < 0:
        anchor_y = int(points[:, 1].min() + 8)
    anchor_y = int(np.clip(anchor_y, 0, max(0, frame.shape[0] - text_height - 4)))
    box = [anchor_x - 4, anchor_y - 2, anchor_x + text_width + 6, anchor_y + text_height + 6]
    draw.rectangle(box, fill=(0, 0, 0))
    draw.text((anchor_x, anchor_y), label, fill=(80, 255, 80), font=font)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def save_image(path, image):
    extension = path.suffix.lower() if path.suffix else ".png"
    if extension not in {".png", ".jpg", ".jpeg"}:
        extension = ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise SystemExit(f"Не удалось сохранить изображение: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def open_writer(path, fps, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if writer.isOpened():
        return writer, path
    fallback = path.with_suffix(".avi")
    writer = cv2.VideoWriter(str(fallback), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise SystemExit(f"Не удалось создать видео: {path}")
    return writer, fallback


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Не удалось открыть изображение: {path}")
    return image


def track_video(video_path, output_path, label, snapshots_dir=None, reference_path=None):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Не удалось открыть видео: {video_path}")
    pending = []
    if reference_path is None:
        ok, reference = capture.read()
        if not ok:
            raise SystemExit(f"В видео нет кадров: {video_path}")
        frame_size = (reference.shape[1], reference.shape[0])
    else:
        reference = read_image(reference_path)
        ok, first_scene = capture.read()
        if not ok:
            raise SystemExit(f"В видео нет кадров: {video_path}")
        frame_size = (first_scene.shape[1], first_scene.shape[0])
        pending.append(first_scene)
    detector = make_detector()
    reference_keypoints, reference_descriptors = keypoints_and_descriptors(detector, reference)
    if reference_descriptors is None:
        raise SystemExit("На первом кадре не найдены ключевые точки. Нужен более текстурный объект.")
    fps = capture.get(cv2.CAP_PROP_FPS) or FPS
    writer, written_path = open_writer(output_path, fps, frame_size)
    if reference_path is None:
        height, width = reference.shape[:2]
        full = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
        first = draw_detection(reference, full, label)
        writer.write(first)
        frames = [(0, first, full)]
        index = 1
        found = 1
    else:
        frames = []
        index = 0
        found = 0

    def handle(frame):
        nonlocal index, found
        if (frame.shape[1], frame.shape[0]) != frame_size:
            frame = cv2.resize(frame, frame_size, interpolation=cv2.INTER_LINEAR)
        quad, _, _ = locate_object(
            detector,
            reference_keypoints,
            reference_descriptors,
            reference.shape,
            frame,
        )
        if quad is None:
            drawn = frame
        else:
            drawn = draw_detection(frame, quad, label)
            found += 1
        writer.write(drawn)
        frames.append((index, drawn, quad))
        index += 1

    for frame in pending:
        handle(frame)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        handle(frame)
    capture.release()
    writer.release()
    if snapshots_dir is not None and frames:
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        picks = [0, max(1, (index - 1) // 3), max(1, 2 * (index - 1) // 3)]
        for pick in picks:
            _, image, _ = frames[min(pick, len(frames) - 1)]
            save_image(snapshots_dir / f"frame_{pick:03d}.png", image)
    return written_path, index, found, reference


def make_texture():
    image = np.zeros((360, 480, 3), np.uint8)
    generator = np.random.default_rng(5)
    for top in range(0, 360, 24):
        for left in range(0, 480, 24):
            image[top : top + 22, left : left + 22] = generator.integers(20, 240, size=3)
    cv2.circle(image, (110, 100), 62, (255, 255, 255), -1)
    cv2.circle(image, (110, 100), 28, (30, 30, 210), -1)
    cv2.rectangle(image, (230, 40), (450, 180), (0, 200, 255), 8)
    cv2.putText(image, "LAB 2", (30, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5, cv2.LINE_AA)
    cv2.line(image, (0, 210), (480, 250), (10, 10, 10), 4)
    return image


def make_background():
    y, x = np.meshgrid(
        np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32),
        np.linspace(0.0, 1.0, WIDTH, dtype=np.float32),
        indexing="ij",
    )
    blue = 50 + 40 * y + 15 * x
    green = 90 + 50 * (1.0 - y)
    red = 140 + 30 * x
    image = np.dstack([blue, green, red]).astype(np.uint8)
    cv2.rectangle(image, (20, 360), (220, 450), (70, 80, 90), -1)
    cv2.circle(image, (540, 80), 36, (220, 220, 230), -1)
    return image


def paste_object(background, texture, quad):
    source = np.float32([[0, 0], [texture.shape[1], 0], [texture.shape[1], texture.shape[0]], [0, texture.shape[0]]])
    homography = cv2.getPerspectiveTransform(source, quad.astype(np.float32))
    warped = cv2.warpPerspective(texture, homography, (background.shape[1], background.shape[0]))
    mask = cv2.warpPerspective(
        np.full(texture.shape[:2], 255, np.uint8),
        homography,
        (background.shape[1], background.shape[0]),
    )
    output = background.copy()
    output[mask > 0] = warped[mask > 0]
    return output


def rotated_quad(center_x, center_y, box_width, box_height, angle_deg):
    rectangle = np.array(
        [
            [-box_width / 2, -box_height / 2],
            [box_width / 2, -box_height / 2],
            [box_width / 2, box_height / 2],
            [-box_width / 2, box_height / 2],
        ],
        np.float32,
    )
    angle = np.deg2rad(angle_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        np.float32,
    )
    return rectangle @ rotation.T + np.array([center_x, center_y], np.float32)


def perspective_quad(center_x, center_y, box_width, box_height, tilt):
    top_width = box_width * (1.0 - 0.55 * tilt)
    return np.float32(
        [
            [center_x - top_width / 2, center_y - box_height / 2],
            [center_x + top_width / 2, center_y - box_height / 2],
            [center_x + box_width / 2, center_y + box_height / 2],
            [center_x - box_width / 2, center_y + box_height / 2],
        ]
    )


def scenario_quads():
    slide = []
    turn = []
    perspective = []
    for step in range(36):
        phase = step / 35.0
        slide.append(
            rotated_quad(
                140 + 360 * phase,
                250 + 20 * np.sin(phase * np.pi),
                220 - 40 * phase,
                165 - 30 * phase,
                0,
            )
        )
        turn.append(rotated_quad(320, 250, 230, 170, -35 + 70 * phase))
        perspective.append(perspective_quad(320, 240, 280, 200, phase))
    absent = [None] * 6
    return {
        "translation": slide + absent,
        "rotation": turn + absent,
        "perspective": perspective + absent,
    }


def write_scenario(path, texture, background, quads):
    writer, written = open_writer(path, FPS, (WIDTH, HEIGHT))
    close_up = cv2.resize(texture, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    writer.write(close_up)
    for quad in quads:
        if quad is None:
            writer.write(background)
        else:
            writer.write(paste_object(background, texture, quad))
    writer.release()
    return written


def corner_error(predicted, truth):
    return float(np.mean(np.linalg.norm(predicted.reshape(4, 2) - truth.reshape(4, 2), axis=1)))


def evaluate(video_path, quads):
    capture = cv2.VideoCapture(str(video_path))
    ok, reference = capture.read()
    if not ok:
        raise SystemExit(f"Не удалось прочитать {video_path}")
    detector = make_detector()
    reference_keypoints, reference_descriptors = keypoints_and_descriptors(detector, reference)
    errors = []
    misses = 0
    false_boxes = 0
    for truth in quads:
        ok, frame = capture.read()
        if not ok:
            break
        quad, _, _ = locate_object(
            detector,
            reference_keypoints,
            reference_descriptors,
            reference.shape,
            frame,
        )
        if truth is None:
            if quad is not None:
                false_boxes += 1
            continue
        if quad is None:
            misses += 1
            continue
        errors.append(corner_error(quad, truth))
    capture.release()
    mean_error = float(np.mean(errors)) if errors else float("inf")
    return mean_error, misses, false_boxes, len(errors)


def run_demo(label):
    videos = ROOT / "videos"
    results = ROOT / "results"
    videos.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    texture = make_texture()
    background = make_background()
    print(f"{'Ролик':<16}{'Ошибка, px':>14}{'Пропуски':>12}{'Ложные':>10}")
    for name, quads in scenario_quads().items():
        source = write_scenario(videos / f"{name}.mp4", texture, background, quads)
        output, total, found, _ = track_video(
            source,
            results / f"{name}_tracked.mp4",
            label,
            results / name,
        )
        mean_error, misses, false_boxes, hits = evaluate(source, quads)
        print(
            f"{name:<16}{mean_error:>14.2f}{misses:>12}{false_boxes:>10}"
        )
        print(f"  вход: {source}")
        print(f"  выход: {output}, кадров {total}, с рамкой {found}, верных попаданий {hits}")
    print(f"Кадры сохранены в {results}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Трекинг плоского объекта по ключевым точкам. Первый кадр — крупный снимок объекта."
    )
    parser.add_argument("--video", help="Видео с объектом. Если --reference не задан, объект — это первый кадр")
    parser.add_argument("--reference", help="Отдельный крупный снимок объекта вместо первого кадра видео")
    parser.add_argument("--output", default="tracked.mp4", help="Куда сохранить ролик с рамкой")
    parser.add_argument("--label", default="Объект", help="Подпись внутри рамки")
    parser.add_argument("--snapshots", help="Каталог для нескольких кадров результата")
    parser.add_argument("--demo", action="store_true", help="Собрать три тестовых ролика и прогнать трекер")
    return parser


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args()
    if args.demo:
        run_demo(args.label)
        return
    if not args.video:
        parser.error("Нужен --video или --demo")
    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"Файл не найден: {video}")
    snapshots = Path(args.snapshots) if args.snapshots else None
    reference = Path(args.reference) if args.reference else None
    if reference is not None and not reference.is_file():
        raise SystemExit(f"Файл не найден: {reference}")
    output, total, found, _ = track_video(video, Path(args.output), args.label, snapshots, reference)
    print(f"Кадров: {total}, с рамкой: {found}")
    print(f"Результат: {output}")


if __name__ == "__main__":
    main()
