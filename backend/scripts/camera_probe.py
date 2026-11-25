"""Camera probe utility for NIMO.

Diagnoses video source readiness (USB webcam index or IP stream URL),
measures capture frame rate, read latency, resolution, and saves a test snapshot.

Usage:
    python backend/scripts/camera_probe.py --source 0
    python backend/scripts/camera_probe.py --source http://192.168.1.50:8080/video
"""

import argparse
import sys
import time
from pathlib import Path

import cv2


def probe_camera(source: str | int, num_frames: int = 30, output_dir: Path | None = None) -> bool:
    print(f"[*] Opening camera source: {source} ...")

    # Convert integer indices
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    start_open = time.perf_counter()
    # On Windows, try DirectShow for USB cameras first if integer
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    open_duration = time.perf_counter() - start_open

    if not cap.isOpened():
        print(f"[!] ERROR: Unable to open camera source: {source}")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    configured_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[+] Camera opened in {open_duration:.2f}s")
    print(f"[+] Default resolution: {width} x {height}")
    print(f"[+] Reported hardware FPS: {configured_fps}")

    print(f"[*] Measuring live capture performance over {num_frames} frames...")
    latencies = []
    frames_read = 0
    sample_frame = None

    t_start = time.perf_counter()
    for _ in range(num_frames):
        t_frame_start = time.perf_counter()
        ret, frame = cap.read()
        t_frame_end = time.perf_counter()

        if ret and frame is not None:
            frames_read += 1
            latencies.append((t_frame_end - t_frame_start) * 1000)  # ms
            sample_frame = frame
        else:
            print("[!] Warning: Dropped or empty frame received.")

    t_total = time.perf_counter() - t_start
    cap.release()

    if frames_read == 0:
        print("[!] ERROR: No frames could be read from this stream.")
        return False

    measured_fps = frames_read / t_total
    avg_latency = sum(latencies) / len(latencies)
    p90_latency = sorted(latencies)[int(0.9 * len(latencies))]

    print("\n" + "=" * 50)
    print(" CAMERA PROBE SUMMARY")
    print("=" * 50)
    print(f"Frames Captured    : {frames_read}/{num_frames}")
    print(f"Effective Live FPS : {measured_fps:.1f} fps")
    print(f"Mean Read Latency  : {avg_latency:.2f} ms")
    print(f"P90 Read Latency   : {p90_latency:.2f} ms")
    print(f"Resolution         : {width}x{height}")

    # Pass criterion according to Section 8 Phase 0: >= 15 fps at >= 1280x720
    meets_fps = measured_fps >= 15.0
    meets_res = (width >= 1280 and height >= 720) or (width >= 720 and height >= 1280)

    print("-" * 50)
    if meets_fps and meets_res:
        print("[+] STATUS: PASS (Meets project requirement: >=15 fps, >=720p)")
    else:
        print("[!] STATUS: WARNING")
        if not meets_fps:
            print(f"    - Measured FPS ({measured_fps:.1f}) is below 15.0 fps target.")
        if not meets_res:
            print(f"    - Resolution ({width}x{height}) is below 1280x720 target.")

    # Save snapshot
    if output_dir is None:
        output_dir = Path("data/debug")
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = output_dir / "camera_probe_snapshot.jpg"
    cv2.imwrite(str(snapshot_path), sample_frame)
    print(f"[+] Snapshot saved to: {snapshot_path}")
    print("=" * 50)

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probe video/webcam source readiness.")
    parser.add_argument(
        "--source",
        default="0",
        help="Camera device index (e.g. 0) or RTSP/HTTP stream URL",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=30,
        help="Number of test frames to measure (default: 30)",
    )
    args = parser.parse_args()

    success = probe_camera(args.source, num_frames=args.frames)
    sys.exit(0 if success else 1)
