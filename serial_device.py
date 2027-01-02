from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PIL import Image
import sys
import glob


HEADER = bytes([0xAA, 0x55, 0xAA])  # default frame sync header
DEFAULT_FRAME_SIDE = 96
# Every ESP32-P4 sketch boots its USB debug/stream port at this rate
# (kDebugBaud = 921600 in TFLite.ino / TFLite_OCR.ino / TFLite_Sign.ino).
DEFAULT_BAUD = 921600

# Host → board ASCII mode-switch lines, understood by the firmware's USB
# Serial command dispatcher in all three sketches (ascii_dispatch).
#   mode gray   → stream AA 55 AA + GRAY8 frames (raw library gray)
#   mode rgb    → stream AA 55 AA + RGB24 frames
#   mode infer  → stop USB streaming, resume standalone inference + S3 UART
# The leading '\n' ends any partial line the board may have buffered, so the
# first command after the host opens the port is parsed even mid-garbage.
MODE_INFER_LINE = "\nmode infer\n"
MODE_GRAY_LINE = "\nmode gray\n"
MODE_RGB_LINE = "\nmode rgb\n"
MODE_RGB = "rgb"
MODE_GRAY = "gray"
MODE_INFER = "infer"
# Upper bound for a host→board ASCII write (pyserial write_timeout).  Keeps
# "mode gray"/"mode infer" safe when no board is attached or the USB CDC
# endpoint is not draining — the app must never hang on a serial write.
MODE_LINE_WRITE_TIMEOUT_S = 0.3


@dataclass(frozen=True)
class SerialPortInfo:
    device: str
    description: str


class SerialFrameReader:
    def __init__(self, port: str, baud: int = DEFAULT_BAUD, sync_header: bytes | str | None = None,
                 frame_side: int = DEFAULT_FRAME_SIDE, channels: int = 1) -> None:
        self._port = port
        self._baud = int(baud)
        self._header = parse_sync_header(sync_header)
        side = int(frame_side)
        if side < 8 or side > 512:
            raise ValueError("Invalid frame_side.")
        ch = int(channels)
        if ch not in (1, 3):
            raise ValueError("channels must be 1 (grayscale) or 3 (RGB).")
        self._frame_side = side
        self._channels = ch
        self._frame_size = int(side) * int(side) * ch
        self._ser = None
        self._buf = bytearray()

    def open(self) -> None:
        try:
            import serial
        except Exception as e:
            raise RuntimeError("pyserial is missing (serial module not available).") from e

        # Build the Serial object WITHOUT the port so the DTR/RTS state can be
        # set before the port is opened: pyserial applies its stored line
        # state inside open(), and asserting DTR/RTS there is what can reset
        # an ESP32 (auto-reset circuit / USB-Serial-JTAG) into the bootloader.
        # Deasserting both keeps opening the port side-effect free.
        ser = serial.Serial()
        ser.port = self._port
        ser.baudrate = int(self._baud)
        ser.timeout = 0.1
        ser.write_timeout = MODE_LINE_WRITE_TIMEOUT_S
        try:
            ser.dtr = False
            ser.rts = False
        except Exception:
            pass
        ser.open()
        self._ser = ser
        self._buf = bytearray()
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass

    def close(self) -> None:
        ser = self._ser
        if ser is not None:
            # Leave the board standalone: before the port goes away, switch
            # it back to "mode infer" (best-effort, bounded by write_timeout)
            # so it stops streaming frames into a dead port and resumes
            # on-board inference + S3 UART TX.
            try:
                self.send_mode(MODE_INFER)
            except Exception:
                pass
            try:
                ser.close()
            finally:
                self._ser = None

    def write_line(self, line: str, *, timeout_s: float = MODE_LINE_WRITE_TIMEOUT_S) -> bool:
        """Best-effort host→board ASCII line write.  Never raises.

        A newline is appended when missing and the write is bounded by
        ``timeout_s`` via pyserial's write_timeout.  Returns False when the
        port is closed or the write fails / times out (no board attached).
        """
        ser = self._ser
        if ser is None:
            return False
        text = str(line or "")
        if not text:
            return False
        if not text.endswith("\n"):
            text += "\n"
        try:
            try:
                ser.write_timeout = max(0.05, float(timeout_s))
            except Exception:
                pass
            ser.write(text.encode("utf-8"))
            try:
                ser.flush()
            except Exception:
                pass
            return True
        except Exception:
            return False

    def send_mode(self, mode: str, *, timeout_s: float = MODE_LINE_WRITE_TIMEOUT_S) -> bool:
        """Switch the ESP32-P4 USB stream mode: ``infer`` | ``gray`` | ``rgb``.

        ``infer`` stops raw frame streaming and resumes standalone on-board
        inference (+ S3 UART TX); ``gray`` / ``rgb`` stream ``AA 55 AA`` +
        GRAY8 / RGB24 frames (the framing this reader expects).
        """
        word = str(mode or "").strip().lower()
        if word in {"infer", "inference"}:
            line = MODE_INFER_LINE
        elif word in {"gray", "grey"}:
            line = MODE_GRAY_LINE
        elif word == "rgb":
            line = MODE_RGB_LINE
        elif word in {"infergray", "infer_gray"}:
            line = "\nmode infergray\n"
        elif word:
            line = f"\nmode {word}\n"
        else:
            return False
        return self.write_line(line, timeout_s=timeout_s)

    def read_frame(self, timeout_s: Optional[float] = None) -> bytes:
        if self._ser is None:
            raise RuntimeError("Serial not opened")
        # Auto-scale: one frame takes frame_size * ~12 bits/byte at baud.
        # 96×96×3 @ 921600 ≈ 0.3s, 160×160×3 @ 115200 ≈ 6.7s — the old
        # fixed 2-3s timeout was too short for large frames at low baud.
        min_timeout = max(3.0, float(self._frame_size) * 12.0 / max(1, self._baud))
        if timeout_s is None:
            timeout_s = min_timeout
        else:
            # Floor caller-supplied timeouts: a fixed 2s timeout cannot
            # transfer a 160×160 frame at 115200, so it would time out
            # every frame and recording would stall.
            timeout_s = max(float(timeout_s), min_timeout)
        start = time.time()
        header = self._header
        header_len = len(header)
        while time.time() - start < timeout_s:
            # Scale the read size with frame size so large frames (160×160×3
            # = 76800 bytes) are consumed in few reads instead of many
            # 4096-byte chunks; reads return as soon as bytes are available.
            read_size = min(max(4096, self._frame_size), 65536)
            chunk = self._ser.read(read_size)
            if chunk:
                self._buf.extend(chunk)
                # Keep at least 4× frame_size so we never discard a pending frame.
                # For 384×384×3 RGB that is ~1.7 MB — fine on a desktop.
                keep = int(self._frame_size) * 4
                if keep < 65536:
                    keep = 65536
                if len(self._buf) > keep * 2:
                    self._buf = self._buf[-keep:]
            else:
                time.sleep(0.004)
            while True:
                idx = self._buf.find(header)
                if idx < 0:
                    if len(self._buf) > header_len:
                        keep = max(0, header_len - 1)
                        self._buf = self._buf[-keep:] if keep else bytearray()
                    break
                after = idx + header_len
                need = after + self._frame_size
                if len(self._buf) < need:
                    if idx > 0:
                        del self._buf[:idx]
                    break
                if len(self._buf) >= need + header_len:
                    if self._buf[need : need + header_len] != header:
                        del self._buf[: idx + 1]
                        continue
                frame = bytes(self._buf[after:need])
                del self._buf[:need]
                return frame
        raise TimeoutError(f"Timeout waiting for frame header (need {self._frame_size} bytes, buf has {len(self._buf)}, waited {timeout_s:.1f}s)")


def list_serial_ports() -> List[SerialPortInfo]:
    try:
        from serial.tools import list_ports
    except Exception:
        return _fallback_list_serial_ports()
    out: List[SerialPortInfo] = []
    for p in list_ports.comports():
        desc = getattr(p, "description", "") or ""
        out.append(SerialPortInfo(device=str(p.device), description=str(desc)))
    return out


def _fallback_list_serial_ports() -> List[SerialPortInfo]:
    patterns: List[str] = []
    if sys.platform == "darwin":
        patterns = ["/dev/cu.*", "/dev/tty.*"]
    elif sys.platform.startswith("linux"):
        patterns = ["/dev/ttyUSB*", "/dev/ttyACM*", "/dev/ttyAMA*", "/dev/ttyS*"]
    else:
        patterns = []
    devices: List[str] = []
    for pat in patterns:
        devices.extend(glob.glob(pat))
    seen = set()
    out: List[SerialPortInfo] = []
    for dev in sorted(devices):
        if dev in seen:
            continue
        seen.add(dev)
        out.append(SerialPortInfo(device=str(dev), description=""))
    return out


def read_frame_png_from_serial(
    port: str,
    baud: int = DEFAULT_BAUD,
    sync_header: bytes | str | None = None,
    timeout_s: Optional[float] = None,
    frame_side: int = DEFAULT_FRAME_SIDE,
    channels: int = 1,
) -> bytes:
    reader = SerialFrameReader(port=port, baud=baud, sync_header=sync_header, frame_side=frame_side, channels=channels)
    reader.open()
    try:
        frame = reader.read_frame(timeout_s=timeout_s)
    finally:
        reader.close()
    side = int(frame_side)
    ch = int(channels)
    if ch == 3:
        arr = np.frombuffer(frame, dtype=np.uint8).reshape((side, side, 3))
        img = Image.fromarray(arr, mode="RGB")
    else:
        arr = np.frombuffer(frame, dtype=np.uint8).reshape((side, side))
        img = Image.fromarray(arr, mode="L")
    return _to_png_bytes(img)


def parse_sync_header(sync_header: bytes | str | None) -> bytes:
    if isinstance(sync_header, bytes):
        if not sync_header:
            raise ValueError("Sync header cannot be empty.")
        return sync_header
    raw = str(sync_header or "").strip()
    if not raw:
        return HEADER
    cleaned = raw.replace(",", " ").replace("0x", "").replace("0X", "").strip()
    if not cleaned:
        return HEADER
    # Accept both the spaced form ("AA 55 AA") and the compact form
    # ("0xAA55" / "AA55AA").  The compact form is split into 2-digit bytes.
    if any(ch.isspace() for ch in cleaned):
        parts = [part.strip() for part in cleaned.split() if part.strip()]
    else:
        if len(cleaned) % 2 != 0:
            raise ValueError("Sync header must use an even number of hex digits.")
        parts = [cleaned[i:i + 2] for i in range(0, len(cleaned), 2)]
    if not parts:
        return HEADER
    values = []
    for part in parts:
        if len(part) > 2:
            raise ValueError("Sync header bytes must be 1-2 hex digits.")
        try:
            value = int(part, 16)
        except Exception as e:
            raise ValueError("Sync header must use hex bytes like AA 55 AA or 0xAA55.") from e
        if value < 0 or value > 255:
            raise ValueError("Sync header byte out of range.")
        values.append(value)
    if not values:
        raise ValueError("Sync header cannot be empty.")
    return bytes(values)


def _read_exact(ser, n: int, timeout_s: float) -> Optional[bytes]:
    start = time.time()
    data = bytearray()
    while len(data) < n and (time.time() - start) < timeout_s:
        chunk = ser.read(n - len(data))
        if chunk:
            data.extend(chunk)
    if len(data) != n:
        return None
    return bytes(data)


def _to_png_bytes(img: Image.Image) -> bytes:
    import io

    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()
