import base64
import hashlib
import json
import os
import shutil
import tempfile
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def decrypt_envelope() -> dict:
    priv_b64 = os.environ["MILKY_X25519_PRIV_KEY"].strip()
    priv_bytes = base64.b64decode(priv_b64)
    server_priv = x25519.X25519PrivateKey.from_private_bytes(priv_bytes)
    server_pub_bytes = server_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    eph_pub_bytes = base64.b64decode(os.environ["INPUT_EPH_PUB"].strip())
    wrap_iv = base64.b64decode(os.environ["INPUT_WRAP_IV"].strip())
    wrapped_key = base64.b64decode(os.environ["INPUT_WRAPPED_KEY"].strip())
    payload_iv = base64.b64decode(os.environ["INPUT_PAYLOAD_IV"].strip())

    # 1. X25519 ECDH + SHA-256 -> KEK (Key Encryption Key)
    eph_pub = x25519.X25519PublicKey.from_public_bytes(eph_pub_bytes)
    shared_secret = server_priv.exchange(eph_pub)
    wrap_key = hashlib.sha256(shared_secret + eph_pub_bytes + server_pub_bytes).digest()

    # 2. Mở khóa AES-256-GCM phiên (session_key)
    session_key = AESGCM(wrap_key).decrypt(wrap_iv, wrapped_key, None)

    # 3. Lấy ciphertext trực tiếp hoặc tải từ Drive/Firebase nếu có file_id (>50KB)
    file_id = os.environ.get("INPUT_FILE_ID", "").strip()
    if file_id:
        # TODO (Bước 6): Tải blob mã hóa từ Drive/Firebase bằng file_id
        raise NotImplementedError("Remote blob fetch will be wired in Step 6")

    payload_ct = base64.b64decode(os.environ["INPUT_PAYLOAD_CT"].strip())

    # 4. Giải mã nội dung yêu cầu trong RAM (không ghi ra đĩa, không print)
    plaintext_bytes = AESGCM(session_key).decrypt(payload_iv, payload_ct, None)
    return json.loads(plaintext_bytes.decode("utf-8"))


def run_task(task: dict, work_dir: str) -> None:
    task_type = task.get("type", "ping")
    if task_type == "ping":
        print("[MilkyWorker] E2E decrypt OK (ping task).")
    elif task_type == "export_pdf":
        # TODO (Bước 6): Sinh PDF vào work_dir -> mã hóa & đẩy về Drive/Telegram
        print("[MilkyWorker] PDF task processed.")
    else:
        print(f"[MilkyWorker] Unknown task type: {task_type}")


def main() -> None:
    work_dir = tempfile.mkdtemp(prefix="milky_")
    try:
        task = decrypt_envelope()
        run_task(task, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
