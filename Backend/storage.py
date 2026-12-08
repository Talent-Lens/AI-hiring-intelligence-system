import hashlib
import hmac
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from Backend.auth import get_auth_secret
from Backend.upload_security import sanitize_filename

LOCAL_OBJECTS_DIR = Path(os.getenv("LOCAL_OBJECT_STORE_DIR", os.path.join("uploads", "_objects"))).resolve()


def _normalize_key(storage_key: str) -> str:
    clean = str(storage_key or "").strip().lstrip("/")
    if not clean or ".." in clean.split("/") or "\\" in clean or "\x00" in clean:
        raise ValueError(f"Invalid storage key '{storage_key}'.")
    return clean


class StorageService:
    """
    Private object storage abstraction over S3-compatible services
    (Cloudflare R2, Supabase Storage, AWS S3, MinIO), with a signed local
    object-store fallback when S3 credentials are not configured in dev/test.
    """

    def __init__(self, local_root: Optional[Path] = None):
        self.endpoint_url = (os.getenv("S3_ENDPOINT_URL") or "").strip() or None
        self.public_endpoint_url = (os.getenv("S3_PUBLIC_ENDPOINT_URL") or "").strip() or self.endpoint_url
        self.region = (os.getenv("S3_REGION") or "us-east-1").strip()
        self.bucket = (os.getenv("S3_BUCKET") or "").strip()
        self.access_key = (os.getenv("S3_ACCESS_KEY") or "").strip()
        self.secret_key = (os.getenv("S3_SECRET_KEY") or "").strip()
        use_ssl_raw = (os.getenv("S3_USE_SSL") or "").strip().lower()
        self.use_ssl = (
            use_ssl_raw in ("true", "1", "yes")
            if use_ssl_raw
            else (False if (self.endpoint_url and self.endpoint_url.startswith("http://")) else True)
        )
        self.local_root = (local_root or LOCAL_OBJECTS_DIR).resolve()
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._s3_client = None
        self._public_s3_client = None

    @property
    def is_s3_enabled(self) -> bool:
        return bool(self.bucket and self.access_key and self.secret_key)

    def validate_config(self) -> None:
        require_s3 = (os.getenv("REQUIRE_OBJECT_STORAGE") or "false").strip().lower() in ("true", "1", "yes")
        if require_s3 and not self.is_s3_enabled:
            raise RuntimeError(
                "REQUIRE_OBJECT_STORAGE=true, but S3_BUCKET / S3_ACCESS_KEY / S3_SECRET_KEY are missing."
            )

    def _client(self):
        if self._s3_client is None:
            self._s3_client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                region_name=self.region,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                use_ssl=self.use_ssl,
                config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
            )
        return self._s3_client

    def _presign_client(self):
        if self.public_endpoint_url == self.endpoint_url:
            return self._client()
        if self._public_s3_client is None:
            pub_ssl = not (self.public_endpoint_url or "").startswith("http://")
            self._public_s3_client = boto3.client(
                "s3",
                endpoint_url=self.public_endpoint_url,
                region_name=self.region,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                use_ssl=pub_ssl,
                config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
            )
        return self._public_s3_client

    def ensure_bucket_exists(self) -> None:
        if not self.is_s3_enabled:
            self.local_root.mkdir(parents=True, exist_ok=True)
            return
        client = self._client()
        try:
            client.head_bucket(Bucket=self.bucket)
        except ClientError:
            try:
                client.create_bucket(Bucket=self.bucket)
            except Exception:
                pass

    def build_key(self, purpose: str, owner_scope: str, filename: str) -> str:
        safe_name = sanitize_filename(filename)
        safe_scope = "".join(c if c.isalnum() or c in "-_" else "_" for c in (owner_scope or "anon"))[:64]
        prefix = "resumes" if purpose == "resume" else "recordings"
        return f"{prefix}/{safe_scope}/{uuid.uuid4().hex}_{safe_name}"

    @staticmethod
    def sign_local_put(storage_key: str, exp: int) -> str:
        msg = f"put:{storage_key}:{exp}".encode("utf-8")
        return hmac.new(get_auth_secret().encode("utf-8"), msg, hashlib.sha256).hexdigest()

    @staticmethod
    def verify_local_put(storage_key: str, exp: int, sig: str) -> bool:
        if int(time.time()) > int(exp):
            return False
        expected = StorageService.sign_local_put(storage_key, exp)
        return hmac.compare_digest(expected, str(sig or ""))

    def create_presigned_upload(
        self,
        storage_key: str,
        content_type: str,
        expires_in: int = 900,
        base_url: str = "",
    ) -> Dict[str, Any]:
        key = _normalize_key(storage_key)
        if self.is_s3_enabled:
            self.ensure_bucket_exists()
            url = self._presign_client().generate_presigned_url(
                ClientMethod="put_object",
                Params={
                    "Bucket": self.bucket,
                    "Key": key,
                    "ContentType": content_type,
                },
                ExpiresIn=int(expires_in),
            )
            return {
                "mode": "s3",
                "upload_url": url,
                "storage_key": key,
                "content_type": content_type,
                "expires_in": int(expires_in),
            }

        exp = int(time.time()) + int(expires_in)
        sig = self.sign_local_put(key, exp)
        root = base_url.rstrip("/")
        from urllib.parse import quote

        upload_url = f"{root}/uploads/local-put?key={quote(key)}&exp={exp}&sig={sig}"
        return {
            "mode": "local",
            "upload_url": upload_url,
            "storage_key": key,
            "content_type": content_type,
            "expires_in": int(expires_in),
        }

    def create_presigned_download(self, storage_key: str, expires_in: int = 300) -> str:
        key = _normalize_key(storage_key)
        if self.is_s3_enabled:
            return self._presign_client().generate_presigned_url(
                ClientMethod="get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=int(expires_in),
            )
        target = self._local_path(key)
        return str(target)

    def _local_path(self, key: str) -> Path:
        target = (self.local_root / key).resolve()
        if not str(target).startswith(str(self.local_root)):
            raise ValueError("Path escapes local object store root.")
        return target

    def upload_bytes(self, storage_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        key = _normalize_key(storage_key)
        if self.is_s3_enabled:
            self.ensure_bucket_exists()
            extra: Dict[str, Any] = {"ContentType": content_type}
            sse = (os.getenv("S3_SSE_MODE") or "").strip()
            if sse:
                extra["ServerSideEncryption"] = sse
            self._client().put_object(Bucket=self.bucket, Key=key, Body=data, **extra)
            return key

        target = self._local_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return key

    def download_bytes(self, storage_key: str) -> bytes:
        key = _normalize_key(storage_key)
        if self.is_s3_enabled:
            resp = self._client().get_object(Bucket=self.bucket, Key=key)
            return resp["Body"].read()

        target = self._local_path(key)
        if not target.is_file():
            raise FileNotFoundError(f"Object '{key}' not found in local object store.")
        return target.read_bytes()

    def exists(self, storage_key: str) -> bool:
        try:
            key = _normalize_key(storage_key)
        except ValueError:
            return False
        if self.is_s3_enabled:
            try:
                self._client().head_object(Bucket=self.bucket, Key=key)
                return True
            except Exception:
                return False
        return self._local_path(key).is_file()

    def download_to_temp_file(self, storage_key: str, suffix: str = "") -> str:
        key = _normalize_key(storage_key)
        ext = suffix or Path(key).suffix or ".bin"
        data = self.download_bytes(key)
        fd, tmp_path = tempfile.mkstemp(prefix="hv_obj_", suffix=ext)
        try:
            with os.fdopen(fd, "wb") as f_out:
                f_out.write(data)
        except Exception:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
            raise
        return tmp_path

    def delete_object(self, storage_key: str) -> None:
        key = _normalize_key(storage_key)
        if self.is_s3_enabled:
            try:
                self._client().delete_object(Bucket=self.bucket, Key=key)
            except Exception:
                pass
            return
        target = self._local_path(key)
        if target.is_file():
            try:
                target.unlink()
            except Exception:
                pass


_storage_instance: Optional[StorageService] = None


def get_storage_service() -> StorageService:
    global _storage_instance
    if _storage_instance is None:
        _storage_instance = StorageService()
    return _storage_instance
