"""Tests for read-only admin portal data access across user-uploaded CSVs."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from modelreplay.admin_reader import read_portal, read_uploaded_csv_bytes, read_uploaded_dataset
from modelreplay.data import build_runtime_schema_from_df, load_csv_source, validate_dataset
from modelreplay.storage import StorageError, register_user, save_uploaded_dataset


class TestAdminReader(unittest.TestCase):
    def test_bom_and_crlf_csv_uploads_open_and_download_for_admin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "modelreplay.db"
            uploads_dir = root / "uploads"

            user = register_user(
                username="alice_test",
                display_name="Alice Test",
                password="secret-password",
                db_path=db_path,
            )

            rows = "\r\n".join(["x,y"] + [f"{i},{i * 2}" for i in range(1, 65)]) + "\r\n"
            bom_crlf_bytes = b"\xef\xbb\xbf" + rows.encode("utf-8")
            raw_df = load_csv_source(bom_crlf_bytes)
            schema = build_runtime_schema_from_df(raw_df, target_column="y", dataset_name="bom_crlf")
            _, info = validate_dataset(raw_df, schema, min_rows=60, require_target=True)

            saved = save_uploaded_dataset(
                file_name="bom_crlf.csv",
                csv_bytes=bom_crlf_bytes,
                dataset_hash=info["dataset_hash"],
                row_count=info["row_count"],
                column_count=info["column_count"],
                schema_dict=schema.to_dict(),
                seed=42,
                user_id=user["user_id"],
                db_path=db_path,
                uploads_dir=uploads_dir,
            )

            portal = read_portal(root, user=user["user_id"], dataset=saved["dataset_id"])
            self.assertEqual(portal["total_users"], 1)
            self.assertEqual(portal["total_datasets"], 1)
            self.assertEqual(portal["dataset"]["file_name"], "bom_crlf.csv")

            dl_bytes, meta = read_uploaded_csv_bytes(root, user["user_id"], saved["dataset_id"])
            self.assertEqual(dl_bytes, bom_crlf_bytes)
            self.assertEqual(meta["file_name"], "bom_crlf.csv")

            frame, full_bytes = read_uploaded_dataset(root, user["user_id"], saved["dataset_id"])
            self.assertEqual(full_bytes, bom_crlf_bytes)
            pd.testing.assert_frame_equal(frame, raw_df)

    def test_tampered_csv_and_wrong_owner_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "modelreplay.db"
            uploads_dir = root / "uploads"

            user = register_user(
                username="bob_test",
                display_name="Bob Test",
                password="secret-password",
                db_path=db_path,
            )
            csv_bytes = ("\n".join(["x,y"] + [f"{i},{i + 1}" for i in range(1, 65)]) + "\n").encode("utf-8")
            raw_df = load_csv_source(csv_bytes)
            schema = build_runtime_schema_from_df(raw_df, target_column="y", dataset_name="plain")
            _, info = validate_dataset(raw_df, schema, min_rows=60, require_target=True)

            saved = save_uploaded_dataset(
                file_name="plain.csv",
                csv_bytes=csv_bytes,
                dataset_hash=info["dataset_hash"],
                row_count=info["row_count"],
                column_count=info["column_count"],
                schema_dict=schema.to_dict(),
                seed=42,
                user_id=user["user_id"],
                db_path=db_path,
                uploads_dir=uploads_dir,
            )

            with self.assertRaises(LookupError):
                read_uploaded_csv_bytes(root, "usr_wrong", saved["dataset_id"])

            stored = uploads_dir / saved["file_path"]
            stored.write_bytes(csv_bytes + b"999,999\n")
            with self.assertRaises(StorageError):
                read_uploaded_csv_bytes(root, user["user_id"], saved["dataset_id"])
            with self.assertRaises(StorageError):
                read_uploaded_dataset(root, user["user_id"], saved["dataset_id"])


if __name__ == "__main__":
    unittest.main()
