import hashlib
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.auth import get_user_info, init_db, migrate_csv_users, register_user, verify_user
from src.config import MODEL_BUNDLE_PATH, MODEL_METRICS_PATH
from src.features import clean_news_text, extract_stylometry_metrics, load_model_artifacts, predict_article


class TestPreprocessing(unittest.TestCase):
    def test_clean_news_text_strips_reuters_and_urls(self):
        raw = "WASHINGTON (Reuters) - Lawmakers passed the bill. Read more at https://example.com/news"
        cleaned = clean_news_text(raw, title="Budget Vote")
        self.assertNotIn("Reuters", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("Budget Vote", cleaned)
        self.assertIn("Lawmakers passed the bill", cleaned)

    def test_stylometry_metrics(self):
        stats = extract_stylometry_metrics("SHOCKING NEWS!! Why?! 123")
        self.assertEqual(stats["exclamation_count"], 3.0)
        self.assertEqual(stats["question_count"], 1.0)
        self.assertGreater(stats["all_caps_word_ratio"], 0.0)


class TestSQLiteAuth(unittest.TestCase):
    def test_register_verify_and_legacy_csv_migration_upgrade(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "users.db"
            init_db(db_path)

            ok_bad, _ = register_user("ab", "123456", db_path=db_path)
            self.assertFalse(ok_bad)

            ok_short_pw, _ = register_user("valid_user", "123", db_path=db_path)
            self.assertFalse(ok_short_pw)

            ok, _ = register_user("valid_user", "StrongPass99", db_path=db_path)
            self.assertTrue(ok)

            ok_dup, _ = register_user("VALID_USER", "StrongPass99", db_path=db_path)
            self.assertFalse(ok_dup)

            self.assertTrue(verify_user("valid_user", "StrongPass99", db_path=db_path))
            self.assertFalse(verify_user("valid_user", "WrongPass", db_path=db_path))

            info = get_user_info("valid_user", db_path=db_path)
            self.assertIsNotNone(info)
            self.assertIsNotNone(info["last_login_at"])

            # Verify legacy CSV migration + SHA-256 -> PBKDF2 upgrade on login
            csv_path = Path(tmpdir) / "legacy_users.csv"
            legacy_hash = hashlib.sha256(b"LegacyPass1").hexdigest()
            csv_path.write_text(f"username,password\nlegacy_user,{legacy_hash}\n", encoding="utf-8")

            migrated = migrate_csv_users(csv_path, db_path=db_path)
            self.assertEqual(migrated, 1)
            self.assertTrue(verify_user("legacy_user", "LegacyPass1", db_path=db_path))

            conn = sqlite3.connect(str(db_path))
            stored = conn.execute(
                "SELECT password_hash FROM users WHERE username = ?", ("legacy_user",)
            ).fetchone()[0]
            conn.close()
            self.assertTrue(stored.startswith("pbkdf2_sha256$"))


class TestModelInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle, cls.metrics = load_model_artifacts(MODEL_BUNDLE_PATH, MODEL_METRICS_PATH)

    def test_metrics_present(self):
        self.assertEqual(self.metrics["best_model"], "Calibrated LinearSVC")
        self.assertGreater(self.metrics["best_metrics"]["accuracy"], 0.99)

    def test_predict_real_and_fake_ood(self):
        real_res = predict_article(
            self.bundle,
            title="Central bank signals measured approach on interest rates",
            text=(
                "Central bank officials said on Wednesday that economic growth remains resilient "
                "and policymakers will monitor inflation and labor market reports before making "
                "additional monetary policy adjustments."
            ),
        )
        self.assertEqual(real_res.verdict, "REAL")
        self.assertGreater(real_res.prob_real, 0.7)
        self.assertGreater(len(real_res.model_breakdown), 0)

        fake_res = predict_article(
            self.bundle,
            title="SHOCKING!! Secret leaked memo EXPOSES global elites banning cash!!",
            text=(
                "BREAKING NEWS!! Mainstream media REFUSES to report this BOMBSHELL leak! "
                "Share this URGENT warning before they DELETE it!!"
            ),
        )
        self.assertEqual(fake_res.verdict, "FAKE")
        self.assertGreater(fake_res.prob_fake, 0.7)


if __name__ == "__main__":
    unittest.main()
