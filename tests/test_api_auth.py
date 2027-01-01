"""SupportDesk AI - API tests: registration, login, JWT validation and /auth/me."""

import unittest
from datetime import timedelta

import jwt
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config
from app.database import SessionLocal
from app.main import app
from app.models import User
from app.security import create_access_token, verify_password
from tests.helpers import DatabaseTestCase

NEW_USER = {"email": "Carol@Example.com", "full_name": "Carol Lee", "password": "CarolPass123!"}


class ApiTestCase(DatabaseTestCase):
    """1. A test client for the FastAPI app. The lifespan (RAG sync, real Gemini client)
    is NOT started, and the database is the isolated test database."""

    def setUp(self):
        super().setUp()
        self.client = TestClient(app)
        self.addCleanup(app.dependency_overrides.clear)

    def login(self, email, password):
        return self.client.post("/auth/login", data={"username": email, "password": password})


class TestRegistration(ApiTestCase):
    # 2. Registration creates the user (email lower-cased) and never returns the password
    def test_register(self):
        response = self.client.post("/auth/register", json=NEW_USER)
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["email"], "carol@example.com")
        self.assertNotIn("password", body)
        self.assertNotIn("hashed_password", body)

    # 3. The password is stored as an Argon2 hash, never in plain text
    def test_password_is_hashed(self):
        self.client.post("/auth/register", json=NEW_USER)
        with SessionLocal() as db:
            user = db.scalars(select(User).where(User.email == "carol@example.com")).one()
        self.assertTrue(user.hashed_password.startswith("$argon2id$"))
        self.assertNotIn(NEW_USER["password"], user.hashed_password)
        self.assertTrue(verify_password(NEW_USER["password"], user.hashed_password))

    # 4. The same email (any letter case) cannot register twice
    def test_duplicate_email(self):
        self.client.post("/auth/register", json=NEW_USER)
        response = self.client.post("/auth/register", json={**NEW_USER, "email": "CAROL@example.com"})
        self.assertEqual(response.status_code, 409)
        self.assertIn("already exists", response.json()["detail"])

    # 5. Invalid input is rejected with 422
    def test_invalid_registration(self):
        cases = {
            "bad email": {**NEW_USER, "email": "not-an-email"},
            "short password": {**NEW_USER, "password": "short"},
            "empty name": {**NEW_USER, "full_name": ""},
            "missing field": {"email": "x@example.com"},
        }
        for name, body in cases.items():
            with self.subTest(name):
                self.assertEqual(self.client.post("/auth/register", json=body).status_code, 422)


class TestLogin(ApiTestCase):
    # 6. Correct credentials return a bearer token that works on /auth/me
    def test_login_and_me(self):
        response = self.login("alice@example.com", "AlicePass123!")
        self.assertEqual(response.status_code, 200)
        token = response.json()
        self.assertEqual(token["token_type"], "bearer")
        self.assertEqual(token["expires_in"], 30 * 60)
        me = self.client.get("/auth/me", headers={"Authorization": f"Bearer {token['access_token']}"})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["email"], "alice@example.com")

    # 7. Email is case-insensitive at login; a newly registered user can log in
    def test_login_variants(self):
        self.assertEqual(self.login("ALICE@example.com", "AlicePass123!").status_code, 200)
        self.client.post("/auth/register", json=NEW_USER)
        self.assertEqual(self.login("carol@example.com", NEW_USER["password"]).status_code, 200)

    # 8. Wrong password and unknown email give the SAME 401 response
    def test_invalid_credentials(self):
        wrong_password = self.login("alice@example.com", "WrongPass123!")
        unknown_email = self.login("nobody@example.com", "AlicePass123!")
        for response in (wrong_password, unknown_email):
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["detail"], "Incorrect email or password.")
        self.assertEqual(self.login("alice@example.com", "").status_code, 422)

    # 9. A deactivated account cannot log in
    def test_inactive_user(self):
        with SessionLocal() as db:
            db.get(User, self.alice.id).is_active = False
            db.commit()
        self.assertEqual(self.login("alice@example.com", "AlicePass123!").status_code, 401)


class TestTokens(ApiTestCase):
    def me(self, token):
        return self.client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})

    # 10. No token -> 401 on every protected endpoint
    def test_missing_token(self):
        for method, url in [("get", "/auth/me"), ("get", "/orders"), ("get", "/orders/101"),
                            ("post", "/orders/102/cancel"), ("get", "/tickets"), ("post", "/tickets"),
                            ("post", "/chat"), ("get", "/chat/sessions")]:
            with self.subTest(url=url):
                response = getattr(self.client, method)(url)
                self.assertEqual(response.status_code, 401)
                self.assertEqual(response.headers["www-authenticate"], "Bearer")

    # 11. Malformed, tampered, wrongly signed and "none"-algorithm tokens -> 401
    def test_invalid_tokens(self):
        good, _ = create_access_token(self.alice.id)
        forged = jwt.encode({"sub": str(self.alice.id), "type": "access", "exp": 9999999999},
                            "a-different-secret-key-that-is-long-enough", algorithm="HS256")
        unsigned = jwt.encode({"sub": str(self.alice.id), "type": "access", "exp": 9999999999}, None, algorithm="none")
        no_expiry = jwt.encode({"sub": str(self.alice.id), "type": "access"}, config.JWT_SECRET_KEY, algorithm="HS256")
        bad_subject = jwt.encode({"sub": "admin", "type": "access", "exp": 9999999999}, config.JWT_SECRET_KEY, algorithm="HS256")
        for name, token in {"garbage": "not.a.token", "tampered": good[:-4] + "AAAA", "forged": forged,
                            "alg none": unsigned, "no exp": no_expiry, "bad sub": bad_subject}.items():
            with self.subTest(name):
                self.assertEqual(self.me(token).status_code, 401)

    # 12. An expired token -> 401 with a clear message
    def test_expired_token(self):
        token, _ = create_access_token(self.alice.id, expires_delta=timedelta(seconds=-1))
        response = self.me(token)
        self.assertEqual(response.status_code, 401)
        self.assertIn("expired", response.json()["detail"])

    # 13. A valid token for a user that no longer exists -> 401
    def test_token_for_deleted_user(self):
        token, _ = create_access_token(self.alice.id)
        with SessionLocal() as db:
            db.delete(db.get(User, self.alice.id))
            db.commit()
        self.assertEqual(self.me(token).status_code, 401)


if __name__ == "__main__":
    unittest.main()
