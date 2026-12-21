from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from threading import Lock
from time import monotonic
from uuid import uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select

from .models import AuthSession, User

PASSWORD_HASHER = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)
BEARER = HTTPBearer(auto_error=False)


def database_session(request: Request):
    db = request.app.state.database
    if db is None:
        raise HTTPException(503, "Database unavailable")
    with db.sessions() as session:
        try:
            yield session
        except Exception:
            session.rollback()
            raise


class AttemptLimiter:
    def __init__(self, limit=8, window=300):
        self.limit = limit
        self.window = window
        self.items = OrderedDict()
        self.lock = Lock()

    def check(self, key):
        with self.lock:
            now = monotonic()
            count, until = self.items.get(key, (0, now + self.window))
            if until <= now:
                count, until = 0, now + self.window
            if count >= self.limit:
                raise HTTPException(429, "Too many authentication attempts")
            self.items[key] = (count + 1, until)
            self.items.move_to_end(key)
            while len(self.items) > 4096:
                self.items.popitem(last=False)

    def clear(self, key):
        with self.lock:
            self.items.pop(key, None)


def encode_token(settings, user, session_id, expires):
    now = datetime.now(UTC)
    return jwt.encode(
        dict(
            sub=str(user.id),
            jti=session_id,
            iat=now,
            exp=expires,
            iss=settings.jwt_issuer,
            aud=settings.jwt_audience,
        ),
        settings.jwt_secret_key.get_secret_value(),
        algorithm="HS256",
    )


def verify_token(settings, token):
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=["HS256"],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={"require": ["exp", "iat", "sub", "jti", "iss", "aud"]},
        )
        return int(claims["sub"]), str(claims["jti"])
    except (jwt.PyJWTError, ValueError, TypeError):
        raise HTTPException(
            401,
            "Invalid or expired authentication",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None


SESSION_DEP = Depends(database_session)
CREDENTIALS_DEP = Depends(BEARER)


def authenticate(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = CREDENTIALS_DEP,
    session=SESSION_DEP,
):
    if credentials is None:
        raise HTTPException(
            401, "Authentication required", headers={"WWW-Authenticate": "Bearer"}
        )
    user_id, jti = verify_token(request.app.state.settings, credentials.credentials)
    auth = session.get(AuthSession, jti)
    if (
        auth is None
        or auth.user_id != user_id
        or auth.revoked
        or auth.expires_at <= datetime.now(UTC)
    ):
        raise HTTPException(401, "Invalid or expired authentication")
    user = session.get(User, user_id)
    if user is None:
        raise HTTPException(401, "Invalid or expired authentication")
    return user, auth


def verify_password(hash_value, password):
    try:
        return PASSWORD_HASHER.verify(hash_value, password)
    except (VerificationError, InvalidHashError):
        return False


def login_user(session, settings, email, password, dummy_hash):
    user = session.scalar(select(User).where(User.email == email))
    verified = verify_password(user.password_hash if user else dummy_hash, password)
    if not verified or user is None:
        raise HTTPException(401, "Invalid credentials")
    expiry = datetime.now(UTC) + timedelta(
        minutes=settings.jwt_access_token_expire_minutes
    )
    sid = str(uuid4())
    session.add(AuthSession(id=sid, user_id=user.id, expires_at=expiry, revoked=False))
    return dict(
        access_token=encode_token(settings, user, sid, expiry),
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )
