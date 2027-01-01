"""SupportDesk AI - /auth endpoints: register, login (JWT) and the current user's profile."""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.schemas import Token, UserCreate, UserOut
from app.security import authenticate_user, create_access_token, get_current_user, hash_password, normalize_email

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(user_in: UserCreate, db: Session = Depends(get_db)):
    """1. Create a customer account. The password is stored only as an Argon2 hash."""
    email = normalize_email(user_in.email)

    # 1a. Friendly error for an email that is already registered
    if db.scalars(select(User).where(User.email == email)).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

    # 1b. Insert and commit. The UNIQUE index still protects against two requests at once.
    user = User(email=email, full_name=user_in.full_name.strip(), hashed_password=hash_password(user_in.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")
    db.refresh(user)
    return user


@router.post("/login", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """2. Log in with email (in the "username" field) and password. Returns a JWT access token.

    This is an OAuth2 password form, so Swagger UI's "Authorize" button can use it directly.
    """
    user = authenticate_user(db, form.username, form.password)
    if user is None:
        # 2a. The same message for a wrong email and a wrong password (no account enumeration)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, expires_in = create_access_token(user.id)
    return Token(access_token=token, expires_in=expires_in)


@router.get("/me", response_model=UserOut)
def read_me(user: User = Depends(get_current_user)):
    """3. Protected: the profile of the user who owns the token."""
    return user
