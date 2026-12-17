
import sqlite3

from fastapi import (
    APIRouter,
    HTTPException,
    Depends
)

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)

from pydantic import BaseModel, EmailStr, Field

from src.authentication.user_database import (
    initialize_user_database,
    create_user,
    get_user_by_email,
    get_user_by_id
)

from src.authentication.security import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token
)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)

bearer_scheme = HTTPBearer(
    auto_error=False
)

initialize_user_database()

DUMMY_HASH = hash_password(
    "dummy-password-for-verification"
)


# ----------------------------------------
# Request Models
# ----------------------------------------

class RegisterRequest(BaseModel):

    full_name: str = Field(
        min_length=2,
        max_length=100
    )

    email: EmailStr

    password: str = Field(
        min_length=8,
        max_length=128
    )


class LoginRequest(BaseModel):

    email: EmailStr

    password: str = Field(
        min_length=1,
        max_length=128
    )


# ----------------------------------------
# Register User
# ----------------------------------------

@router.post("/register", status_code=201)
def register_user(request: RegisterRequest):

    email = request.email.lower().strip()

    full_name = request.full_name.strip()

    if len(full_name) < 2:

        raise HTTPException(
            status_code=400,
            detail="Enter a valid full name."
        )

    existing_user = get_user_by_email(email)

    if existing_user:

        raise HTTPException(
            status_code=409,
            detail="Email already registered."
        )

    hashed_password = hash_password(
        request.password
    )

    try:

        create_user(
            full_name,
            email,
            hashed_password
        )

    except sqlite3.IntegrityError:

        raise HTTPException(
            status_code=409,
            detail="Email already registered."
        )

    return {
        "message": "Registration successful."
    }


# ----------------------------------------
# Login User
# ----------------------------------------

@router.post("/login")
def login_user(request: LoginRequest):

    email = request.email.lower().strip()

    user = get_user_by_email(email)

    stored_hash = (
        user["password_hash"]
        if user
        else DUMMY_HASH
    )

    valid_password = verify_password(
        request.password,
        stored_hash
    )

    if not user or not valid_password:

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )

    access_token = create_access_token(
        user["id"]
    )

    return {
        "message": "Login successful.",
        "access_token": access_token,
        "token_type": "bearer",
        "user": {
            "id": user["id"],
            "full_name": user["full_name"],
            "email": user["email"]
        }
    }


# ----------------------------------------
# Get Authenticated User
# ----------------------------------------

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(
        bearer_scheme
    )
):

    unauthorized = HTTPException(
        status_code=401,
        detail="Invalid or expired session.",
        headers={
            "WWW-Authenticate": "Bearer"
        }
    )

    if credentials is None:

        raise unauthorized

    user_id = decode_access_token(
        credentials.credentials
    )

    if not user_id:

        raise unauthorized

    user = get_user_by_id(user_id)

    if not user:

        raise unauthorized

    return {
        "id": user["id"],
        "full_name": user["full_name"],
        "email": user["email"]
    }


# ----------------------------------------
# Current User Profile
# ----------------------------------------

@router.get("/me")
def get_profile(
    current_user=Depends(get_current_user)
):

    return current_user
