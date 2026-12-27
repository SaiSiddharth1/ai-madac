"""
API dependencies — database sessions, current user extraction.
"""

from typing import Optional
from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token
from app.db.database import AsyncSessionLocal
from app.db.models import User

security_scheme = HTTPBearer(auto_error=False)

GUEST_EMAIL = "guest@aimadac.local"


async def _get_or_create_guest_user(db: AsyncSession) -> User:
    """Return the shared local guest user when login is optional/omitted."""
    result = await db.execute(select(User).where(User.email == GUEST_EMAIL))
    guest = result.scalar_one_or_none()
    if guest is None:
        guest = User(
            name="Guest User",
            email=GUEST_EMAIL,
            password_hash="guest-no-login",
        )
        db.add(guest)
        await db.commit()
        await db.refresh(guest)
    return guest


async def get_db():
    """Provide an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """
    Extract and validate the current user from JWT token when provided.
    Falls back to a local guest user when no token is supplied (optional login).
    """
    if credentials is None or not credentials.credentials:
        return await _get_or_create_guest_user(db)

    token = credentials.credentials
    payload = decode_access_token(token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id_str = payload.get("sub")
    if user_id_str is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
        )

    try:
        user_id = UUID(user_id_str)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user ID in token",
        )

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    return user
