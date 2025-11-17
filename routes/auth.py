"""
Authentication Routes
backend/routes/auth.py
"""

from fastapi import APIRouter, HTTPException, status, Depends


from datetime import datetime
from bson import ObjectId
import logging

from models.user import UserCreate, UserLogin, UserResponse, Token
from utils.auth import (
    get_password_hash,
    verify_password,
    create_access_token,
    get_current_user
)
from database.mongodb import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/signup", response_model=Token, status_code=status.HTTP_201_CREATED)
async def signup(user: UserCreate):
    """
    Register a new user
    
    - **email**: User email address
    - **password**: User password (min 6 characters)
    - **role**: User role (farmer, lab_expert, admin)
    """
    try:
        db = get_db()
        users_collection = db.users
        
        # Check if user already exists
        existing_user = await users_collection.find_one({"email": user.email.lower()})
        if existing_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered"
            )
        
        # Hash password
        hashed_password = get_password_hash(user.password)
        
        # Create user document
        user_doc = {
            "email": user.email.lower(),
            "hashed_password": hashed_password,
            "role": user.role,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow(),
            "is_active": True
        }
        
        # Insert user
        result = await users_collection.insert_one(user_doc)
        user_doc["_id"] = result.inserted_id
        
        # Create access token
        access_token = create_access_token(
            data={
                "sub": user.email.lower(),
                "role": user.role,
                "user_id": str(result.inserted_id)
            }
        )
        
        # Prepare user response
        user_response = UserResponse(
            _id=str(result.inserted_id),
            email=user.email.lower(),
            role=user.role,
            created_at=user_doc["created_at"],
            is_active=user_doc["is_active"]
        )
        
        logger.info(f"New user registered: {user.email}")
        
        return Token(
            access_token=access_token,
            token_type="bearer",
            user=user_response
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Signup error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create user"
        )


@router.post("/login", response_model=Token)
async def login(credentials: UserLogin):
    """
    Login with email and password
    
    - **email**: User email address
    - **password**: User password
    """
    try:
        db = get_db()
        users_collection = db.users
        
        # Find user by email
        user = await users_collection.find_one({"email": credentials.email.lower()})
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password"
            )
        
        # Verify password
        if not verify_password(credentials.password, user["hashed_password"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password"
            )
        
        # Check if user is active
        if not user.get("is_active", True):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is inactive"
            )
        
        # Create access token
        access_token = create_access_token(
            data={
                "sub": user["email"],
                "role": user["role"],
                "user_id": str(user["_id"])
            }
        )
        
        # Prepare user response
        user_response = UserResponse(
            _id=str(user["_id"]),
            email=user["email"],
            role=user["role"],
            created_at=user["created_at"],
            is_active=user["is_active"]
        )
        
        logger.info(f"User logged in: {user['email']}")
        
        return Token(
            access_token=access_token,
            token_type="bearer",
            user=user_response
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Login error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Login failed"
        )


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(current_user: dict = Depends(get_current_user)):
    """
    Get current user information from token
    Requires valid JWT token in Authorization header
    """
    try:
        db = get_db()
        users_collection = db.users
        
        # Get user from database
        user = await users_collection.find_one({"email": current_user["email"]})
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        return UserResponse(
            _id=str(user["_id"]),
            email=user["email"],
            role=user["role"],
            created_at=user["created_at"],
            is_active=user["is_active"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get user info error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get user information"
        )


@router.post("/logout")
async def logout(current_user: dict = Depends(get_current_user)):
    """
    Logout user (client should delete token)
    
    Note: JWT tokens are stateless. The client should delete the token.
    This endpoint is provided for logging purposes.
    """
    logger.info(f"User logged out: {current_user['email']}")
    
    return {
        "message": "Logged out successfully",
        "detail": "Please delete the access token from client storage"
    }