"""
Crops Management Routes
backend/routes/crops.py
"""

from fastapi import APIRouter, HTTPException, status, Depends
from typing import List
from pydantic import BaseModel
import logging

from utils.auth import get_current_user
from database.mongodb import get_db

logger = logging.getLogger(__name__)

# router = APIRouter(prefix="/crops", tags=["Crops Management"])
router = APIRouter(tags=["Crops Management"])  # Remove prefix from here


class CropItem(BaseModel):
    """Crop item model"""
    crop_id: str


class CropsResponse(BaseModel):
    """Crops list response"""
    crops: List[str]


@router.get("/my-crops", response_model=CropsResponse)
async def get_my_crops(current_user: dict = Depends(get_current_user)):
    """
    Get current user's saved crops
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
        
        # Return crops list (empty list if not set)
        crops = user.get("crops", [])
        
        logger.info(f"Retrieved {len(crops)} crops for user: {current_user['email']}")
        
        return CropsResponse(crops=crops)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting crops: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve crops"
        )


@router.post("/add", response_model=CropsResponse)
async def add_crop(
    crop: CropItem,
    current_user: dict = Depends(get_current_user)
):
    """
    Add a crop to user's list
    """
    try:
        db = get_db()
        users_collection = db.users
        
        # Get current crops
        user = await users_collection.find_one({"email": current_user["email"]})
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        current_crops = user.get("crops", [])
        
        # Check if crop already exists
        if crop.crop_id in current_crops:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Crop already added"
            )
        
        # Add crop
        current_crops.append(crop.crop_id)
        
        # Update in database
        await users_collection.update_one(
            {"email": current_user["email"]},
            {"$set": {"crops": current_crops}}
        )
        
        logger.info(f"Added crop {crop.crop_id} for user: {current_user['email']}")
        
        return CropsResponse(crops=current_crops)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error adding crop: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to add crop"
        )


@router.delete("/remove/{crop_id}", response_model=CropsResponse)
async def remove_crop(
    crop_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Remove a crop from user's list
    """
    try:
        db = get_db()
        users_collection = db.users
        
        # Get current crops
        user = await users_collection.find_one({"email": current_user["email"]})
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        current_crops = user.get("crops", [])
        
        # Check if crop exists
        if crop_id not in current_crops:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Crop not found in your list"
            )
        
        # Remove crop
        current_crops.remove(crop_id)
        
        # Update in database
        await users_collection.update_one(
            {"email": current_user["email"]},
            {"$set": {"crops": current_crops}}
        )
        
        logger.info(f"Removed crop {crop_id} for user: {current_user['email']}")
        
        return CropsResponse(crops=current_crops)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error removing crop: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to remove crop"
        )


@router.put("/update", response_model=CropsResponse)
async def update_crops(
    crops_data: CropsResponse,
    current_user: dict = Depends(get_current_user)
):
    """
    Update entire crops list for user (bulk update)
    """
    try:
        db = get_db()
        users_collection = db.users
        
        # Update crops
        await users_collection.update_one(
            {"email": current_user["email"]},
            {"$set": {"crops": crops_data.crops}}
        )
        
        logger.info(f"Updated crops list for user: {current_user['email']}")
        
        return crops_data
        
    except Exception as e:
        logger.error(f"Error updating crops: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update crops"
        )