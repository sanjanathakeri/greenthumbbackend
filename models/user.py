# """
# User Model for MongoDB (Pydantic v2 Compatible)
# backend/models/user.py
# """

# from pydantic import BaseModel, EmailStr, Field, field_validator, ConfigDict
# from typing import Optional, Literal
# from datetime import datetime
# from bson import ObjectId


# class PyObjectId(str):
#     """Custom ObjectId type for Pydantic v2"""
    
#     @classmethod
#     def __get_pydantic_core_schema__(cls, source_type, handler):
#         from pydantic_core import core_schema
        
#         return core_schema.union_schema([
#             core_schema.is_instance_schema(ObjectId),
#             core_schema.chain_schema([
#                 core_schema.str_schema(),
#                 core_schema.no_info_plain_validator_function(cls.validate),
#             ])
#         ],
#         serialization=core_schema.plain_serializer_function_ser_schema(
#             lambda x: str(x)
#         ))
    
#     @classmethod
#     def validate(cls, v):
#         if not ObjectId.is_valid(v):
#             raise ValueError("Invalid ObjectId")
#         return ObjectId(v)


# class UserBase(BaseModel):
#     """Base user model"""
#     email: EmailStr
#     role: Literal["farmer", "lab_expert", "admin"] = "farmer"
    
#     @field_validator('email')
#     @classmethod
#     def email_lowercase(cls, v):
#         return v.lower()


# class UserCreate(UserBase):
#     """User creation model"""
#     password: str = Field(..., min_length=6)
    
#     @field_validator('password')
#     @classmethod
#     def password_strength(cls, v):
#         if len(v) < 6:
#             raise ValueError('Password must be at least 6 characters long')
#         return v


# class UserLogin(BaseModel):
#     """User login model"""
#     email: EmailStr
#     password: str
    
#     @field_validator('email')
#     @classmethod
#     def email_lowercase(cls, v):
#         return v.lower()


# class UserInDB(UserBase):
#     """User model as stored in database"""
#     id: Optional[PyObjectId] = Field(default=None, alias="_id")
#     hashed_password: str
#     created_at: datetime = Field(default_factory=datetime.utcnow)
#     updated_at: datetime = Field(default_factory=datetime.utcnow)
#     is_active: bool = True
    
#     model_config = ConfigDict(
#         populate_by_name=True,
#         arbitrary_types_allowed=True,
#         json_encoders={ObjectId: str}
#     )


# class UserResponse(UserBase):
#     """User response model (without password)"""
#     id: str = Field(alias="_id")
#     created_at: datetime
#     is_active: bool
    
#     model_config = ConfigDict(
#         populate_by_name=True,
#         json_encoders={ObjectId: str}
#     )


# class Token(BaseModel):
#     """JWT Token response"""
#     access_token: str
#     token_type: str = "bearer"
#     user: UserResponse


# class TokenData(BaseModel):
#     """Token payload data"""
#     email: Optional[str] = None
#     role: Optional[str] = None
"""
User Model for MongoDB (Pydantic v2 Compatible)
backend/models/user.py
"""

from pydantic import BaseModel, EmailStr, Field, field_validator, ConfigDict
from typing import Optional, Literal, List
from datetime import datetime
from bson import ObjectId


class PyObjectId(str):
    """Custom ObjectId type for Pydantic v2"""
    
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type, handler):
        from pydantic_core import core_schema
        
        return core_schema.union_schema([
            core_schema.is_instance_schema(ObjectId),
            core_schema.chain_schema([
                core_schema.str_schema(),
                core_schema.no_info_plain_validator_function(cls.validate),
            ])
        ],
        serialization=core_schema.plain_serializer_function_ser_schema(
            lambda x: str(x)
        ))
    
    @classmethod
    def validate(cls, v):
        if not ObjectId.is_valid(v):
            raise ValueError("Invalid ObjectId")
        return ObjectId(v)


class UserBase(BaseModel):
    """Base user model"""
    email: EmailStr
    role: Literal["farmer", "lab_expert", "admin"] = "farmer"
    
    @field_validator('email')
    @classmethod
    def email_lowercase(cls, v):
        return v.lower()


class UserCreate(UserBase):
    """User creation model"""
    password: str = Field(..., min_length=6)
    
    @field_validator('password')
    @classmethod
    def password_strength(cls, v):
        if len(v) < 6:
            raise ValueError('Password must be at least 6 characters long')
        return v


class UserLogin(BaseModel):
    """User login model"""
    email: EmailStr
    password: str
    
    @field_validator('email')
    @classmethod
    def email_lowercase(cls, v):
        return v.lower()


class UserInDB(UserBase):
    """User model as stored in database"""
    id: Optional[PyObjectId] = Field(default=None, alias="_id")
    hashed_password: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    is_active: bool = True
    crops: List[str] = Field(default_factory=list)  # NEW FIELD - stores crop IDs
    
    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str}
    )


class UserResponse(UserBase):
    """User response model (without password)"""
    id: str = Field(alias="_id")
    created_at: datetime
    is_active: bool
    
    model_config = ConfigDict(
        populate_by_name=True,
        json_encoders={ObjectId: str}
    )


class Token(BaseModel):
    """JWT Token response"""
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class TokenData(BaseModel):
    """Token payload data"""
    email: Optional[str] = None
    role: Optional[str] = None