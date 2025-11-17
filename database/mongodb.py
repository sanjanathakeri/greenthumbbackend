"""
MongoDB Database Connection with SSL Fix
backend/database/mongodb.py
"""

from motor.motor_asyncio import AsyncIOMotorClient
from pymongo.errors import ConnectionFailure
import os
from typing import Optional
import logging
import certifi
import ssl

logger = logging.getLogger(__name__)

class MongoDB:
    """MongoDB connection manager"""
    
    client: Optional[AsyncIOMotorClient] = None
    database = None
    
    @classmethod
    async def connect_db(cls):
        """Connect to MongoDB with SSL support"""
        try:
            # Get MongoDB URI from environment variable
            mongodb_uri = os.getenv(
                "MONGODB_URI",
                "mongodb+srv://username:password@cluster.mongodb.net/?retryWrites=true&w=majority"
            )
            
            database_name = os.getenv("DATABASE_NAME", "greenthumb_db")
            
            logger.info("Connecting to MongoDB...")
            
            # SSL/TLS configuration for Windows compatibility
            cls.client = AsyncIOMotorClient(
                mongodb_uri,
                serverSelectionTimeoutMS=10000,
                connectTimeoutMS=20000,
                socketTimeoutMS=20000,
                maxPoolSize=10,
                minPoolSize=1,
                tlsCAFile=certifi.where(),  # Use certifi SSL certificates
                tls=True,
                tlsAllowInvalidCertificates=False
            )
            
            # Test connection
            await cls.client.admin.command('ping')
            
            cls.database = cls.client[database_name]
            
            logger.info(f"✓ Connected to MongoDB database: {database_name}")
            
            # Create indexes
            await cls.create_indexes()
            
        except ConnectionFailure as e:
            logger.error(f"✗ Failed to connect to MongoDB: {str(e)}")
            logger.error("Please check your MONGODB_URI in .env file")
            raise
        except Exception as e:
            logger.error(f"✗ MongoDB connection error: {str(e)}")
            logger.error("Try updating your MongoDB URI or check your internet connection")
            raise
    
    @classmethod
    async def create_indexes(cls):
        """Create database indexes"""
        try:
            # Create unique index on email
            await cls.database.users.create_index("email", unique=True)
            logger.info("✓ Database indexes created")
        except Exception as e:
            logger.warning(f"Index creation warning: {str(e)}")
    
    @classmethod
    async def close_db(cls):
        """Close MongoDB connection"""
        if cls.client:
            cls.client.close()
            logger.info("✓ MongoDB connection closed")
    
    @classmethod
    def get_database(cls):
        """Get database instance"""
        if cls.database is None:
            raise Exception("Database not connected. Call connect_db() first.")
        return cls.database
    
    @classmethod
    def get_collection(cls, collection_name: str):
        """Get a specific collection"""
        db = cls.get_database()
        return db[collection_name]


# Convenience function to get database
def get_db():
    """Get database instance"""
    return MongoDB.get_database()