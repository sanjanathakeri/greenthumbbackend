
# """
# FastAPI Backend for Plant Disease & Soil Analysis with MongoDB Authentication
# Complete integrated application server
# """

# from dotenv import load_dotenv
# import os
# load_dotenv()

# from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import JSONResponse
# from contextlib import asynccontextmanager
# import shutil
# from pathlib import Path
# import torch
# import torchvision.transforms as transforms
# from PIL import Image
# import io
# from typing import List, Dict
# from pydantic import BaseModel
# import uvicorn
# import logging

# # Import authentication routes
# from routes.auth import router as auth_router
# from database.mongodb import MongoDB

# # Import your existing models
# from models.disease_classifier import PlantDiseaseClassifier
# from models.soil_analyzer import SoilAnalyzer
# from utils.dataset_handler import DatasetHandler
# from utils.training import ModelTrainer
# from utils.soil_processing import SoilImageProcessor

# # Setup logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# # Initialize models and utilities (global variables)
# classifier = None
# dataset_handler = None
# trainer = None
# soil_analyzer = None
# image_processor = None

# # ============================================================
# # PYDANTIC MODELS
# # ============================================================

# class PredictionResponse(BaseModel):
#     crop_type: str
#     disease_status: str
#     severity_level: int
#     confidence: float
#     recommendations: List[str]

# class TrainingConfig(BaseModel):
#     epochs: int = 50
#     batch_size: int = 8
#     learning_rate: float = 0.001
#     test_split: float = 0.2

# class SoilAnalysisResponse(BaseModel):
#     pH: float
#     moisture: float
#     nitrogen: float
#     phosphorus: float
#     potassium: float
#     texture: str
#     texture_breakdown: Dict[str, int]
#     recommendations: List[str]
#     confidence: float

# class ManualSoilAnalysisRequest(BaseModel):
#     pH: float
#     nitrogen: float
#     phosphorus: float
#     potassium: float
#     moisture: float

# # ============================================================
# # APP LIFESPAN (STARTUP & SHUTDOWN)
# # ============================================================

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Application lifespan manager - handles startup and shutdown"""
#     global classifier, dataset_handler, trainer, soil_analyzer, image_processor
    
#     # ===== STARTUP =====
#     logger.info("Starting GreenThumb API...")
    
#     # Connect to MongoDB
#     await MongoDB.connect_db()
#     logger.info("✓ MongoDB Connected")
    
#     # Create necessary directories for plant/soil models
#     Path("data/raw").mkdir(parents=True, exist_ok=True)
#     Path("data/processed").mkdir(parents=True, exist_ok=True)
#     Path("models/saved").mkdir(parents=True, exist_ok=True)
#     Path("models/checkpoints").mkdir(parents=True, exist_ok=True)
    
#     # Initialize plant disease models
#     dataset_handler = DatasetHandler(base_path="data")
#     classifier = PlantDiseaseClassifier(model_path="models/saved/plant_classifier.pth")
#     trainer = ModelTrainer(dataset_handler=dataset_handler, classifier=classifier)
#     logger.info("✓ Plant Disease Analysis Models Loaded")
    
#     # Initialize soil analysis models
#     soil_analyzer = SoilAnalyzer()
#     image_processor = SoilImageProcessor()
#     logger.info("✓ Soil Analysis Models Loaded")
    
#     logger.info("✓ GreenThumb API Started Successfully")
    
#     yield
    
#     # ===== SHUTDOWN =====
#     logger.info("Shutting down GreenThumb API...")
#     await MongoDB.close_db()
#     logger.info("✓ GreenThumb API Shutdown Complete")

# # ============================================================
# # INITIALIZE FASTAPI APP
# # ============================================================

# app = FastAPI(
#     title="GreenThumb Plant & Soil Analysis API",
#     description="AI-powered plant disease detection, soil analysis, and user authentication with MongoDB",
#     version="2.0.0",
#     lifespan=lifespan
# )

# # Add CORS middleware
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # In production, specify your frontend URL
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Include authentication routes
# app.include_router(auth_router, prefix="/auth", tags=["Authentication"])

# # ============================================================
# # ROOT & HEALTH CHECK ENDPOINTS
# # ============================================================

# @app.get("/")
# async def root():
#     """Root endpoint"""
#     return {
#         "message": "GreenThumb API",
#         "version": "2.0.0",
#         "status": "running",
#         "services": {
#             "authentication": "enabled",
#             "plant_disease": "enabled",
#             "soil_analysis": "enabled"
#         },
#         "endpoints": {
#             "docs": "/docs",
#             "auth": "/auth/*",
#             "plant_disease": "/analyze, /batch-analyze, /train",
#             "soil_analysis": "/soil/*"
#         }
#     }

# @app.get("/health")
# async def health_check():
#     """Health check endpoint"""
#     try:
#         # Check MongoDB connection
#         db = MongoDB.get_database()
#         await db.command('ping')
#         mongo_status = "connected"
#     except:
#         mongo_status = "disconnected"
    
#     return {
#         "status": "healthy",
#         "service": "GreenThumb API",
#         "version": "2.0.0",
#         "mongodb": mongo_status,
#         "authentication": "enabled",
#         "gpu_available": torch.cuda.is_available(),
#         "plant_disease_model": "Ready" if classifier else "Not Loaded",
#         "soil_analysis_model": "Ready" if soil_analyzer else "Not Loaded"
#     }

# # ============================================================
# # PLANT DISEASE ENDPOINTS
# # ============================================================

# @app.post("/analyze", response_model=PredictionResponse, tags=["Plant Disease"])
# async def analyze_plant(file: UploadFile = File(...)):
#     """
#     Analyze a single plant image for disease detection
#     """
#     try:
#         if not file.content_type.startswith("image/"):
#             raise HTTPException(status_code=400, detail="File must be an image")
        
#         contents = await file.read()
#         image = Image.open(io.BytesIO(contents)).convert("RGB")
        
#         prediction = classifier.predict(image)
#         recommendations = classifier.get_recommendations(
#             prediction["crop_type"],
#             prediction["disease_status"],
#             prediction["severity_level"]
#         )
        
#         return PredictionResponse(
#             crop_type=prediction["crop_type"],
#             disease_status=prediction["disease_status"],
#             severity_level=prediction["severity_level"],
#             confidence=prediction["confidence"],
#             recommendations=recommendations
#         )
    
#     except Exception as e:
#         logger.error(f"Plant analysis error: {str(e)}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/batch-analyze", tags=["Plant Disease"])
# async def batch_analyze(files: List[UploadFile] = File(...)):
#     """
#     Analyze multiple plant images in batch
#     """
#     results = []
    
#     for file in files:
#         try:
#             contents = await file.read()
#             image = Image.open(io.BytesIO(contents)).convert("RGB")
#             prediction = classifier.predict(image)
            
#             results.append({
#                 "filename": file.filename,
#                 "prediction": prediction,
#                 "status": "success"
#             })
#         except Exception as e:
#             results.append({
#                 "filename": file.filename,
#                 "error": str(e),
#                 "status": "failed"
#             })
    
#     return {
#         "results": results,
#         "total": len(files),
#         "successful": sum(1 for r in results if r["status"] == "success")
#     }

# @app.post("/train", tags=["Plant Disease"])
# async def train_model(config: TrainingConfig, background_tasks: BackgroundTasks):
#     """
#     Start model training with custom configuration
#     """
#     try:
#         if not dataset_handler.validate_dataset():
#             raise HTTPException(
#                 status_code=400,
#                 detail="Dataset not properly organized. Please upload training images first."
#             )
        
#         background_tasks.add_task(
#             trainer.train,
#             epochs=config.epochs,
#             batch_size=config.batch_size,
#             learning_rate=config.learning_rate,
#             test_split=config.test_split
#         )
        
#         return {
#             "status": "training_started",
#             "config": config.dict(),
#             "message": "Model training started in background"
#         }
    
#     except Exception as e:
#         logger.error(f"Training error: {str(e)}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/dataset-stats", tags=["Plant Disease"])
# async def get_dataset_stats():
#     """
#     Get statistics about the training dataset
#     """
#     stats = dataset_handler.get_statistics()
#     return stats

# @app.get("/model-info", tags=["Plant Disease"])
# async def get_model_info():
#     """
#     Get current model information
#     """
#     return {
#         "model_type": "ResNet50 + Custom Classifier",
#         "crops_supported": classifier.crops_list if classifier else [],
#         "severity_levels": [0, 20, 40, 60, 80, 100],
#         "input_size": [224, 224],
#         "status": "Ready" if classifier else "Not Loaded"
#     }

# # ============================================================
# # SOIL ANALYSIS ENDPOINTS
# # ============================================================

# @app.post("/soil/analyze-image", response_model=SoilAnalysisResponse, tags=["Soil Analysis"])
# async def analyze_soil_image(file: UploadFile = File(...)):
#     """
#     Analyze soil image to predict parameters (pH, NPK, moisture, texture)
#     """
#     try:
#         if not file.content_type.startswith("image/"):
#             raise HTTPException(
#                 status_code=400,
#                 detail="File must be an image (JPEG, PNG)"
#             )
        
#         image_bytes = await file.read()
        
#         if not image_processor.validate_image(image_bytes):
#             raise HTTPException(
#                 status_code=400,
#                 detail="Invalid image or image size not supported"
#             )
        
#         logger.info(f"Processing soil image: {file.filename}")
        
#         # Extract features from image
#         features = image_processor.process_image_file(image_bytes)
        
#         # Get predictions from soil analyzer
#         predictions = soil_analyzer.predict_from_features(features)
        
#         # Get crop recommendations based on soil parameters
#         recommendations = soil_analyzer.get_crop_recommendations(predictions)
        
#         logger.info(f"Soil analysis complete for {file.filename}")
        
#         return SoilAnalysisResponse(
#             pH=predictions['pH'],
#             moisture=predictions['moisture'],
#             nitrogen=predictions['nitrogen'],
#             phosphorus=predictions['phosphorus'],
#             potassium=predictions['potassium'],
#             texture=predictions['texture'],
#             texture_breakdown=predictions['texture_breakdown'],
#             recommendations=recommendations,
#             confidence=predictions['confidence']
#         )
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Soil analysis failed: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Soil analysis failed: {str(e)}")

# @app.post("/soil/analyze-manual", response_model=SoilAnalysisResponse, tags=["Soil Analysis"])
# async def analyze_soil_manual(data: ManualSoilAnalysisRequest):
#     """
#     Analyze soil using manual parameter input (without image)
#     """
#     try:
#         # Create synthetic features from manual input
#         features = {
#             'r': 128 + (data.pH - 6.5) * 10,
#             'g': 100 + (data.nitrogen / 2),
#             'b': 80 + (data.phosphorus),
#             'h': 20 + (data.moisture / 5),
#             's': 50 + (data.potassium / 5),
#             'v': 100 - (data.moisture / 2),
#             'edge_density': data.nitrogen / 2,
#             'roughness': data.moisture * 10
#         }
        
#         predictions = soil_analyzer.predict_from_features(features)
#         recommendations = soil_analyzer.get_crop_recommendations(predictions)
        
#         return SoilAnalysisResponse(
#             pH=data.pH,
#             moisture=data.moisture,
#             nitrogen=data.nitrogen,
#             phosphorus=data.phosphorus,
#             potassium=data.potassium,
#             texture=predictions['texture'],
#             texture_breakdown=predictions['texture_breakdown'],
#             recommendations=recommendations,
#             confidence=0.85
#         )
        
#     except Exception as e:
#         logger.error(f"Manual soil analysis failed: {str(e)}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/soil/texture-types", tags=["Soil Analysis"])
# async def get_texture_types():
#     """Get information about different soil texture types"""
#     return {
#         "textures": [
#             {
#                 "name": "Sandy",
#                 "description": "Large particles, excellent drainage, low nutrient retention",
#                 "ideal_for": ["Carrots", "Potatoes", "Radishes", "Peanuts"]
#             },
#             {
#                 "name": "Clay",
#                 "description": "Small particles, poor drainage, high nutrient retention",
#                 "ideal_for": ["Cabbage", "Broccoli", "Brussels sprouts", "Kale"]
#             },
#             {
#                 "name": "Loamy",
#                 "description": "Balanced mixture - ideal for most plants",
#                 "ideal_for": ["Most vegetables", "Flowers", "Shrubs", "Herbs"]
#             },
#             {
#                 "name": "Silty",
#                 "description": "Medium particles, good fertility and moisture retention",
#                 "ideal_for": ["Most crops", "Perennials", "Shrubs"]
#             }
#         ]
#     }

# @app.get("/soil/ph-guide", tags=["Soil Analysis"])
# async def get_ph_guide():
#     """Get pH level guide for different crops"""
#     return {
#         "ph_ranges": {
#             "highly_acidic": {"range": "4.0-5.5", "crops": ["Blueberries", "Azaleas", "Cranberries"]},
#             "slightly_acidic": {"range": "5.5-6.5", "crops": ["Potatoes", "Strawberries", "Tomatoes"]},
#             "neutral": {"range": "6.5-7.5", "crops": ["Most vegetables", "Wheat", "Corn", "Soybeans"]},
#             "alkaline": {"range": "7.5-9.0", "crops": ["Asparagus", "Cabbage", "Beets"]}
#         }
#     }

# @app.get("/soil/npk-guide", tags=["Soil Analysis"])
# async def get_npk_guide():
#     """Get NPK (Nitrogen, Phosphorus, Potassium) requirements guide"""
#     return {
#         "nitrogen": {
#             "description": "Essential for leaf and stem growth",
#             "low": "0-50 mg/kg - Yellowing leaves, stunted growth",
#             "medium": "50-100 mg/kg - Adequate for most crops",
#             "high": "100-200 mg/kg - Ideal for leafy greens, corn"
#         },
#         "phosphorus": {
#             "description": "Essential for root development and flowering",
#             "low": "0-20 mg/kg - Purple leaves, poor flowering",
#             "medium": "20-40 mg/kg - Adequate for most crops",
#             "high": "40-80 mg/kg - Ideal for tomatoes, peppers, flowers"
#         },
#         "potassium": {
#             "description": "Essential for plant health and disease resistance",
#             "low": "0-100 mg/kg - Brown leaf edges, weak stems",
#             "medium": "100-200 mg/kg - Adequate for most crops",
#             "high": "200-300 mg/kg - Ideal for fruits, root vegetables"
#         }
#     }

# # ============================================================
# # RUN SERVER
# # ============================================================

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
"""
FastAPI Backend for Plant Disease & Soil Analysis with MongoDB Authentication
Complete integrated application server with Crops Management
"""

from dotenv import load_dotenv
import os
load_dotenv()

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import shutil
from pathlib import Path
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
from typing import List, Dict
from pydantic import BaseModel
import uvicorn
import logging

# Import authentication and crops routes
from routes.auth import router as auth_router
from routes.crops import router as crops_router  # NEW IMPORT
from database.mongodb import MongoDB

# Import your existing models
from models.disease_classifier import PlantDiseaseClassifier
from models.soil_analyzer import SoilAnalyzer
from utils.dataset_handler import DatasetHandler
from utils.training import ModelTrainer
from utils.soil_processing import SoilImageProcessor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize models and utilities (global variables)
classifier = None
dataset_handler = None
trainer = None
soil_analyzer = None
image_processor = None

# ============================================================
# PYDANTIC MODELS
# ============================================================

class PredictionResponse(BaseModel):
    crop_type: str
    disease_status: str
    severity_level: int
    confidence: float
    recommendations: List[str]

class TrainingConfig(BaseModel):
    epochs: int = 50
    batch_size: int = 8
    learning_rate: float = 0.001
    test_split: float = 0.2

class SoilAnalysisResponse(BaseModel):
    pH: float
    moisture: float
    nitrogen: float
    phosphorus: float
    potassium: float
    texture: str
    texture_breakdown: Dict[str, int]
    recommendations: List[str]
    confidence: float

class ManualSoilAnalysisRequest(BaseModel):
    pH: float
    nitrogen: float
    phosphorus: float
    potassium: float
    moisture: float

# ============================================================
# APP LIFESPAN (STARTUP & SHUTDOWN)
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager - handles startup and shutdown"""
    global classifier, dataset_handler, trainer, soil_analyzer, image_processor
    
    # ===== STARTUP =====
    logger.info("Starting GreenThumb API...")
    
    # Connect to MongoDB
    await MongoDB.connect_db()
    logger.info("✓ MongoDB Connected")
    
    # Create necessary directories for plant/soil models
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("models/saved").mkdir(parents=True, exist_ok=True)
    Path("models/checkpoints").mkdir(parents=True, exist_ok=True)
    
    # Initialize plant disease models
    dataset_handler = DatasetHandler(base_path="data")
    classifier = PlantDiseaseClassifier(model_path="models/saved/plant_classifier.pth")
    trainer = ModelTrainer(dataset_handler=dataset_handler, classifier=classifier)
    logger.info("✓ Plant Disease Analysis Models Loaded")
    
    # Initialize soil analysis models
    soil_analyzer = SoilAnalyzer()
    image_processor = SoilImageProcessor()
    logger.info("✓ Soil Analysis Models Loaded")
    
    logger.info("✓ GreenThumb API Started Successfully")
    
    yield
    
    # ===== SHUTDOWN =====
    logger.info("Shutting down GreenThumb API...")
    await MongoDB.close_db()
    logger.info("✓ GreenThumb API Shutdown Complete")

# ============================================================
# INITIALIZE FASTAPI APP
# ============================================================

app = FastAPI(
    title="GreenThumb Plant & Soil Analysis API",
    description="AI-powered plant disease detection, soil analysis, user authentication, and crops management with MongoDB",
    version="2.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include authentication and crops routes
# app.include_router(auth_router)
# app.include_router(auth_router, prefix="/auth", tags=["Authentication"])
# app.include_router(crops_router, prefix="/crops", tags=["Crops Management"])
# Include authentication and crops routes
app.include_router(auth_router, prefix="/auth", tags=["Authentication"])
app.include_router(crops_router, prefix="/crops", tags=["Crops Management"])

# app.include_router(crops_router)  # NEW LINE - Add crops management routes

# ============================================================
# ROOT & HEALTH CHECK ENDPOINTS
# ============================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "GreenThumb API",
        "version": "2.0.0",
        "status": "running",
        "services": {
            "authentication": "enabled",
            "crops_management": "enabled",  # NEW
            "plant_disease": "enabled",
            "soil_analysis": "enabled"
        },
        "endpoints": {
            "docs": "/docs",
            "auth": "/auth/*",
            "crops": "/crops/*",  # NEW
            "plant_disease": "/analyze, /batch-analyze, /train",
            "soil_analysis": "/soil/*"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check MongoDB connection
        db = MongoDB.get_database()
        await db.command('ping')
        mongo_status = "connected"
    except:
        mongo_status = "disconnected"
    
    return {
        "status": "healthy",
        "service": "GreenThumb API",
        "version": "2.0.0",
        "mongodb": mongo_status,
        "authentication": "enabled",
        "crops_management": "enabled",  # NEW
        "gpu_available": torch.cuda.is_available(),
        "plant_disease_model": "Ready" if classifier else "Not Loaded",
        "soil_analysis_model": "Ready" if soil_analyzer else "Not Loaded"
    }

# ============================================================
# PLANT DISEASE ENDPOINTS
# ============================================================

@app.post("/analyze", response_model=PredictionResponse, tags=["Plant Disease"])
async def analyze_plant(file: UploadFile = File(...)):
    """
    Analyze a single plant image for disease detection
    """
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        prediction = classifier.predict(image)
        recommendations = classifier.get_recommendations(
            prediction["crop_type"],
            prediction["disease_status"],
            prediction["severity_level"]
        )
        
        return PredictionResponse(
            crop_type=prediction["crop_type"],
            disease_status=prediction["disease_status"],
            severity_level=prediction["severity_level"],
            confidence=prediction["confidence"],
            recommendations=recommendations
        )
    
    except Exception as e:
        logger.error(f"Plant analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-analyze", tags=["Plant Disease"])
async def batch_analyze(files: List[UploadFile] = File(...)):
    """
    Analyze multiple plant images in batch
    """
    results = []
    
    for file in files:
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            prediction = classifier.predict(image)
            
            results.append({
                "filename": file.filename,
                "prediction": prediction,
                "status": "success"
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e),
                "status": "failed"
            })
    
    return {
        "results": results,
        "total": len(files),
        "successful": sum(1 for r in results if r["status"] == "success")
    }

@app.post("/train", tags=["Plant Disease"])
async def train_model(config: TrainingConfig, background_tasks: BackgroundTasks):
    """
    Start model training with custom configuration
    """
    try:
        if not dataset_handler.validate_dataset():
            raise HTTPException(
                status_code=400,
                detail="Dataset not properly organized. Please upload training images first."
            )
        
        background_tasks.add_task(
            trainer.train,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            test_split=config.test_split
        )
        
        return {
            "status": "training_started",
            "config": config.dict(),
            "message": "Model training started in background"
        }
    
    except Exception as e:
        logger.error(f"Training error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/dataset-stats", tags=["Plant Disease"])
async def get_dataset_stats():
    """
    Get statistics about the training dataset
    """
    stats = dataset_handler.get_statistics()
    return stats

@app.get("/model-info", tags=["Plant Disease"])
async def get_model_info():
    """
    Get current model information
    """
    return {
        "model_type": "ResNet50 + Custom Classifier",
        "crops_supported": classifier.crops_list if classifier else [],
        "severity_levels": [0, 20, 40, 60, 80, 100],
        "input_size": [224, 224],
        "status": "Ready" if classifier else "Not Loaded"
    }

# ============================================================
# SOIL ANALYSIS ENDPOINTS
# ============================================================

@app.post("/soil/analyze-image", response_model=SoilAnalysisResponse, tags=["Soil Analysis"])
async def analyze_soil_image(file: UploadFile = File(...)):
    """
    Analyze soil image to predict parameters (pH, NPK, moisture, texture)
    """
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="File must be an image (JPEG, PNG)"
            )
        
        image_bytes = await file.read()
        
        if not image_processor.validate_image(image_bytes):
            raise HTTPException(
                status_code=400,
                detail="Invalid image or image size not supported"
            )
        
        logger.info(f"Processing soil image: {file.filename}")
        
        # Extract features from image
        features = image_processor.process_image_file(image_bytes)
        
        # Get predictions from soil analyzer
        predictions = soil_analyzer.predict_from_features(features)
        
        # Get crop recommendations based on soil parameters
        recommendations = soil_analyzer.get_crop_recommendations(predictions)
        
        logger.info(f"Soil analysis complete for {file.filename}")
        
        return SoilAnalysisResponse(
            pH=predictions['pH'],
            moisture=predictions['moisture'],
            nitrogen=predictions['nitrogen'],
            phosphorus=predictions['phosphorus'],
            potassium=predictions['potassium'],
            texture=predictions['texture'],
            texture_breakdown=predictions['texture_breakdown'],
            recommendations=recommendations,
            confidence=predictions['confidence']
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Soil analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Soil analysis failed: {str(e)}")

@app.post("/soil/analyze-manual", response_model=SoilAnalysisResponse, tags=["Soil Analysis"])
async def analyze_soil_manual(data: ManualSoilAnalysisRequest):
    """
    Analyze soil using manual parameter input (without image)
    """
    try:
        # Create synthetic features from manual input
        features = {
            'r': 128 + (data.pH - 6.5) * 10,
            'g': 100 + (data.nitrogen / 2),
            'b': 80 + (data.phosphorus),
            'h': 20 + (data.moisture / 5),
            's': 50 + (data.potassium / 5),
            'v': 100 - (data.moisture / 2),
            'edge_density': data.nitrogen / 2,
            'roughness': data.moisture * 10
        }
        
        predictions = soil_analyzer.predict_from_features(features)
        recommendations = soil_analyzer.get_crop_recommendations(predictions)
        
        return SoilAnalysisResponse(
            pH=data.pH,
            moisture=data.moisture,
            nitrogen=data.nitrogen,
            phosphorus=data.phosphorus,
            potassium=data.potassium,
            texture=predictions['texture'],
            texture_breakdown=predictions['texture_breakdown'],
            recommendations=recommendations,
            confidence=0.85
        )
        
    except Exception as e:
        logger.error(f"Manual soil analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/soil/texture-types", tags=["Soil Analysis"])
async def get_texture_types():
    """Get information about different soil texture types"""
    return {
        "textures": [
            {
                "name": "Sandy",
                "description": "Large particles, excellent drainage, low nutrient retention",
                "ideal_for": ["Carrots", "Potatoes", "Radishes", "Peanuts"]
            },
            {
                "name": "Clay",
                "description": "Small particles, poor drainage, high nutrient retention",
                "ideal_for": ["Cabbage", "Broccoli", "Brussels sprouts", "Kale"]
            },
            {
                "name": "Loamy",
                "description": "Balanced mixture - ideal for most plants",
                "ideal_for": ["Most vegetables", "Flowers", "Shrubs", "Herbs"]
            },
            {
                "name": "Silty",
                "description": "Medium particles, good fertility and moisture retention",
                "ideal_for": ["Most crops", "Perennials", "Shrubs"]
            }
        ]
    }

@app.get("/soil/ph-guide", tags=["Soil Analysis"])
async def get_ph_guide():
    """Get pH level guide for different crops"""
    return {
        "ph_ranges": {
            "highly_acidic": {"range": "4.0-5.5", "crops": ["Blueberries", "Azaleas", "Cranberries"]},
            "slightly_acidic": {"range": "5.5-6.5", "crops": ["Potatoes", "Strawberries", "Tomatoes"]},
            "neutral": {"range": "6.5-7.5", "crops": ["Most vegetables", "Wheat", "Corn", "Soybeans"]},
            "alkaline": {"range": "7.5-9.0", "crops": ["Asparagus", "Cabbage", "Beets"]}
        }
    }

@app.get("/soil/npk-guide", tags=["Soil Analysis"])
async def get_npk_guide():
    """Get NPK (Nitrogen, Phosphorus, Potassium) requirements guide"""
    return {
        "nitrogen": {
            "description": "Essential for leaf and stem growth",
            "low": "0-50 mg/kg - Yellowing leaves, stunted growth",
            "medium": "50-100 mg/kg - Adequate for most crops",
            "high": "100-200 mg/kg - Ideal for leafy greens, corn"
        },
        "phosphorus": {
            "description": "Essential for root development and flowering",
            "low": "0-20 mg/kg - Purple leaves, poor flowering",
            "medium": "20-40 mg/kg - Adequate for most crops",
            "high": "40-80 mg/kg - Ideal for tomatoes, peppers, flowers"
        },
        "potassium": {
            "description": "Essential for plant health and disease resistance",
            "low": "0-100 mg/kg - Brown leaf edges, weak stems",
            "medium": "100-200 mg/kg - Adequate for most crops",
            "high": "200-300 mg/kg - Ideal for fruits, root vegetables"
        }
    }

# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)