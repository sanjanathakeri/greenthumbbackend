"""
Data Augmentation Script
Run this to expand your 10 images per crop to 500+ images
Place this in your project root directory

Usage:
    python augment_dataset.py --input data/raw --output data/augmented --target 500
"""

import os
import argparse
from pathlib import Path
from PIL import Image
import torch
import torchvision.transforms as transforms
from tqdm import tqdm
import random

class DataAugmenter:
    def __init__(self, target_count=500):
        self.target_count = target_count
        
        # Define augmentation transforms
        self.augmentations = [
            transforms.Compose([
                transforms.RandomRotation(30),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            ]),
            transforms.Compose([
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(15),
            ]),
            transforms.Compose([
                transforms.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
            ]),
            transforms.Compose([
                transforms.RandomRotation(45),
                transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            ]),
            transforms.Compose([
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ColorJitter(brightness=0.2, saturation=0.3),
                transforms.RandomRotation(10),
            ]),
            transforms.Compose([
                transforms.RandomVerticalFlip(p=1.0),
                transforms.RandomRotation(25),
                transforms.ColorJitter(contrast=0.3, hue=0.15),
            ]),
        ]
    
    def augment_single_image(self, image_path: Path, output_dir: Path, base_name: str):
        """Augment a single image multiple times"""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Save original
            original_path = output_dir / f"{base_name}_original.jpg"
            image.save(original_path, quality=95)
            
            # Calculate how many augmentations needed
            images_per_original = self.target_count // len(os.listdir(output_dir.parent / image_path.parent.name))
            
            aug_count = 0
            while aug_count < images_per_original:
                # Randomly select augmentation
                transform = random.choice(self.augmentations)
                
                # Apply augmentation
                augmented = transform(image)
                
                # Save augmented image
                aug_path = output_dir / f"{base_name}_aug_{aug_count:04d}.jpg"
                augmented.save(aug_path, quality=90)
                
                aug_count += 1
            
            return True
        
        except Exception as e:
            print(f"Error augmenting {image_path}: {str(e)}")
            return False
    
    def augment_dataset(self, input_dir: Path, output_dir: Path):
        """Augment entire dataset"""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        
        if not input_dir.exists():
            raise ValueError(f"Input directory does not exist: {input_dir}")
        
        # Get all crop directories
        crop_dirs = [d for d in input_dir.iterdir() if d.is_dir()]
        
        if not crop_dirs:
            raise ValueError(f"No subdirectories found in {input_dir}")
        
        print(f"\n{'='*60}")
        print(f"DATA AUGMENTATION")
        print(f"{'='*60}")
        print(f"Input: {input_dir}")
        print(f"Output: {output_dir}")
        print(f"Target images per crop: {self.target_count}")
        print(f"Crops found: {len(crop_dirs)}")
        print(f"{'='*60}\n")
        
        total_original = 0
        total_augmented = 0
        
        for crop_dir in crop_dirs:
            crop_name = crop_dir.name
            print(f"\nProcessing: {crop_name}")
            
            # Create output directory for this crop
            output_crop_dir = output_dir / crop_name
            output_crop_dir.mkdir(parents=True, exist_ok=True)
            
            # Get all image files
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(crop_dir.glob(ext))
            
            if not image_files:
                print(f"  ⚠ No images found in {crop_dir}")
                continue
            
            original_count = len(image_files)
            total_original += original_count
            
            print(f"  Original images: {original_count}")
            print(f"  Generating {self.target_count} total images...")
            
            # Augment each image
            for idx, image_path in enumerate(tqdm(image_files, desc=f"  {crop_name}")):
                base_name = f"{crop_name}_{idx:03d}"
                self.augment_single_image(image_path, output_crop_dir, base_name)
            
            # Count generated images
            generated_count = len(list(output_crop_dir.glob('*.jpg')))
            total_augmented += generated_count
            
            print(f"  ✓ Generated: {generated_count} images")
        
        print(f"\n{'='*60}")
        print(f"AUGMENTATION COMPLETE")
        print(f"{'='*60}")
        print(f"Total original images: {total_original}")
        print(f"Total augmented images: {total_augmented}")
        print(f"Expansion factor: {total_augmented/total_original:.1f}x")
        print(f"{'='*60}\n")
        
        print("NEXT STEPS:")
        print("1. Review the augmented images in the output folder")
        print("2. Delete any unrealistic or poor quality images")
        print("3. Split the data into train/val/test sets")
        print("4. Retrain your model with the new dataset")
        print(f"\n{'='*60}\n")

def main():
    parser = argparse.ArgumentParser(description='Augment plant disease dataset')
    parser.add_argument('--input', type=str, default='data/raw',
                      help='Input directory containing crop folders')
    parser.add_argument('--output', type=str, default='data/augmented',
                      help='Output directory for augmented images')
    parser.add_argument('--target', type=int, default=500,
                      help='Target number of images per crop')
    
    args = parser.parse_args()
    
    augmenter = DataAugmenter(target_count=args.target)
    augmenter.augment_dataset(args.input, args.output)

if __name__ == "__main__":
    main()